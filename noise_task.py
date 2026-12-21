"""延迟复制压力测试。固定消息和查询位置，仅改变间隔中的有效符号数。"""
import argparse
import statistics

import torch

from chunk_results import save_run
from copy_task import BATCH, CLASSES, SLOTS, TRAIN_LENGTHS, Copier, loss_fn, make_batch

SEEDS = (42, 43, 44)
NOISE_SEEDS = (888, 889, 890)
LENGTHS = (128, 512, 1024)
RATES = (0, 25, 50, 75, 100)
METHODS = ("softmax", "linear")
TEST_N = 256


def noise_plan(tokens, rng):
    shape = tokens[:, SLOTS:-SLOTS].shape
    symbols = torch.randint(CLASSES, shape, generator=rng)
    order = torch.rand(shape, generator=rng).argsort(dim=1)
    return symbols, order


def perturb(tokens, plan, rate):
    if rate not in RATES:
        raise ValueError("未知干扰比例")
    symbols, order = plan
    count = order.size(1) * rate // 100
    indices = order[:, :count]
    result = tokens.clone()
    result[:, SLOTS:-SLOTS].scatter_(1, indices, symbols.gather(1, indices))
    return result


def training_batch(length, rng, noise_rng):
    tokens, slots, target = make_batch(length, BATCH, rng)
    if noise_rng is not None:
        tokens = perturb(tokens, noise_plan(tokens, noise_rng), 100)
    return tokens, slots, target


def fit_copy(method, seed, train_noise=False):
    torch.manual_seed(seed)
    model = Copier()
    opt = torch.optim.AdamW(model.parameters(), lr=0.008)
    rng = torch.Generator().manual_seed(123)
    noise_rng = torch.Generator().manual_seed(765) if train_noise else None
    losses = []
    for i in range(300):
        batch = training_batch(TRAIN_LENGTHS[i % len(TRAIN_LENGTHS)], rng, noise_rng)
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model, batch, method)
        loss.backward()
        opt.step()
        if (i + 1) % 30 == 0:
            losses.append(loss.item())
    return model.eval(), losses


@torch.inference_mode()
def score(models, length, rate, batch, noise_seed):
    tokens, slots, target = batch
    rows = []
    for (method, seed), model in models.items():
        matches = model(tokens, slots, method).argmax(-1) == target
        rows.append(dict(method=method, seed=seed, length=length, noise_seed=noise_seed,
                         percent=rate, correct=int(matches.sum()), exact=int(matches.all(1).sum())))
    return rows


def summarize(rows):
    summary = []
    for length in LENGTHS:
        for rate in RATES:
            for method in METHODS:
                group = [r for r in rows if (r["length"], r["percent"], r["method"]) ==
                         (length, rate, method)]
                exact = [statistics.mean(r["exact"] for r in group if r["seed"] == seed)
                         / TEST_N * 100 for seed in SEEDS]
                entry = dict(length=length, percent=rate, method=method, exact_by_seed=exact,
                             exact_pct=statistics.mean(exact),
                             symbol_pct=statistics.mean(r["correct"] for r in group) / (TEST_N*SLOTS)*100)
                summary.append(entry)
                print(length, rate, method, *(round(x, 2) for x in
                                             (entry["symbol_pct"], entry["exact_pct"], *exact)))
    return summary


def evaluate(train_noise=False):
    torch.set_num_threads(1)
    models, curves, rows = {}, [], []
    for method in METHODS:
        for seed in SEEDS:
            models[method, seed], losses = fit_copy(method, seed, train_noise)
            curves.append(dict(method=method, seed=seed, loss_every_30=losses))
    for length in LENGTHS:
        batch = make_batch(length, TEST_N, torch.Generator().manual_seed(456))
        rows.extend(score(models, length, 0, batch, None))
        tokens, slots, target = batch
        for noise_seed in NOISE_SEEDS:
            plan = noise_plan(tokens, torch.Generator().manual_seed(noise_seed))
            for rate in RATES[1:]:
                noisy = perturb(tokens, plan, rate)
                rows.extend(score(models, length, rate, (noisy, slots, target), noise_seed))
    return dict(torch=str(torch.__version__), threads=1, train_lengths=TRAIN_LENGTHS,
                train_seed=123, train_noise_seed=765 if train_noise else None,
                train_percent=100 if train_noise else 0, test_seed=456, test_n=TEST_N, slots=SLOTS, steps=300,
                batch=BATCH, curves=curves, rows=rows, summary=summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-noise", action="store_true", help="将训练间隔全部换成随机符号")
    args = parser.parse_args()
    filename = "noise_trained.json" if args.train_noise else "noise.json"
    save_run(filename, lambda: evaluate(args.train_noise))
