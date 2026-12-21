"""带位置提示的延迟序列复制，比较两种因果注意力。"""
import copy
import statistics
import time

import torch
from torch import nn
from torch.nn import functional as F

from attention import chunked_kernel
from chunk_results import save_run

SLOTS, CLASSES, BATCH = 8, 8, 8
TRAIN_LENGTHS = (32, 128, 512)
LENGTHS = (*TRAIN_LENGTHS, 1024)


def make_batch(length, batch, rng):
    if length < 2 * SLOTS:
        raise ValueError("序列过短")
    target = torch.randint(CLASSES, (batch, SLOTS), generator=rng)
    # 前八位写入符号，最后八位只提供读取位置，二者使用相同槽号。
    tokens = torch.full((batch, length), CLASSES)
    tokens[:, :SLOTS] = target
    tokens[:, -SLOTS:] = CLASSES + 1
    slots = torch.full((length,), SLOTS)
    slots[:SLOTS] = slots[-SLOTS:] = torch.arange(SLOTS)
    return tokens, slots, target


class Copier(nn.Module):
    def __init__(self):
        super().__init__()
        self.symbol = nn.Embedding(CLASSES + 2, 16)
        self.position = nn.Embedding(SLOTS + 1, 16)
        self.qkv = nn.Linear(32, 48)
        self.readout = nn.Linear(16, CLASSES)

    def forward(self, tokens, slots, method):
        x = torch.cat((self.symbol(tokens), self.position(slots).expand(len(tokens), -1, -1)), -1)
        q, k, v = self.qkv(x).unsqueeze(1).chunk(3, dim=-1)
        if method == "softmax":
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif method == "linear":
            y = chunked_kernel(q, k, v, chunk_size=32)
        else:
            raise ValueError(method)
        return self.readout(y[:, 0, -SLOTS:])


def loss_fn(model, batch, method):
    tokens, slots, labels = batch
    return F.cross_entropy(model(tokens, slots, method).flatten(0, 1), labels.flatten())


def storage(model, batch, method):
    sizes = {x.untyped_storage().data_ptr(): 0 for x in (*model.parameters(), *batch)}

    def pack(tensor):
        buf = tensor.untyped_storage()
        sizes.setdefault(buf.data_ptr(), buf.nbytes())
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = loss_fn(model, batch, method)
    return sum(sizes.values())


def evaluate():
    torch.set_num_threads(1)
    rows, curves = [], {}
    for method in ("softmax", "linear"):
        torch.manual_seed(42)
        rng = torch.Generator().manual_seed(123)
        model = Copier()
        opt = torch.optim.AdamW(model.parameters(), lr=0.008)

        def update(model, opt, batch):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model, batch, method)
            loss.backward()
            opt.step()
            return loss.item()

        curve = []
        for i in range(300):
            loss = update(model, opt, make_batch(TRAIN_LENGTHS[i % len(TRAIN_LENGTHS)], BATCH, rng))
            if (i + 1) % 30 == 0:
                curve.append(loss)
        curves[method] = curve
        for length in LENGTHS:
            batch = make_batch(length, 256, torch.Generator().manual_seed(456))
            with torch.no_grad():
                matches = model(*batch[:2], method).argmax(-1) == batch[2]
            # 在独立副本上计时，避免改变后续准确率评估的参数。
            replica = copy.deepcopy(model)
            timer_opt = torch.optim.AdamW(replica.parameters(), lr=0.008)
            bench = make_batch(length, BATCH, torch.Generator().manual_seed(789))
            saved = storage(replica, bench, method)
            for _ in range(3):
                update(replica, timer_opt, bench)
            times = []
            for _ in range(11):
                start = time.perf_counter_ns()
                update(replica, timer_opt, bench)
                times.append((time.perf_counter_ns() - start) / 1e6)
            row = dict(method=method, length=length, correct=matches.sum().item(),
                       exact=matches.all(1).sum().item(), saved_bytes=saved,
                       median_ms=statistics.median(times), samples_ms=times)
            rows.append(row)
            print(method, length, row["correct"], row["exact"], saved, row["median_ms"], flush=True)
        print(method, curve)
    return dict(torch=str(torch.__version__), threads=torch.get_num_threads(), seed=42, steps=300, batch=BATCH,
                train_lengths=TRAIN_LENGTHS, test_sequences=256, slots=SLOTS, loss_every_30=curves, rows=rows)


if __name__ == "__main__":
    save_run("copy.json", evaluate)
