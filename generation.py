"""字符语言模型的逐步推理、质量和吞吐量对照。"""
import argparse
import copy
import math
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from attention import step
from chunk_results import save_run
from train import D, H, LR, SHA, T, corpus, fit

PROMPTS = ("ROMEO:\nI", "JULIET:\n", "KING:\nTh", "First Ci")


class Decoder:
    def __init__(self, model, method):
        if method not in ("softmax", "kernel"):
            raise ValueError(method)
        self.model = model
        self.method = method
        self.position = 0
        self.states = [None] * len(model.blocks)

    @torch.inference_mode()
    def advance(self, ids):
        if self.position >= T:
            raise ValueError("已达到位置嵌入上限")
        x = self.model.embed(ids[:, None]) + self.model.pos[self.position]
        for i, block in enumerate(self.model.blocks):
            q, k, v = block.qkv(x).view(len(ids), 1, 3, H, D // H).permute(2, 0, 3, 1, 4)
            state = self.states[i]
            if self.method == "softmax":
                if state is None:
                    k, v = k.clone(), v.clone()
                else:
                    k = torch.cat((state[0], k), -2)
                    v = torch.cat((state[1], v), -2)
                self.states[i] = (k, v)
                y = F.scaled_dot_product_attention(q, k, v)
            else:
                y, self.states[i] = step(q, k, v, state)
            x = x + block.project(y.reshape(len(ids), 1, D))
            x = x + block.ff(x)
        self.position += 1
        return self.model.head(x)[:, 0]

    def cache_bytes(self):
        return sum(t.nbytes for pair in self.states if pair is not None for t in pair)


@torch.inference_mode()
def generate(model, method, prompt):
    if not 0 < len(prompt) < T:
        raise ValueError("提示长度应为 1 到 63")
    decoder = Decoder(model, method)
    for token in prompt:
        logits = decoder.advance(token.view(1))
    generated = [logits.argmax(-1)]
    for _ in range(T - len(prompt) - 1):
        generated.append(decoder.advance(generated[-1]).argmax(-1))
    return torch.cat(generated)


@torch.inference_mode()
def quality(model, method, test):
    windows = test.unfold(0, T + 1, T)
    nll, correct, max_error = 0., 0, 0.
    double_model = copy.deepcopy(model).double()
    double_error, disagreements = 0., 0
    for batch in windows.split(64):
        decoder = Decoder(model, method)
        logits = torch.stack([decoder.advance(token) for token in batch[:, :-1].T], 1)
        full = model(batch[:, :-1], method)
        max_error = max(max_error, (logits - full).abs().max().item())
        if not torch.isfinite(logits).all() or not torch.isfinite(full).all():
            raise ValueError("推理结果含非有限值")
        disagreements += (logits.argmax(-1) != full.argmax(-1)).sum().item()
        # 用相同权重提升计算精度，区分浮点误差和缓存逻辑错误。
        check = Decoder(double_model, method)
        cached64 = torch.stack([check.advance(token) for token in batch[:, :-1].T], 1)
        full64 = double_model(batch[:, :-1], method)
        torch.testing.assert_close(cached64, full64, atol=1e-9, rtol=1e-9)
        double_error = max(double_error, (cached64 - full64).abs().max().item())
        target = batch[:, 1:]
        nll += F.cross_entropy(logits.flatten(0, 1), target.flatten(), reduction="sum").item()
        correct += (logits.argmax(-1) == target).sum().item()
    count = len(windows) * T
    return dict(test_bpc=nll / count / math.log(2), correct=correct, targets=count,
                max_logit_error=max_error, top1_disagreements=disagreements,
                fp64_max_logit_error=double_error)


def measure(models, test, alphabet):
    prompts = [torch.tensor([alphabet.index(c) for c in text]) for text in PROMPTS]
    rows = {}
    for method, model in models.items():
        row = quality(model, method, test)
        decoder = Decoder(model, method)
        row["cache_bytes"] = []
        for token in test[:T]:
            decoder.advance(token.view(1))
            row["cache_bytes"].append(decoder.cache_bytes())
        row["greedy"] = {}
        for text, ids in zip(PROMPTS, prompts):
            tokens = generate(model, method, ids)
            row["greedy"][text] = "".join(alphabet[i] for i in tokens.tolist())
        row["samples_ms"] = []
        rows[method] = row

    for i in range(14):
        order = list(models) if i % 2 == 0 else list(reversed(models))
        for method in order:
            start = time.perf_counter_ns()
            for prompt in prompts:
                generate(models[method], method, prompt)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if i >= 2:
                rows[method]["samples_ms"].append(elapsed)
    for row in rows.values():
        row["chars_per_second"] = sum(T - len(x) for x in prompts) * 1000 / statistics.median(row["samples_ms"])
        print(row)
    return rows


def evaluate():
    torch.set_num_threads(4)
    data = corpus("cpu")
    alphabet = "".join(sorted(set(Path("data/input.txt").read_bytes().decode("ascii"))))
    args = argparse.Namespace(seed=42, steps=1000, device="cpu")
    models, training = {}, {}
    for method in ("softmax", "kernel"):
        model, training[method] = fit(method, args, *data)
        models[method] = model.eval()
    torch.set_num_threads(1)
    return dict(torch=str(torch.__version__), seed=args.seed, steps=args.steps, train_threads=4,
                corpus_sha256=SHA, lr=LR,
                decode_threads=1, training=training, rows=measure(models, data[-1], alphabet))


if __name__ == "__main__":
    save_run("generation.json", evaluate)
