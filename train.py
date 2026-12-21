"""小型字符语言模型对照实验。"""
import argparse
import hashlib
import json
import math
import urllib.request
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from attention import chunked_kernel, dense_kernel, recurrent
from chunk_results import save_run

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
SHA = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
T, D, H, B = 64, 64, 4, 16


def corpus(device):
    path = Path("data/input.txt")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA:
            raise ValueError("下载内容校验失败")
        path.write_bytes(data)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("data/input.txt 校验失败")
    vocab = {c: i for i, c in enumerate(sorted(set(data)))}
    ids = torch.tensor([vocab[c] for c in data], device=device)
    a, b = len(ids) * 9 // 10, len(ids) * 95 // 100
    return len(vocab), ids[:a], ids[a:b], ids[b:]


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 3 * D))
        self.project = nn.Linear(D, D)
        self.ff = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 4 * D),
                                nn.GELU(), nn.Linear(4 * D, D))

    def forward(self, x, method):
        n, t, _ = x.shape
        q, k, v = self.qkv(x).view(n, t, 3, H, D // H).permute(2, 0, 3, 1, 4)
        if method == "softmax":
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif method == "kernel":
            y = dense_kernel(q, k, v)
        elif method in ("relu", "softplus"):
            mapping = F.relu if method == "relu" else F.softplus
            y = dense_kernel(q, k, v, feature_map=mapping)
        elif method == "chunked":
            y = chunked_kernel(q, k, v, chunk_size=32)
        elif method == "recurrent":
            y = recurrent(q, k, v)
        else:
            raise ValueError(method)
        x = x + self.project(y.transpose(1, 2).reshape(n, t, D))
        return x + self.ff(x)


class Model(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.embed = nn.Embedding(vocab, D)
        self.pos = nn.Parameter(torch.randn(T, D) * 0.02)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, vocab))

    def forward(self, ids, method):
        x = self.embed(ids) + self.pos[:ids.size(1)]
        for block in self.blocks:
            x = block(x, method)
        return self.head(x)


@torch.inference_mode()
def bpc(model, data, method):
    windows = data.unfold(0, T + 1, T)
    losses = []
    for batch in windows.split(64):
        logits = model(batch[:, :-1], method)
        losses.append(F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1),
                                      reduction="sum"))
    return torch.stack(losses).sum().item() / (len(windows) * T * math.log(2))


def fit(method, args, vocab, train_ids, val, test):
    torch.manual_seed(args.seed)
    model = Model(vocab).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    generator = torch.Generator().manual_seed(args.seed)
    starts = torch.randint(len(train_ids) - T, (args.steps, B, 1),
                           generator=generator).to(args.device)
    offsets = torch.arange(T + 1, device=args.device)
    curve = {}
    for i, start in enumerate(starts, 1):
        batch = train_ids[start + offsets]
        logits = model(batch[:, :-1], method)
        loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i % max(1, args.steps // 5) == 0 or i == args.steps:
            curve[i] = bpc(model, val, method)
            print(method, i, curve[i], flush=True)
    metrics = dict(validation_bpc=curve, test_bpc=bpc(model, test, method))
    return model, metrics


def train(args):
    vocab, train_ids, val, test = corpus(args.device)
    result = dict(steps=args.steps, seed=args.seed, device=args.device,
                  torch=str(torch.__version__), vocab=vocab,
                  split=list(map(len, [train_ids, val, test])), window=T, batch=B)
    if args.chunked:
        result["chunk_size"] = 32
    for method in (("chunked",) if args.chunked else ("softmax", "kernel")):
        model, metrics = fit(method, args, vocab, train_ids, val, test)
        result["parameters"] = sum(p.numel() for p in model.parameters())
        if method in ("kernel", "chunked"):
            sample = test[:T].unsqueeze(0)
            with torch.no_grad():
                diff = model(sample, method) - model(sample, "recurrent")
                metrics["max_logit_error"] = diff.abs().max().item()
        print(metrics, flush=True)
        result[method] = metrics
    Path("results").mkdir(exist_ok=True)
    if args.chunked:
        save_run(f"chunked_{args.seed}.json", result)
        return
    Path(f"results/train_{args.seed}.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunked", action="store_true", help="仅训练块大小为 32 的分块模型")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    torch.set_num_threads(4)
    train(parser.parse_args())
