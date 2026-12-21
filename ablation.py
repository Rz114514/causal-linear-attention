"""复用原始 ELU+1 基线，按相同配置配对训练 ReLU 与 Softplus。"""
import argparse
import json
from pathlib import Path

import torch

from chunk_results import save_run
from train import B, T, corpus, fit


def evaluate():
    torch.set_num_threads(4)
    data = corpus("cpu")
    rows = []
    for seed in (42, 43, 44):
        base = json.loads(Path(f"results/train_{seed}.json").read_text(encoding="utf-8"))
        config = dict(seed=seed, steps=1000, device="cpu", window=T, batch=B,
                      vocab=data[0], split=[len(x) for x in data[1:]])
        if any(base[key] != value for key, value in config.items()):
            raise ValueError("基线训练配置不一致，请恢复原始训练结果")
        args = argparse.Namespace(**config)
        row = dict(seed=seed, kernel={key: base["kernel"][key]
                                     for key in ("validation_bpc", "test_bpc")})
        for method in ("relu", "softplus"):
            model, row[method] = fit(method, args, *data)
            assert sum(p.numel() for p in model.parameters()) == base["parameters"]
            print(seed, method, row[method]["test_bpc"], flush=True)
        rows.append(row)
    return dict(torch=str(torch.__version__), threads=4, steps=1000, batch=B,
                window=T, baseline="results/train_{seed}.json", rows=rows)


if __name__ == "__main__":
    save_run("ablation.json", evaluate())
