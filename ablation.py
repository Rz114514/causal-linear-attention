"""复用原始 ELU+1 基线，按相同配置配对训练 ReLU 与 Softplus。"""
import argparse
import hashlib
import json
import warnings
from pathlib import Path

import torch

from chunk_results import save_run
from attention import EPS
from train import B, D, H, LR, SHA, T, corpus, fit

# 原始存档按 LF 换行校验，兼容 Windows 检出。
BASELINES = {
    42: "0c7c9d5bd21113277a452ff783261b35deb63da4fb04f226aadcdc69101baa7f",
    43: "0a6094d2cf9ec9636a821ba7e874ee19505217c77b700f5d4e550c47f09d50ae",
    44: "124b4bbc1c3e013281d83ce3ee27e72f6143319adf0169656c4f275ae835433c",
}


def load_baseline(path, config):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != BASELINES[config["seed"]]:
        raise ValueError(f"{path} 与原始基线不一致")
    base = json.loads(raw)
    for key, value in config.items():
        if base[key] == value:
            continue
        if key == "torch" and base[key].split("+")[0] == value.split("+")[0]:
            warnings.warn(f"PyTorch 构建不同，基线为 {base[key]}，当前为 {value}")
            continue
        raise ValueError(f"基线配置不一致：{key}")
    return base


def evaluate():
    torch.set_num_threads(4)
    data = corpus("cpu")
    config = dict(steps=1000, device="cpu", window=T, batch=B, torch=str(torch.__version__),
                  vocab=data[0], split=[len(x) for x in data[1:]])
    bases = {seed: load_baseline(Path(f"results/train_{seed}.json"), dict(config, seed=seed))
             for seed in BASELINES}
    rows = []
    for seed, base in bases.items():
        args = argparse.Namespace(seed=seed, **config)
        row = dict(seed=seed, kernel={key: base["kernel"][key]
                                     for key in ("validation_bpc", "test_bpc")})
        for method in ("relu", "softplus"):
            model, row[method] = fit(method, args, *data)
            assert sum(p.numel() for p in model.parameters()) == base["parameters"]
            print(seed, method, row[method]["test_bpc"], flush=True)
        rows.append(row)
    return dict(**config, threads=torch.get_num_threads(), corpus_sha256=SHA,
                width=D, heads=H, lr=LR, epsilon=EPS, parameters=base["parameters"],
                baseline="results/train_{seed}.json", baseline_sha256_lf=BASELINES,
                baseline_torch=base["torch"], rows=rows)


if __name__ == "__main__":
    save_run("ablation.json", evaluate)
