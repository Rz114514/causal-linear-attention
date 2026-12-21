"""从原始 JSON 绘制图表，命令行无界面运行。"""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("results")
parser = argparse.ArgumentParser()
parser.add_argument("--train-files", type=Path, nargs=3,
                    default=[root / f"train_{seed}.json" for seed in (42, 43, 44)])
runs = [json.loads(path.read_text()) for path in parser.parse_args().train_files]
bench = json.loads((root / "benchmark.json").read_text())["rows"]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
for method, name, color, latency, cache in [
    ("softmax", "Softmax", "#b44929", "softmax_us", "kv_bytes"),
    ("kernel", "Linear", "#006d77", "linear_us", "state_bytes"),
]:
    metrics = [r[method] for r in runs]
    scores = [m["test_bpc"] for m in metrics]
    print(name, mean(scores), stdev(scores))
    steps = list(metrics[0]["validation_bpc"])
    values = [[m["validation_bpc"][i] for m in metrics] for i in steps]
    axes[0].errorbar(list(map(int, steps)), list(map(mean, values)), yerr=list(map(stdev, values)),
                     capsize=3, marker="o", color=color, label=name)
    for ax, field, scale in [(axes[1], latency, 1), (axes[2], cache, 1024)]:
        ax.plot([r["history"] for r in bench], [r[field] / scale for r in bench],
                marker="o", color=color, label=name)
        ax.set_xscale("log", base=2)
        ax.set_xticks([128, 512, 2048, 8192], ["128", "512", "2048", "8192"])
axes[2].set_yscale("log", base=2)
for ax, title, xlabel in zip(axes, ["Validation BPC (mean ± SD)", "Decode time (µs)", "Cache (KiB)"],
                             ["Training step", "History length", "History length"]):
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(alpha=0.22)
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(frameon=False)
fig.savefig(root / "comparison.png", dpi=150)
