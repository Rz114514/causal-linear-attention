"""独立进程复测单步解码；每个进程内成对交替测量。"""
import json
import statistics
import subprocess
import sys
import time

import torch
from torch.nn import functional as F

from attention import prefill, step
from chunk_results import save_run

LENGTHS = [128, 512, 1024, 2048, 4096, 8192]
REPEATS, GROUPS, CALLS = 12, 12, 100


def time_us(fn):
    start = time.perf_counter_ns()
    for _ in range(CALLS):
        fn()
    return (time.perf_counter_ns() - start) / (CALLS * 1000)


@torch.inference_mode()
def worker(index):
    torch.set_num_threads(1)
    shift = index % len(LENGTHS)
    order = LENGTHS[shift:] + LENGTHS[:shift]
    rows = []
    for length in order:
        torch.manual_seed(42 + length)
        q, k, v = torch.randn(3, 1, 4, 1, 32)
        keys, values = torch.randn(2, 1, 4, length + 1, 32)
        state = prefill(keys[:, :, :-1], values[:, :, :-1])

        def softmax():
            keys[:, :, -1:].copy_(k)
            values[:, :, -1:].copy_(v)
            return F.scaled_dot_product_attention(q, keys, values)

        def linear():
            return step(q, k, v, state)

        methods = [("softmax", softmax), ("linear", linear)]
        for _ in range(20):
            softmax()
            linear()
        samples = {"softmax": [], "linear": []}
        for i in range(GROUPS):
            for name, fn in (methods if (i + index) % 2 == 0 else methods[::-1]):
                samples[name].append(time_us(fn))
        rows.append(dict(history=length, **samples))
    return rows


def summarize(runs):
    summary = []
    for length in LENGTHS:
        pairs = []
        for run in runs:
            row, = [r for r in run if r["history"] == length]
            pairs.append([statistics.median(row[key]) for key in ("softmax", "linear")])
        ratios = [a/b for a, b in pairs]
        summary.append(dict(history=length, softmax_us=statistics.median(a for a, b in pairs),
                            linear_us=statistics.median(b for a, b in pairs),
                            ratio_quartiles=statistics.quantiles(ratios, method="inclusive"),
                            linear_wins=sum(v > 1 for v in ratios)))
    return summary


def evaluate():
    runs = []
    for index in range(REPEATS):
        output = subprocess.check_output([sys.executable, __file__, "--worker", str(index)],
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        runs.append(json.loads(output))
        print("进程", index + 1, flush=True)
    summary = summarize(runs)
    for row in summary:
        print(row)
    return dict(torch=str(torch.__version__), threads=1, warmup=20, groups=GROUPS,
                calls=CALLS, processes=REPEATS, runs=runs, summary=summary)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        print(json.dumps(worker(int(sys.argv[2]))))
    else:
        save_run("stability.json", evaluate)
