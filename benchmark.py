"""在固定历史上重复单步解码，计入当前 K/V 的写入或状态更新。"""
import json
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from attention import dense_kernel, prefill, recurrent, step


def measure(fn):
    for _ in range(20):
        fn()
    times = []
    for _ in range(11):
        start = time.perf_counter_ns()
        for _ in range(100):
            fn()
        times.append((time.perf_counter_ns() - start) / 100_000)
    return times


@torch.inference_mode()
def evaluate():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    sample = torch.randn(3, 2, 4, 128, 32)
    error = (dense_kernel(*sample) - recurrent(*sample)).abs().max().item()
    rows = []
    for length in [128, 512, 1024, 2048, 4096, 8192]:
        q, k, v = torch.randn(3, 1, 4, 1, 32)
        keys, values = torch.randn(2, 1, 4, length + 1, 32)
        state = prefill(keys[:, :, :-1], values[:, :, :-1])

        def softmax():
            keys[:, :, -1:].copy_(k)
            values[:, :, -1:].copy_(v)
            return F.scaled_dot_product_attention(q, keys, values)

        softmax_groups = measure(softmax)
        linear_groups = measure(lambda: step(q, k, v, state))
        row = dict(history=length,
                   softmax_us=statistics.median(softmax_groups),
                   linear_us=statistics.median(linear_groups),
                   softmax_groups_us=softmax_groups,
                   linear_groups_us=linear_groups,
                   kv_bytes=keys.nbytes + values.nbytes,
                   state_bytes=sum(x.nbytes for x in state))
        rows.append(row)
        print(row)
    return dict(torch=str(torch.__version__), max_error=error, rows=rows)


if __name__ == "__main__":
    report = evaluate()
    Path("results").mkdir(exist_ok=True)
    Path("results/benchmark.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8", newline="\n")
