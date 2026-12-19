"""比较同一核函数的显式和分块实现，测量前向与反向传播。"""
import json
import statistics
import time
from functools import partial
from pathlib import Path

import torch

from attention import chunked_kernel, dense_kernel


def run(fn, inputs, upstream):
    output = fn(*inputs)
    return (output, *torch.autograd.grad(output, inputs, upstream))


def saved_bytes(fn, inputs):
    # 按底层存储去重，排除调用方已经持有的输入。
    storages = {x.untyped_storage().data_ptr(): 0 for x in inputs}

    def pack(tensor):
        storage = tensor.untyped_storage()
        storages.setdefault(storage.data_ptr(), storage.nbytes())
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        output = fn(*inputs)
    return sum(storages.values())


def evaluate():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    rows = []
    for length in (128, 512, 1024, 2048):
        shape = (1, 4, length, 32)
        inputs = [torch.randn(shape, requires_grad=True) for _ in range(3)]
        upstream = torch.randn(shape)
        reference = run(dense_kernel, inputs, upstream)
        methods = {"dense": dense_kernel}
        for size in (32, 64, 128):
            methods[str(size)] = partial(chunked_kernel, chunk_size=size)
        samples = {name: [] for name in methods}
        for _ in range(3):
            for fn in methods.values():
                run(fn, inputs, upstream)
        for i in range(12):
            names = list(methods)
            for name in names[i % 4:] + names[:i % 4]:
                start = time.perf_counter_ns()
                run(methods[name], inputs, upstream)
                samples[name].append((time.perf_counter_ns() - start) / 1e6)
        for name, fn in methods.items():
            actual = run(fn, inputs, upstream)
            errors = {}
            for key, a, b in zip(("output", "dq", "dk", "dv"), actual, reference):
                torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
                errors[key] = (a - b).abs().max().item()
            row = dict(length=length, method=name, max_errors=errors,
                       saved_bytes=saved_bytes(fn, inputs),
                       median_ms=statistics.median(samples[name]), samples_ms=samples[name])
            rows.append(row)
            print(length, name, round(row["median_ms"], 3), row["saved_bytes"]/2**20, max(errors.values()))
    return dict(torch=str(torch.__version__), seed=42, threads=1, rows=rows)


if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    Path("results/chunks.json").write_text(json.dumps(evaluate(), indent=2),
                                          encoding="utf-8", newline="\n")
