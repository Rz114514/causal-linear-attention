"""因果核注意力。输入形状为 [batch, heads, time, dim]。"""
import torch
from torch.nn import functional as F

EPS = 1e-6


def phi(x):
    return F.elu(x) + 1


def dense_kernel(q, k, v, feature_map=phi):
    """短窗口训练和数值验证使用显式下三角矩阵。"""
    scores = (feature_map(q) @ feature_map(k).transpose(-2, -1)).tril()
    return (scores @ v) / (scores.sum(-1, keepdim=True) + EPS)


def prefill(k, v):
    keys = phi(k)
    return keys.transpose(-2, -1) @ v, keys.sum(-2, keepdim=True)


def step(q, k, v, state=None):
    """从上一时刻的状态更新并读取一个位置。"""
    if q.size(-2) != 1 or k.size(-2) != 1 or v.size(-2) != 1:
        raise ValueError("step 每次只接受一个位置")
    key = phi(k)
    product = key.transpose(-2, -1) @ v
    if state is not None:
        product = product + state[0]
        key = key + state[1]
    query = phi(q)
    out = (query @ product) / ((query * key).sum(-1, keepdim=True) + EPS)
    return out, (product, key)


def recurrent(q, k, v):
    state = None
    outputs = []
    for inputs in zip(q.split(1, -2), k.split(1, -2), v.split(1, -2), strict=True):
        y, state = step(*inputs, state)
        outputs.append(y)
    return torch.cat(outputs, dim=-2)


def chunked_kernel(q, k, v, chunk_size=64):
    """块内使用因果矩阵，块间用前缀和传递历史，保留完整梯度。"""
    if chunk_size < 1:
        raise ValueError("块大小必须为正")
    length = q.size(-2)
    if length == 0:
        raise ValueError("分块注意力不接受空序列")
    size = min(length, chunk_size)

    def blocks(x):
        padded = F.pad(x, (0, 0, 0, (-length) % size))
        return padded.unflatten(-2, (-1, size))

    def exclusive_sum(x):
        # 第 i 块只能读取第 0 到 i-1 块的汇总。
        return torch.cat((torch.zeros_like(x[..., :1, :, :]),
                          x[..., :-1, :, :].cumsum(-3)), dim=-3)

    queries, keys, values = blocks(phi(q)), blocks(phi(k)), blocks(v)
    kt = keys.transpose(-2, -1)
    local = (queries @ kt).tril()
    history = exclusive_sum(kt @ values)
    normalizer = exclusive_sum(kt.sum(-1, keepdim=True))
    numerator = local @ values + queries @ history
    denominator = local.sum(-1, keepdim=True) + queries @ normalizer
    return (numerator / (denominator + EPS)).flatten(-3, -2)[..., :length, :]
