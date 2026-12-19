"""因果核注意力。输入形状为 [batch, heads, time, dim]。"""
import torch
from torch.nn import functional as F

EPS = 1e-6


def phi(x):
    return F.elu(x) + 1


def dense_kernel(q, k, v):
    """短窗口训练和数值验证使用显式下三角矩阵。"""
    scores = (phi(q) @ phi(k).transpose(-2, -1)).tril()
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
