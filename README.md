# 因果线性注意力的复现与评估

| 姓名 | 学号 | 负责模块 |
| --- | --- | --- |
| 胡润泽 | 241250006 | 注意力算法实现、正确性测试、字符语言模型训练、解码性能评测、结果分析与文档 |

## 1. 选题背景

自回归模型每生成一个词元，标准 Softmax 注意力都需要查询历史键和值。使用 KV 缓存可以省去重复投影，但仍需保存越来越多的历史数据。本项目复现 Katharopoulos 等人提出的因果线性注意力，考察三个问题：递推计算能否保持与显式核注意力一致的结果？历史增长时能节省多少缓存与解码时间？在相同训练预算下，字符预测质量会如何变化？

## 2. 方法设计

### 2.1 核注意力与递推状态

对单个注意力头，令特征映射 $\phi(x)=\mathrm{ELU}(x)+1$，位置 $t$ 只能读取当前位置及之前的键值。显式实现计算下三角相似度矩阵，逐行归一化后对值向量加权求和。

$$
y_t = \frac{\sum_{i=1}^{t} (\phi(q_t)^\top \phi(k_i))v_i}{\sum_{i=1}^{t}\phi(q_t)^\top \phi(k_i)+\varepsilon}
$$

将与当前查询无关的项先累加，得到初值均为零的矩阵 $S$ 和向量 $z$。先更新状态再读出结果，分母加 $10^{-6}$ 保持数值稳定。

$$
S_t=S_{t-1}+\phi(k_t)v_t^\top,\quad z_t=z_{t-1}+\phi(k_t),\quad
y_t=\frac{S_t^\top\phi(q_t)}{z_t^\top\phi(q_t)+\varepsilon}
$$

[attention.py](attention.py) 中的 dense_kernel 用于短窗口并行训练与数值对照，prefill 将已有前缀压缩为状态，step 处理一个新位置，recurrent 逐步调用 step。核函数改变了相似度定义，因此只要求显式核与递推核等价。Softmax 单独作为性能与质量基线。

设已有历史长度为 $L$，每个头的键和值维度均为 $d$。标准注意力每步计算量为 $O(Ld)$，保存当前词元后每头缓存 $2(L+1)d$ 个数。递推版本每步计算量为 $O(d^2)$，每头保存 $d^2+d$ 个数。固定头维度时，处理整段序列的递推计算量随长度线性增长。显式训练仍构造平方大小的矩阵。

### 2.2 字符语言模型

[train.py](train.py) 将字符嵌入和可学习位置嵌入相加，依次通过两层带残差的 Transformer 块，每层包含前置层归一化、多头因果注意力和 GELU 前馈网络。最终用线性层预测下一字符。两种模型均为 4 头、隐藏维度 64、前馈维度 256、112,577 个参数。

Tiny Shakespeare 共 1,115,394 个 ASCII 字符，词表大小为 65。按原文顺序划分训练、验证、测试集，各有 1,003,854、55,770、55,770 个字符。训练窗口长度 64，批量 16，AdamW 学习率 0.003，每次训练 1,000 步，共预测 1,024,000 个字符。每个种子下两模型使用相同初始化和抽样顺序。验证和测试按步长 64 取完整窗口，两者各有 871 个完整窗口、55,744 个预测目标，忽略尾部不足一个窗口的字符。以最后一步模型计算测试集平均每字符比特数（BPC），即平均交叉熵除以 ln 2，越低越好。

## 3. 环境与运行

实测环境为 Windows、Intel Core i9-14900HX、Python 3.12.14、PyTorch 2.7.1+cpu，使用 FP32。训练使用 4 个 CPU 线程，测速使用 1 个线程。无需预训练权重和 GPU。

安装 [uv](https://github.com/astral-sh/uv) 后，从仓库根目录执行以下 PowerShell 命令。首次训练自动下载语料并核对 SHA-256。若无法联网，可按文末数据链接自行下载至 data/input.txt。

~~~powershell
uv venv --python 3.12
uv pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
42,43,44 | ForEach-Object { .\.venv\Scripts\python.exe train.py --seed $_ }
.\.venv\Scripts\python.exe benchmark.py
.\.venv\Scripts\python.exe plot.py
~~~

实验会覆盖 results 下同名结果文件。使用其他平台时，将解释器路径替换为虚拟环境中的 Python，分别传入三个种子即可。若只验证算法，单元测试无需数据集。

## 4. 实验结果

![三组实验对比](results/comparison.png)

### 4.1 实现正确性

[test_attention.py](test_attention.py) 的 6 项测试全部通过。双精度下显式核与递推核的输出、输入梯度在绝对和相对容差均为 1e-12 时一致。修改未来输入后，前缀输出不变。测试还覆盖前缀状态续算、零特征、非法步长以及整模型输出与因果性。

### 4.2 字符预测质量

| 随机种子 | Softmax 测试 BPC | 线性注意力测试 BPC | 两种核实现的最大 logit 绝对差 |
| --- | ---: | ---: | ---: |
| [42](results/train_42.json) | 2.9648 | 3.1176 | 1.26e-5 |
| [43](results/train_43.json) | 2.9675 | 3.0799 | 1.18e-5 |
| [44](results/train_44.json) | 2.9508 | 3.0587 | 4.77e-6 |
| 均值 ± 样本标准差 | 2.9610 ± 0.0090 | 3.0854 ± 0.0299 | — |

最后一列使用每次训练后的线性注意力模型，在测试集首个 64 字符窗口上切换显式与递推实现，比较输出分数。另在形状为 2 × 4 × 128 × 32 的随机输入上，单层 FP32 核注意力的最大输出绝对差为 4.77e-7。

三个种子下线性注意力的测试 BPC 均较高，平均高出 0.1243。该差值按三个种子未舍入的测试 BPC 计算，最后保留四位小数。这表明在本次模型规模和训练预算下，替换核函数带来了预测质量损失。两种核实现的输出差异很小，不能把这部分质量损失归因于递推数值误差。

### 4.3 单步解码性能

[benchmark.py](benchmark.py) 单独测量一个注意力层，批量 1、4 头、每头 32 维，使用随机输入，与上面的训练模型分开测试。每种方法在同一长度上预热 20 次，随后进行 11 组、每组 100 次单步调用，取各组平均耗时的中位数。每次都从相同前缀开始，Softmax 写入预分配的当前 KV 槽，递推实现更新状态。计时排除前缀构建、QKV 投影和前馈网络。缓存按更新后需保留的张量字节数统计，不含临时张量。[原始记录](results/benchmark.json)中的耗时仅保留中位数。重新运行脚本时，JSON 还会按测量顺序保存每档的 11 组平均耗时（`softmax_groups_us`、`linear_groups_us`，单位为微秒）。

| 历史长度 | Softmax（µs） | 递推（µs） | KV 缓存（KiB） | 递推状态（KiB） |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 18.19 | 37.95 | 129 | 16.5 |
| 512 | 25.94 | 37.84 | 513 | 16.5 |
| 1,024 | 35.49 | 38.36 | 1,025 | 16.5 |
| 2,048 | 63.56 | 37.97 | 2,049 | 16.5 |
| 4,096 | 144.00 | 39.47 | 4,097 | 16.5 |
| 8,192 | 258.32 | 39.85 | 8,193 | 16.5 |

在三个较短的测试点上，Softmax 更快。递推需要执行特征映射、外积更新与归一化，即使历史较短也有固定开销。从 2,048 起的三个测试点，递推耗时均更低。在 8,192 的历史长度下，Softmax 单步耗时约为递推的 6.48 倍，递推状态只占 KV 缓存的约 0.20%。

**结论与局限**　本次复现验证了递推计算的数值一致性与固定状态大小。长前缀下的单层 CPU 测速体现了递推优势，短窗口字符预测则以 Softmax 表现更好。训练模型的位置嵌入长度仅为 64，长序列测速不能证明其长文本预测能力，也不能直接推算整模型或 GPU 的加速比。

## 5. 参考资料与来源

- Katharopoulos, Vyas, Pappas, Fleuret. [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236). ICML 2020。复现范围为论文的因果线性注意力组件。
- 作者开源实现 [idiap/fast-transformers](https://github.com/idiap/fast-transformers)，[MIT 许可证](https://github.com/idiap/fast-transformers/blob/master/LICENSE)。参考其特征映射和因果计算方式，使用 PyTorch 独立实现，未直接引入该仓库的代码或预训练权重。
- 语料来自 Andrej Karpathy 的 [char-rnn / Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)，[原始文本](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)。仓库不分发数据集。
- 运行依赖为 [PyTorch（BSD-3-Clause）](https://github.com/pytorch/pytorch/blob/v2.7.1/LICENSE)、[NumPy（BSD-3-Clause）](https://github.com/numpy/numpy/blob/v2.2.6/LICENSE.txt) 和 [Matplotlib（Matplotlib License）](https://matplotlib.org/stable/project/license.html)。版本见 [requirements.txt](requirements.txt)。
