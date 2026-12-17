# v0.3.0 · 模型执行与权重加载：从「山水」到下一个 token

[教程目录](../README.md) · [上一版：输入预算与停止原因](../v0.2.0/01-request-budget.md) · [本版迭代记录](../../../CHANGELOG.md)

输入“山水”，本例的引擎用一次 `forward` 的结果选出“清”。如果还要续写，下一次 `forward` 要回答的是**“山水清”后面接什么**。

本课先按新增 token 数一数模型调用，再看引擎如何从分数表里选词。最后交换输出权重的两行，看看为什么分数表的形状正确，选出的 token 却可能不对。

1. [一次 generate 请求需要调用多少次模型？](#问题一一次-generate-请求需要调用多少次模型)
2. [为什么用最后一个输入位置的分数选词？](#问题二为什么取最后一行)
3. [能取出最后一行，为什么还要检查形状？](#问题三为什么还要检查形状)
4. [六个候选分数从哪里来？](#问题四六个候选分数从哪里来)
5. [权重名字不同，怎样把它装到正确的位置？](#问题五权重名字不同怎么办)
6. [出了问题，怎样判断错在执行还是加载？](#问题六怎样定位并验证问题)

三个编号实验都可以在仓库根目录用 Python 和 NumPy 独立运行。其余代码块用于对照源码。真实权重加载测试和单卡复现需要额外依赖，命令在文末。

## 问题一：一次 generate 请求需要调用多少次模型？

在 v0.3.0 的[单请求生成循环](../../../mini_vllm/engine.py#L105)中，**实际新增 N 个 token，就调用 N 次 `backend.forward`**；N 按新增 ID 计数，包含生成的结束符（EOS），不是申请上限 `max_new_tokens`，也不是返回文本的字数。

### 第一次 forward：输入「山水」，选出「清」

本例使用[脚本后端](../../../tests/unit/test_generate.py#L8)，用预设分数代替真实模型计算。假设第一步的最高分在第 3 号列，查表得到“清”。词表编号和后文的行、列下标都从 0 开始。

| 词表编号（ID） | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| 对应内容 | `?` | 山 | 水 | 清 | `<eos>` | `<end>` |

执行 `engine.generate("山水", 1)` 时，模型读入 `[1, 2]`，引擎选出 ID 3。新增列表是 `[3]`，上限已用完，请求结束。**生成“清”这个 token 只用了 1 次 `forward`，无需再预测 EOS。**

### 如果继续，第二次 forward 预测什么？

把上限改为 2，第一步仍然选出“清”。现在还有一个名额。引擎把“清”接到提示词后面，第二次读入“山水清” `[1, 2, 3]`，预测它**后面的 token**。下面用两套脚本比较第二步的两种结果：

| 第 1 步选出 | 第 2 步选出 | 实际新增 ID | 新增数量 N | forward 次数 | 解码后返回 |
|---|---|---|---:|---:|---|
| 清 | 水 | `[3, 2]` | 2 | 2 | `清水` |
| 清 | EOS | `[3, 4]` | 2 | 2 | `清` |

第二行的 ID 4 和第一行的 ID 2 一样，都占了第二步。区别在于[引擎先保存 ID，再判断是否停止](../../../mini_vllm/engine.py#L124)，而[脚本解码时](../../../tests/unit/test_generate.py#L28)会过滤掉结束符。**EOS 占一个生成位置，但不显示为文字。**

### 实验一：把新增 ID 和 forward 次数并排打印

在仓库根目录启动 `python -B`。公开的 `generate` 只返回文本。为了同时看到原始 ID 和文本，下面按它的执行顺序分别调用 `encode`、`_generate_ids` 和 `decode`，每组只运行一次生成循环。`cases` 每项是 `(新增上限, 预设脚本)`，脚本指定每一步的最高分列。窗口沿用[上一版的 4 个 token](../v0.2.0/01-request-budget.md#手算边界与停止原因)。

```python
from runpy import run_path
from mini_vllm import load_model

ScriptedBackend = run_path("tests/unit/test_generate.py")["ScriptedBackend"]
cases = [(1, [3]), (2, [3, 2]), (2, [3, 4]), (2, [4]), (0, []), (3, [3, 4])]
for limit, script in cases:
    backend = ScriptedBackend(script)
    engine = load_model(None, backend=backend, max_model_len=4)
    try:
        trace = engine._generate_ids(*backend.encode("山水"), limit)
    except ValueError as error:
        print(f"上限={limit} forward={len(backend.calls)} 报错={error}")
        continue
    ids = trace.new_ids
    assert len(ids) == len(backend.calls)
    print(f"上限={limit} 新增ID={ids} N={len(ids)} forward={len(backend.calls)} "
          f"停止={trace.stop_reason} 返回={backend.decode(ids)!r}")
```

```text
上限=1 新增ID=[3] N=1 forward=1 停止=length 返回='清'
上限=2 新增ID=[3, 2] N=2 forward=2 停止=length 返回='清水'
上限=2 新增ID=[3, 4] N=2 forward=2 停止=eos 返回='清'
上限=2 新增ID=[4] N=1 forward=1 停止=eos 返回=''
上限=0 新增ID=[] N=0 forward=0 停止=length 返回=''
上限=3 forward=0 报错=prompt (2) + max_new_tokens (3) exceeds context window (4)
```

对照第 1、3 行：两次请求的第一个 token 都是“清”。第 3 行多出的那次调用选出了 EOS，恰好也用完了额度，停止原因优先记作 `eos`。

再看第 4、5 行：只生成 EOS 和一个 token 都不生成，解码后都是空字符串，但前者执行了一次 `forward`，后者一次也没执行。最后一行则是输入长度 2 加申请上限 3 超过窗口 4，请求被拒绝，没有返回文本。[对应测试](../../../tests/unit/test_execution.py#L11)

## 问题二：为什么取最后一行？

### 把 `[1, 2, 6]` 摊成一张表

在第一个实验中，`prefix = [1, 2]` 记录的是“山水”的两个 ID。执行函数给它套上代表批次的外层列表，得到 `input_ids = [[1, 2]]`。对应的 `attention_mask = [[1, 1]]` 表示两个位置都有效。两份输入的形状都是 `(1, 2)`，表示一条请求、两个位置。换成“水山”，ID 会变成 `[[2, 1]]`，形状仍然是 `(1, 2)`。

模型返回的原始分数叫 `logits`。在本例第一次 `forward` 中，`logits` 的形状 `[1, 2, 6]` 表示 **1 条请求 × 2 个输入位置 × 6 个候选 token**。取出这条请求，剩下的就是两行六列。下表使用脚本实际返回的值：

| 输入位置 | 该位置已经读到的内容 | `?` | 山 | 水 | 清 | `<eos>` | `<end>` |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | 山 | 1 | 0 | 0 | 0 | 0 | 0 |
| 1 | 山水 | 1 | 0 | 0 | **2** | 0 | 0 |

对因果语言模型，位置 0 只能利用“山”的信息，位置 1 才能利用完整的“山水”。我们要预测“山水”之后的 token，因此只取位置 1 的分数，不会把两行的最高分各取一个作为两个新增 token。本版只接收无填充的单条输入，最后一个位置就是最后一个有效位置。脚本并不计算上下文，它特意把第一行的最高分放在 `?` 上，让取错行的错误更容易暴露。

```python
scores = logits[0, -1]             # 第 0 条请求，最后一个输入位置的全部候选分数
winner = int(scores.argmax().item())
```

分数依次是 `[1, 0, 0, 2, 0, 0]`。**最高分是 2，最高分所在的列编号是 3。** `argmax()` 返回编号 3，查词表得到“清”。这里不需要先算 softmax，因为它不改变最高分所在的位置。

在上限为 2、脚本为 `[3, 4]` 的那条请求中，第二次输入变成了“山水清”。位置数从 2 增加到 3，词表仍然有 6 个候选，形状变成 `[1, 3, 6]`。同一个 `-1` 现在取位置 2，选出 ID 4。

如果直接对整张 `[1, 2, 6]` 表调用不指定轴的 `argmax()`，返回的是展平后的下标 `1 × 6 + 3 = 9`。词表只有 0 到 5 这六个 ID。先取末行再选最大值，才会得到词表中的 ID 3。

### 哪一段代码做哪件事？

```mermaid
flowchart TD
    A{输入和预算是否合法？} -->|否| X[抛出异常，不执行 forward]
    A -->|是| Z{新增上限为零？}
    Z -->|是| G[解码新增 ID]
    Z -->|否| B[next_token_logits 加上批次维]
    B --> C[后端 forward 计算所有位置的分数]
    C --> D[next_token_logits 检查形状并返回末行]
    D --> E[Engine 选出 ID 并追加到前缀]
    E --> F{遇到结束符或额度用完？}
    F -->|否| B
    F -->|是| G
```

v0.2.0 的生成循环直接取末行。v0.3.0 的提交 `6772d2b` 将一次模型调用和末行提取放入 [execution.py](../../../mini_vllm/execution.py#L1)。[Engine](../../../mini_vllm/engine.py#L98) 仍然决定何时再调用一次模型。真实后端的 [forward](../../../mini_vllm/transformers_backend.py#L30) 会把列表转成设备上的张量，并以 `use_cache=False` 执行完整前缀。

## 问题三：为什么还要检查形状？

假如引擎送入了“山水”，后端却误删了位置 1 的整行，只保留位置 0（读到“山”时）对下一个 token 的六个分数，形状就变成 `[1, 1, 6]`。取 `logits[0, -1]` 会报错吗？**不会。** 只有一行时，那一行既是第一行又是最后一行。程序能继续执行，却可能在回答另一个问题。

[本版的执行函数](../../../mini_vllm/execution.py#L1)检查维度数、批次大小、输入位置数和词表维是否非空。下面是完整函数：

```python
def next_token_logits(backend, prefix, mask):
    """Run one unpadded full prefix and return the last position's scores."""
    logits = backend.forward([prefix], [mask])
    shape = tuple(logits.shape)
    if len(shape) != 3 or shape[:2] != (1, len(prefix)) or shape[2] == 0:
        raise ValueError(f"expected logits [1, {len(prefix)}, vocab>0], got {shape}")
    return logits[0, -1]
```

| 如果输入是“山水”，实际返回 | 不满足哪个约定 |
|---|---|
| `[2, 6]` | 缺少批次维，只有两个维度。 |
| `[2, 2, 6]` | 送入一条请求，却收到两条请求的结果。 |
| `[1, 1, 6]` | 本版约定每个输入位置返回一行，两位置只给了一行。 |
| `[1, 2, 0]` | 没有任何候选词，无法选出下一个 ID。 |

### 实验二：故意只留下第一行

在本项目根目录运行，除标准库外只需 NumPy。先直接切片，再把同一份错误输出交给项目的真实执行函数。观察哪一种写法能在选词前发现异常。

```python
import numpy as np
from unittest.mock import Mock
from mini_vllm.execution import next_token_logits

bad = np.array([[[1, 0, 0, 0, 0, 0]]])
print(int(bad[0, -1].argmax()))
backend = Mock()
backend.forward.return_value = bad
try:
    next_token_logits(backend, [1, 2], [1, 1])
except ValueError as error:
    print(error)
```

```text
0
expected logits [1, 2, vocab>0], got (1, 1, 6)
```

形状只能告诉我们少了一行，不能告诉我们剩下的是哪一行。即使后端有意只保留正确的最后一行，也不符合 v0.3.0 的接口约定。其他实现可以明确约定只返回末行，不能据此认定它们算错了。[四种异常的测试](../../../tests/unit/test_execution.py#L23)

这个函数也没有核对词表大小是否与分词器一致。例如，向这个函数传入两个位置，返回形状为 `[1, 2, 7]` 的分数表仍能通过形状检查，即使本例词表只有六项。下面再看一种连形状都完全相同的错误。

## 问题四：六个候选分数从哪里来？

### 分清权重、隐藏向量和输出分数

前面的脚本直接指定最高分列，不做矩阵乘法。这里换成 GPT-2 的计算方式：模型先为每个输入位置算出一个**隐藏向量**，再由输出层 `lm_head` 把它映射成各候选 token 的分数。

以[权重测试的微型 GPT-2](../../../tests/unit/test_weights.py#L19)为例，每个隐藏向量有 4 个数，词表大小为 6。这两个数来自测试配置，不是所有 GPT-2 的固定参数。下表省略批次维，只看一条请求：

| 对象 | 形状 | 一行代表什么 | 换一个提示词后 |
|---|---|---|---|
| 输出层权重 `W` | `[6, 4]` | 一个候选词的四个参数 | 同一模型复用这张表 |
| 模型末层表示 `H` | `[位置数, 4]` | 一个输入位置的隐藏向量 | 由本次输入重新算出 |
| 输出分数 `H @ W.T` | `[位置数, 6]` | 一个输入位置对六个候选的分数 | 由本次输入重新算出 |

`W` 的每一行对应一个候选 token。输出层用同一张权重表，分别给“山”和“水”这两个位置的隐藏向量打分。具体来说，`H` 的每一行都与 `W` 的六行分别做点积，得到六个分数。两个位置的隐藏向量不互相做点积。

用 NumPy 写成 `H @ W.T`，其中 `@` 表示矩阵乘法，`W.T` 是 `W` 的转置。形状变化为 `[2, 4] @ [4, 6] → [2, 6]`。结果的每一行对应一个输入位置，每一列对应一个候选 token。再加上批次维，形状就是 `[1, 2, 6]`。

### 实验三：交换两行，形状不变，结果变了

沿用问题一的脚本词表，手工构造一个矩阵来演示乘法。它不是权重测试使用的矩阵，也不是训练得到的参数。假设最后一个位置的隐藏向量 `h = [1, 0, 1, 0]`。在这个无偏置输出层中，第 `i` 个候选的分数就是 `W` 第 `i` 行与 `h` 的点积。

例如，“清”的权重行是 `[1, 0, 1, 0]`，所以它的分数是 `1×1 + 0×0 + 1×1 + 0×0 = 2`。下面只算最后一个位置。`h` 是一维数组，`W @ h` 和 `h @ W.T` 都得到六个分数。固定 `h` 和词表不变，只交换权重的第 2、3 号行（“水”和“清”），`argmax` 会选谁？

```python
import numpy as np

h = np.array([1, 0, 1, 0])
W = np.array([
    [1, 0, 0, 0],  # ID 0：?
    [0, 1, 0, 0],  # ID 1：山
    [0, 0, 0, 1],  # ID 2：水
    [1, 0, 1, 0],  # ID 3：清
    [0, 1, 0, 1],  # ID 4
    [0, 2, 0, 0],  # ID 5
])
wrong = W.copy()
wrong[[2, 3]] = wrong[[3, 2]]
for matrix in (W, wrong):
    scores = matrix @ h
    print(matrix.shape, scores.tolist(), int(scores.argmax()))
```

```text
(6, 4) [1, 0, 0, 2, 0, 0] 3
(6, 4) [1, 0, 2, 0, 0, 0] 2
```

两个矩阵大小相同，输出都包含六个分数，赢家却从“清”变成了“水”。如果损坏的矩阵仍有正确的名字和形状，加载报告也可能没有异常。**名字和形状都匹配，也不能证明每个数都对。** 要发现这个错误，需要和可信的原始张量逐元素比较，或用能区分这两行的已知输入做对照。

## 问题五：权重名字不同怎么办？

### 从硬盘上的名称走到模型参数

模型快照里保存了许多带名字的张量。微型 GPT-2 需要名叫 `lm_head.weight` 的输出权重，测试快照里却把它叫作 `output.weight`。已确认两者含义和布局相同，才可以用别名把它们对应起来：

```python
# 调用示意：model_dir 须指向使用该别名的兼容快照
from mini_vllm import load_model

engine = load_model(model_dir, weight_aliases={"output.weight": "lm_head.weight"})
```

读作“把快照里的 `output.weight` 加载到模型的 `lm_head.weight`”。左边是文件里的名字，右边是模型里的名字。这个映射只改加载时的查找规则，不改磁盘文件，不会转置矩阵，也不能修复上一节的错行。原生名称已经匹配时不需要传别名。

前面为了便于理解，先看了选词，再回头看加载。用 `load_model(model_dir)` 构造引擎时，后端先加载模型。之后在同一个引擎上多次调用 `generate` 会复用该模型，不会每次请求都重新读权重。问题一注入了现成后端，所以跳过了这条加载路径；注入后端时同时传非空 `weight_aliases` 会被拒绝。

```mermaid
flowchart TD
    A[load_model 指定本地模型目录] --> B[后端读取配置和分词器]
    B --> C{提供了非空别名表吗？}
    C -->|是| D[检查源键和目标名]
    D -->|通过| E[Transformers 构建模型并装入张量]
    C -->|否| E
    D -->|检查失败| F[报错并指出参数名]
    E --> G{加载报告有问题吗？}
    G -->|有| F
    G -->|无| H[返回评估模式的模型]
```

调用顺序：[load_model](../../../mini_vllm/__init__.py#L4) → [TransformersBackend 初始化](../../../mini_vllm/transformers_backend.py#L8) → [load_weights](../../../mini_vllm/weights.py#L33)。提交 `85f2662` 增加了两种检查：只有传入非空别名表时才预查映射；无论是否传别名，`from_pretrained` 返回后都要检查加载报告。

### 装入前：同一个目标能有两个来源吗？

有显式别名时，[`_exact_renames`](../../../mini_vllm/weights.py#L10) 先读取键名。分片快照查 `model.safetensors.index.json` 的 `weight_map`；单文件快照从 `model.safetensors` 的文件头枚举键。

假设传入了上面的别名，同时快照中有 `output.weight` 和 `lm_head.weight`。前者按别名映射到 `lm_head.weight`，后者按原名也指向它。加载器无法判断想保留哪张表，因此在读取权重数据前就报 `both map to lm_head.weight`。即使两张表碰巧数值相同，也不会靠读取顺序决定谁覆盖谁。

同一个函数还会拒绝不存在的源键和链式别名，例如 `a → b → c`。这一步不检查模型是否真的有目标参数；若把 `lm_head.weight` 拼错，后面还要看模型库返回的报告。检查通过后，它把源名转成精确匹配规则 `^output\.weight$`。转义点号并限制首尾，避免误匹配其他参数名。

### 装入后：为什么写了 `ignore_mismatched_sizes=True` 仍会报错？

看 [load_weights 的加载和报告检查](../../../mini_vllm/weights.py#L39)。代码分两步执行：

1. `from_pretrained` 按配置构造模型，读取本地快照，处理数据类型、设备放置和张量赋值。`output_loading_info=True` 要求返回报告；`ignore_mismatched_sizes=True` 让库能先收集形状不匹配的信息。
2. `load_weights` 遍历报告。只要有一项非空，就把字段名和相应条目写入 `ValueError`，不把临时模型交给后端。只有检查通过才返回 `model.eval()`。`eval()` 切换到评估模式，本身不负责核对参数。

例如，测试快照只有 `[5, 4]`，而模型需要 `[6, 4]`。`mismatched_keys` 会列出参数名和两种形状，加载器据此拒绝这份快照。与别名冲突不同，此时模型库可能已经分配了临时模型，查错的时间和内存成本也更高。

## 问题六：怎样定位并验证问题？

### 先看报错出现在哪一步

| 现象或错误字段 | 先查什么 | 对应测试 |
|---|---|---|
| `exceeds context window` | 编码后长度加新增上限是否超窗？这时还没有执行 `forward`。 | [预算与调用次数](../../../tests/unit/test_execution.py#L11) |
| `expected logits` | 输入长度、批次维和实际返回的最后一维。 | [四种异常形状](../../../tests/unit/test_execution.py#L23) |
| `both map to` | 快照是否同时存了旧名和目标名？ | [别名冲突](../../../tests/unit/test_weights.py#L57) |
| `missing_keys` | 是否少了模型必需的 `transformer.ln_f.bias`？ | [缺键](../../../tests/unit/test_weights.py#L40) |
| `unexpected_keys` | 快照是否多出模型不认识的 `extra.weight`？ | [多余键](../../../tests/unit/test_weights.py#L45) |
| `mismatched_keys` | 收到的 `[5, 4]` 与目标 `[6, 4]` 差了哪一维？ | [矩阵少一行](../../../tests/unit/test_weights.py#L50) |
| 没有报错，但怀疑装错了表 | 逐元素比较目标参数与参考张量；这个测试还单独核对了输入嵌入，不代表检查了所有其他参数。 | [正常别名装载](../../../tests/unit/test_weights.py#L35) |

### 只用 CPU 如何验证？

从仓库根目录运行。先装好 NumPy 即可做前面的三个实验，并运行本版的 2 项执行测试：

```shell
python -B -m unittest discover -s tests/unit -p test_execution.py -v
```

接下来要用真实的临时快照。按[环境附录](../v0.1.0/02-test-environment.md)准备虚拟环境并安装 [requirements.txt](../../../requirements.txt) 中的依赖。以下测试会自己创建微型 GPT-2 配置、分词器和 safetensors 文件，不需要下载模型权重。

```shell
python -B -m unittest discover -s tests/unit -p test_weights.py -v
python -B -m unittest discover -s tests/unit -v
```

[权重测试的准备步骤](../../../tests/unit/test_weights.py#L15)关闭了输入嵌入和输出权重的共享，方便单独检查两张表。它把 `0` 到 `23` 排成 `[6, 4]`，用 `output.weight` 这个名字写入快照。装回后，`model.lm_head.weight[3]`（下标 3，即从上往下第 4 行）应当是 `[12, 13, 14, 15]`。测试实际比较全部 24 个元素，还会检查输入嵌入 `transformer.wte.weight` 是否仍和原值一致。

这里有两套不同的六词表：脚本后端把 ID 4 和 5 都当作结束符；本测试构造的微型 GPT-2 把 ID 4 设为句点，只有 5 是结束符。权重测试核对张量，不要求微型 GPT-2 也生成“清”。

[历史记录](../../../CHANGELOG.md)中，v0.2.0 有 11 项测试，执行接口新增 2 项，权重加载新增 5 项，v0.3.0 合计 18 项通过。18 是当时整套测试的通过数，不是单独运行某个文件的预期数量，也不代表你本次运行的结果。

### 在单卡上对照真实模型

这一步用于复现历史实验。按[单卡运行附录](../v0.1.0/02-test-environment.md)核对模型快照、显存和设备，设好 `MODEL_DIR` 与 `ALLOCATED_GPU_UUID`。历史使用 Qwen3.6-35B-A3B 原生键名、BF16、26 个分片，约 66.97 GiB；还需为激活和临时张量预留显存。下面使用 Bash：

```bash
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="$ALLOCATED_GPU_UUID" python -B -m experiments.compare_single --model-dir "$MODEL_DIR" --max-model-len 14
```

[对照程序](../../../experiments/compare_single.py#L195)让手写循环和模型库在同一实例上关闭缓存、贪心生成。输入 `The first eight prime numbers are` 的历史编码是 `[760, 1118, 7810, 9944, 4947, 513]`。生成 1 步得到 `[220]`；生成 8 步得到 `[220, 17, 11, 220, 18, 11, 220, 20]`，均因长度停止。除了逐个比较输出 ID，还要核对两端每一步的实际输入和 mask。

**为什么对照日志里不止 8 次调用？** [脚本入口](../../../experiments/compare_single.py#L254)先单独执行一次 `forward` 检查输出形状，然后试生成 8 个 token 来确认提示词不会提前触发 EOS。正式对照还分别运行 1 步和 8 步两组实验，每组都跑手写循环和库端参考。只看 8 步这组时，`manual` 有 8 次、`reference` 也有 8 次。这是两次独立生成，不是一条请求生成每个 token 都需要两次 `forward`。

**留给下一版的问题：** 输入 6 个 token，生成 8 个，最终长度是 14。为什么第 8 次 `forward` 只收到 13 个？因为最后一个 token 是这次调用后才选出来的。再看 8 次输入长度 `6, 7, 8, 9, 10, 11, 12, 13`：前面 6 个位置每次都要重新计算吗？这正是下一版引入 KV Cache 时要解决的问题。

---

**上游对读** · 固定提交 `13148496dec601c2ccecb732ce9cc3c073c3e440`。沿 `vllm/v1/worker/gpu/model_runner.py::load_model` 查看谁构造并持有模型，再看 `vllm/model_executor/models/utils.py::WeightsMapper.apply` 怎样映射名称及分片信息。本版只处理精确的一对一别名，底层张量加载和模型专用转换由 Transformers 完成。

[返回教程目录](../README.md) · [预算检查](../v0.2.0/01-request-budget.md) · [执行测试](../../../tests/unit/test_execution.py) · [权重测试](../../../tests/unit/test_weights.py)
