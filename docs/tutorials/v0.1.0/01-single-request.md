# v0.1.0 · 单请求生成引擎的架构与数据流

[教程目录](../README.md) · v0.1.0 · 第 01 课　|　[源码：Engine.generate](../../../mini_vllm/engine.py#L27) · [对应测试](../../../tests/unit/test_generate.py#L33) · [单卡附录](02-test-environment.md)

[模块关系](#模块怎样连接) · [手算两步](#手算一次山水续写) · [运行示例](#自己运行这个例子再检查一次错误实现) · [真实后端](#从快照构造真实后端) · [上游对读](#与-vllm-源码对读)

v0.1.0 从零实现单请求生成。假设调用方写下 `engine.generate("山水", 8)`。模型只会给出词表中每个候选 token 的分数。谁把文字变成模型输入？谁决定取哪个 token？为什么有时只调用两次模型就返回？本课用一个能手算的六词词表实现这次调用，再用相同的引擎解释 Qwen3.6-35B-A3B 的八步轨迹。

## 模块怎样连接

**模块关系图**从左到右读。沿上方的加载入口看谁持有模型，沿 `generate` 看谁持有本次请求的状态。

```mermaid
flowchart LR
    User["调用方"] -->|load_model| Factory["模型入口"]
    Factory -->|构造并返回| Engine["Engine"]
    Factory -->|默认创建| Backend["TransformersBackend"]
    User -->|generate| Engine
    Engine -->|持有 backend| Backend
    Backend -->|encode / decode| Tok["tokenizer"]
    Backend -->|forward| Model["模型实例"]
    Engine -->|每次请求创建| Trace["_Trace"]
```

加载时，入口把一个后端交给 Engine，后端持有权重和 tokenizer。请求到来后，Engine 创建局部 prefix、mask 和 _Trace；请求结束后，下次调用仍可复用原来的模型。例子里的 ScriptedBackend 可以占据图中后端的位置，它提供相同的方法和 EOS 集合。这个边界使得换词表和模型时，前缀更新与停止规则仍由同一段代码执行。

## 先确定一次 forward 能回答什么

设已有 token 为 $x_1,\ldots,x_L$，要续写 $y_1,\ldots,y_N$。条件概率的链式法则把整段续写的概率分解为

$$
P(y_1,\ldots,y_N\mid x)=\prod_{t=1}^{N}P(y_t\mid x,y_1,\ldots,y_{t-1}).
$$

这解释了循环里的依赖关系。第一步的条件只有 prompt，第二步的条件还包括刚选出的 $y_1$。在因果语言模型中，位置 $i$ 的输出用于预测它后面的 token；因果约束使它只能使用截至该位置的上下文。对于长度为 $L$、没有 padding 的输入，最后一个位置看过完整前缀，取它的输出才能回答“接下来是什么”。原始 Transformer 论文第 3.1 节解释了自回归解码及位置错开的输入输出，第 3.4 节解释了词表投影与 softmax。[Vaswani 等，Attention Is All You Need](https://arxiv.org/html/1706.03762v7)

本版采用贪心策略。设末位置对候选 $i$ 的分数为 $z_i$，softmax 将它转换为 $p_i=\exp(z_i)/\sum_j\exp(z_j)$。对有限实数分数，指数函数严格递增，各项分母相同，因此分数最高的候选也是概率最高的候选。代码可以直接对 logits 取 argmax。这个推导说明了**怎样实现每一步的贪心选择**。选择贪心作为首版策略是工程取舍：每一步都有明确的预期 ID，便于和参考实现精确比较。逐步最大化条件概率只保证当前步的选择，整句概率还取决于后续各项。[Transformers 5.3.0 的解码策略](https://huggingface.co/docs/transformers/v5.3.0/en/generation_strategies)

### “水”这一行为什么能预测“清”？

把“山水”排成两行，想象训练时把答案向左错开一格。位置 0 读到“山”，这一行用于预测紧接“山”的词；位置 1 已经读到“山水”，这一行用于预测紧接“山水”的词。两行在一次 forward 中都能算出来，因为因果注意力只允许每行读取当前位置和它左侧的位置。

| 本行所在位置 | 可见的输入位置 | 本行分数回答的问题 |
|---|---|---|
| 0（山） | 0 | 给定“山”，下一个 ID 是什么？ |
| 1（水） | 0、1 | 给定“山水”，下一个 ID 是什么？ |

传给后端的 `attention_mask=[1,1]` 表示两个位置都装有真实 token。模型内部还会施加因果约束，所以第一行依然看不到“水”。读下面的时序图时，可以把每次 `logits[0,-1]` 理解为选择**条件恰好等于当前完整前缀**的那一行。追加“清”后，这一行就从位置 1 移到位置 2。[脚本后端与末位置断言](../../../tests/unit/test_generate.py)

## 新增代码模块 · 从加载入口到请求状态

v0.1.0 首次建立下列模块。读图时可以按对象的寿命找到源码位置。`load_model` 在加载时连接 Engine 与后端，`Engine._generate_ids` 在每次请求时创建 `_Trace`。前者让多次调用分摊加载成本，代价是权重需要常驻设备。后者让两个请求各自记录新增 ID 和停止原因，轨迹占用的空间随实际生成步数线性增长。下节用“山水”走一遍这段循环。

| 模块与源码 | 接收什么，交付什么 | 为什么放在这里 |
|---|---|---|
| [模型入口 · load_model](../../../mini_vllm/__init__.py) | 接收本地模型目录或已构造的 backend，返回持有它的 Engine | 加载一次后可处理多个独立调用。通过同一个入口注入假后端，CPU 用例也会执行生产循环 |
| [模型适配 · TransformersBackend](../../../mini_vllm/transformers_backend.py) | 持有 tokenizer、模型和 EOS 集合。encode 给出 IDs、mask，forward 返回 logits，decode 将新增 IDs 转为文本 | 词表、权重格式和具体模型类取决于快照。把这些细节集中起来，循环只需了解分数、token 与停止条件 |
| [请求执行 · Engine 与 _Trace](../../../mini_vllm/engine.py) | generate 接收文本和上限，返回新增文本。内部 _generate_ids 保存本次请求的前缀、mask、每步输入长度、新增 IDs 和停止原因 | 前缀属于一次请求。用局部列表承载，连续调用同一模型时，每个请求从自己的输入开始 |
| [确定性后端与单元测试](../../../tests/unit/test_generate.py) | 按脚本生成各位置的分数，记录实际收到的 IDs 和 mask | 可以指定第一步即 EOS、首末位置答案不同等条件，直接检验循环中的具体分支 |
| [单卡对照 · compare_single](../../../experiments/compare_single.py) | 让同一模型分别走手写循环和库 generate，核对新增 IDs、输入边界与显存 | 库的生成接口在此担当参考端。两端共享权重，参考端自己维护生成状态，可以发现追加、切片和停止条件的差异 |

提交 `626fc67` 在 `mini_vllm/engine.py` 新增公开入口。读这三行时，可以跟踪同一个请求在哪一步从文本变成 ID，又在哪一步变回文本。

```python
def generate(self, prompt: str, max_new_tokens: int) -> str:
    input_ids, attention_mask = self.backend.encode(prompt)
    trace = self._generate_ids(input_ids, attention_mask, max_new_tokens)
    return self.backend.decode(trace.new_ids)
```

在下面的“山水”例子里，第一行得到输入 IDs `[1, 2]`，第二行生成的 `trace.new_ids` 为 `[3, 4]`。第三行只把这两个新增 ID 交给解码器，脚本后端跳过 EOS 4，调用者就收到“清”。

## 手算一次“山水”续写

**请求时序图**从上往下读。每个往返表示一次调用及其返回值，两次 forward 分别读取长度为 2 和 3 的前缀。

```mermaid
sequenceDiagram
    participant U as 调用方
    participant E as Engine
    participant B as ScriptedBackend
    U->>E: generate("山水", 8)
    E->>B: encode("山水")
    B-->>E: 前缀 1,2 和两个有效位
    E->>B: forward(两位置前缀与 mask)
    B-->>E: logits 形状 1 × 2 × 6
    E->>E: 末位置 argmax 得 3，追加 ID 和有效位
    E->>B: forward(三位置前缀与 mask)
    B-->>E: logits 形状 1 × 3 × 6
    E->>E: 追加 ID 4，命中 EOS
    E->>B: decode(新增 IDs 3,4)
    B-->>E: 清
    E-->>U: 清
```

从 `Engine.generate` 开始跟。它先执行 `input_ids, attention_mask = backend.encode(prompt)`。内部循环复制两份列表，检查输入非空、mask 等长且全为 1。这里的 mask 表示哪些输入位置有效，模型内部另外处理位置间的因果约束。复制初始值也使对照实验能够从相同的 prompt 独立启动两次。

下面摘出 `_generate_ids` 的循环主体。为便于对照，变量名称与仓库一致。

```python
for _ in range(max_new_tokens):
    trace.input_lengths.append(len(prefix))
    logits = self.backend.forward([prefix], [mask])
    token = int(logits[0, -1].argmax().item())
    prefix.append(token)
    mask.append(1)
    trace.new_ids.append(token)
    if token in self.backend.eos_ids:
        trace.stop_reason = "eos"
        break
```

方括号 `[prefix]` 添加了批次这一维。真实后端把它变为形状 `[1,L]` 的整数张量，模型返回 `[1,L,V]` 的 logits，其中 $V$ 是词表大小。`logits[0,-1]` 选中唯一请求的最后一个位置，留下 $V$ 个候选分数供 argmax。每追加一个 ID，就追加一个有效位，使下次 forward 的 IDs 和 mask 始终等长。

在假后端中，词表按 ID 排列为 `["?", "山", "水", "清", "<eos>", "<end>"]`。令脚本为 `[3,4]`，意思是两次 forward 分别把末位置候选 3、4 的分数设为 2。其他位置的候选 0 得 1 分，这足以让“误取首位置”在第一个 token 就暴露。

| 步 | forward 收到的前缀和 mask | 末位置六个候选的分数 | 选词后的状态 |
|---|---|---|---|
| 1 | `[[1,2]]`，`[[1,1]]` | `[1,0,0,2,0,0]` | 选 3，新增 IDs 为 `[3]`，继续 |
| 2 | `[[1,2,3]]`，`[[1,1,1]]` | `[1,0,0,0,2,0]` | 选 4，新增 IDs 为 `[3,4]`，命中 EOS |

先追加再检查 EOS，原始轨迹才能保留导致停止的那个 ID。公开接口只解码 `trace.new_ids`，tokenizer 过滤特殊 token，调用方得到“清”。把上限改为 1 也会显示“清”，但原始结果变成 `[3]`，停止原因变成 `length`。这说明为何测试需要同时观察可见文本、原始 IDs 与调用次数。

## 自己运行这个例子，再检查一次错误实现

安装 NumPy 后，在仓库根目录运行下面的命令。它使用测试文件里的六词后端，调用公开的 `engine.generate`。

```bash
python -B -c "import runpy; from mini_vllm import load_model; b=runpy.run_path('tests/unit/test_generate.py')['ScriptedBackend']([3,4]); print(load_model(None, backend=b).generate('山水',8)); print(b.calls)"
python -B -m unittest discover -s tests/unit -p test_generate.py -v
```

第一条应打印“清”，接着打印上表中的两组前缀和 mask。第二条收集 3 个用例。阅读断言时，可以先预测哪一条会发现下面的错误，再对照测试源码。

| 假设引入的错误 | 能观察到的现象 | 对应测试 |
|---|---|---|
| 把末位置索引改为 0 | 首步会选出 ID 0。第二次调用的前缀已经偏离 `[1,2,3]` | test_last_position_and_new_text |
| 只识别 EOS 4 | 首步输出另一结束符 5 后会多做一次 forward | test_first_step_eos |
| 只传新 token，或漏追加 mask | 下一步后端收到的完整 IDs、有效位或长度和期望不同 | test_eight_full_prefixes |

## 为什么先做完整前缀重算，再考虑缓存

不使用 cache 时，每一轮只依赖已知的前缀和 mask，失败可以从一行输入独立重放。代价可以直接数出来。长度为 6 的 prompt 连续生成 8 步，forward 的输入长度依次为 6 至 13，合计处理 76 个位置。若后续实现支持缓存并能逐 token 更新，则首次处理 6 个位置，后 7 次各输入 1 个，共输入 13 个位置。这个算式只统计送入 forward 的位置数，实际耗时还受模型算子、访存和调度影响。本版采用 `use_cache=False` 建立正确性基线，后续版本可以沿同一条请求验证增量计算。

模型对象在后端初始化时调用 `eval()`，使受训练模式影响的层进入评估模式。forward 使用 `torch.inference_mode()`，省去训练所需的自动微分记录。这两项设置分别控制层的运行方式与 PyTorch 的梯度记录。

## 从快照构造真实后端

`load_model(model_dir)` 创建 `TransformersBackend`，再把它交给 Engine。以 Qwen3.6-35B-A3B 为例，构造函数从同一份本地快照读取四类数据。

| 快照内容 | 谁读取 | 最终影响哪个步骤 |
|---|---|---|
| 模型配置 | AutoConfig 解析配置，后端按 architectures[0] 取模型类 | 该快照声明 Qwen3_5MoeForConditionalGeneration，实例决定 forward 的实现 |
| tokenizer 配置与词表 | AutoTokenizer 构造 tokenizer | encode 和 decode 共享同一套文本与 ID 的映射 |
| 权重索引与分片 | 模型类的 from_pretrained 加载权重 | dtype="auto" 按快照加载，传入 device 时用 device_map 放置整个模型 |
| generation_config 的 EOS | 后端读取模型的 generation_config.eos_token_id，缺省时读取 tokenizer 的 EOS | 后端将结束符整理成集合，Engine 可以识别多个终止 ID |

v0.1.0 的加载代码如下，`options` 指定 `local_files_only=True`。快照决定使用哪个模型类，安装的 Transformers 需要能解析该架构。

```python
model_class = getattr(transformers, config.architectures[0])
placement = {} if device is None else {"device_map": {"": device}}
self.model = model_class.from_pretrained(
    model_dir, config=config, dtype="auto", **placement, **options
)
self.model.eval()
```

## 模型后端的接口

`encode(prompt)` 交付一维 IDs 和等长 mask。Engine 给两者加上批次维度后，`TransformersBackend.forward` 在模型设备上构造张量，将整张分数表交回循环。

```python
device = self.model.device
return self.model(
    input_ids=torch.tensor(input_ids, device=device),
    attention_mask=torch.tensor(attention_mask, device=device),
    use_cache=False,
).logits
```

脚本后端和真实后端都提供这个接口，因此可以用六词脚本检验生产循环的选词和停止行为。真实后端的开销也体现在接口上，每步构造两个完整前缀张量，返回所有位置的分数，选词只使用末位置。

## 把六词例子换成真实模型

这里沿用 v0.1.0 的全前缀重算。若用当前分支的真实后端运行下方 `generate`，引擎会默认使用[第 06 课的增量解码](../v0.4.0/01-kv-cache-and-incremental-decoding.md#问题三缓存怎样逐步更新)；要核对下面列出的完整前缀，请用[附录中的对照脚本](02-test-environment.md#5-复查单卡资源启动对照)。

同一套接口可以处理更大的词表。Qwen3.6-35B-A3B 将 `The first eight prime numbers are` 编码为 `[760,1118,7810,9944,4947,513]`。第一次 forward 有六个输入位置，词表分数的形状为 `[1,6,248320]`。循环取末位置，得到 ID 220；第二次输入于是为 `[760,1118,7810,9944,4947,513,220]`，mask 增至七位。到第八次调用时，输入已包含前七个新增 ID，长度为十三。这和“山水”例子共用一次追加操作，差别只在后端如何取得下一张分数表。该快照的 EOS 集合为 `{248046,248044}`。选中任一结束符时，Engine 都会把该 ID 写入轨迹，后端解码时再过滤特殊 token。

```python
import os
from mini_vllm import load_model

engine = load_model(os.environ["MODEL_DIR"], device="cuda:0")
first = engine.generate("The first eight prime numbers are", max_new_tokens=1)
second = engine.generate("The first eight prime numbers are", max_new_tokens=8)
```

两次调用共用权重和 tokenizer。第二次从原 prompt 的六个位置开始，单独建立前缀和停止状态。真实模型的安装、快照检查和对照命令见[单卡运行附录](02-test-environment.md)。

## 与 vLLM 源码对读

只读参考的 vLLM commit 为 `13148496dec601c2ccecb732ce9cc3c073c3e440`。从 `vllm/entrypoints/common/offline.py::_run_engine` 开始，它在有未完成请求时调用 `self.llm_engine.step()`。`vllm/v1/engine/llm_engine.py::LLMEngine.step` 从 engine core 取输出，随后交给 output processor。`vllm/v1/engine/output_processor.py::process_outputs` 把当步新增 IDs 交给对应请求的 detokenizer 更新状态。读这条链时可以一直追问“谁拥有这个请求到目前为止生成的 ID”。在教学版里，答案就在一次调用的 `_Trace.new_ids` 中，结束时 `Engine.generate` 把它交给后端解码。后续引入多个同时在途的请求时，每条生成轨迹都需要明确的归属。

---

[项目首页](../../../README.md) · [教程目录](../README.md) · [下一课：02 请求预算与停止条件](../v0.2.0/01-request-budget.md)
