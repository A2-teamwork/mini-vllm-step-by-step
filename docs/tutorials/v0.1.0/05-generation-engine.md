# v0.1.0 开发教程 · 从一次 forward 到完整的文本生成

假设调用方写下 `engine.generate("山水", 8)`。模型只会给出词表中每个候选 token 的分数。谁把文字变成模型输入？谁决定取哪个 token？为什么有时只调用两次模型就返回？本课用一个能手算的六词词表实现这次调用，再用相同的引擎解释 Qwen3.6-35B-A3B 在 H20 上的八步轨迹。

阅读基线是验收提交 `1141268`。可以先在 CPU 上完成第 1 至 4 节，最后再看真实权重。机房登录、虚拟环境、国内镜像和选卡的逐条命令见[测试环境教程](04-test-environment.md)。

## 1. 先确定一次 forward 能回答什么

设已有 token 为 $x_1,\ldots,x_L$，要续写 $y_1,\ldots,y_N$。条件概率的链式法则把整段续写的概率分解为

$$
P(y_1,\ldots,y_N\mid x)=\prod_{t=1}^{N}P(y_t\mid x,y_1,\ldots,y_{t-1}).
$$

这解释了循环里的依赖关系。第一步的条件只有 prompt，第二步的条件还包括刚选出的 $y_1$。在因果语言模型中，位置 $i$ 的输出用于预测它后面的 token；因果约束使它只能使用截至该位置的上下文。对于长度为 $L$、没有 padding 的输入，最后一个位置看过完整前缀，取它的输出才能回答“接下来是什么”。原始 Transformer 论文第 3.1 节解释了自回归解码及位置错开的输入输出，第 3.4 节解释了词表投影与 softmax。[Vaswani 等，Attention Is All You Need](https://arxiv.org/html/1706.03762v7)

本版采用贪心策略。设末位置对候选 $i$ 的分数为 $z_i$，softmax 将它转换为 $p_i=\exp(z_i)/\sum_j\exp(z_j)$。对有限实数分数，指数函数严格递增，各项分母相同，因此分数最高的候选也是概率最高的候选。代码可以直接对 logits 取 argmax。这个推导说明了**怎样实现每一步的贪心选择**。选择贪心作为首版策略是工程取舍：每一步都有明确的预期 ID，便于和参考实现精确比较。逐步最大化条件概率只保证当前步的选择，整句概率还取决于后续各项。[Transformers 5.3.0 的解码策略](https://huggingface.co/docs/transformers/v5.3.0/en/generation_strategies)

## 2. 从公开入口找到各模块的职责

| 模块与源码 | 接收什么，交付什么 | 为什么放在这里 |
|---|---|---|
| [模型入口 · load_model](../../../mini_vllm/__init__.py) | 接收本地模型目录或已构造的 backend，返回持有它的 Engine | 加载一次后可处理多个独立调用。通过同一个入口注入假后端，CPU 用例也会执行生产循环 |
| [模型适配 · TransformersBackend](../../../mini_vllm/transformers_backend.py) | 持有 tokenizer、模型和 EOS 集合。encode 给出 IDs、mask，forward 返回 logits，decode 将新增 IDs 转为文本 | 词表、权重格式和具体模型类取决于快照。把这些细节集中起来，循环只需了解分数、token 与停止条件 |
| [请求执行 · Engine 与 _Trace](../../../mini_vllm/engine.py) | generate 接收文本和上限，返回新增文本。内部 _generate_ids 保存本次请求的前缀、mask、每步输入长度、新增 IDs 和停止原因 | 前缀属于一次请求。用局部列表承载，连续调用同一模型时，每个请求从自己的输入开始 |
| [确定性后端与单元测试](../../../tests/unit/test_generate.py) | 按脚本生成各位置的分数，记录实际收到的 IDs 和 mask | 可以指定第一步即 EOS、首末位置答案不同等条件，直接检验循环中的具体分支 |
| [单卡对照 · compare_single](../../../experiments/compare_single.py) | 让同一模型分别走手写循环和库 generate，核对新增 IDs、输入边界与显存 | 库的生成接口在此担当参考端。两端共享权重，参考端自己维护生成状态，可以发现追加、切片和停止条件的差异 |

沿真实请求读代码时，从 `load_model` 进入后端构造函数。它用 `AutoConfig` 解析本地配置，按 `architectures[0]` 查找模型类，从同一目录读取 tokenizer 和权重。这里采用 Hugging Face Transformers 是本项目的实现选择。它提供该快照所需的模型前向计算和可独立调用的参考生成接口。实际的兼容性证据是 103 的系统环境在 `qwen3_5_moe` 配置解析处失败，项目虚拟环境中的 5.3.0 成功识别并运行 `Qwen3_5MoeForConditionalGeneration`。[预检记录](03-qwen36-preflight.md) · [已验证的直接依赖](../../../requirements.txt)

## 3. 手写循环，每一步只改本请求的状态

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

## 4. 自己运行这个例子，再检查一次错误实现

安装 NumPy 后，在仓库根目录运行下面的命令。它使用测试文件里的六词后端，调用公开的 `engine.generate`。

```bash
python -B -c "import runpy; from mini_vllm import load_model; b=runpy.run_path('tests/unit/test_generate.py')['ScriptedBackend']([3,4]); print(load_model(None, backend=b).generate('山水',8)); print(b.calls)"
python -B -m unittest discover -s tests/unit -v
```

第一条应打印“清”，接着打印上表中的两组前缀和 mask。第二条收集 3 个用例。阅读断言时，可以先预测哪一条会发现下面的错误，再对照测试源码。

| 假设引入的错误 | 能观察到的现象 | 对应测试 |
|---|---|---|
| 把末位置索引改为 0 | 首步会选出 ID 0。第二次调用的前缀已经偏离 `[1,2,3]` | test_last_position_and_new_text |
| 只识别 EOS 4 | 首步输出另一结束符 5 后会多做一次 forward | test_first_step_eos |
| 只传新 token，或漏追加 mask | 下一步后端收到的完整 IDs、有效位或长度和期望不同 | test_eight_full_prefixes |

## 5. 为什么先做完整前缀重算，再考虑缓存

不使用 cache 时，每一轮只依赖已知的前缀和 mask，失败可以从一行输入独立重放。代价可以直接数出来。长度为 6 的 prompt 连续生成 8 步，forward 的输入长度依次为 6 至 13，合计处理 76 个位置。若后续实现支持缓存并能逐 token 更新，则首次处理 6 个位置，后 7 次各输入 1 个，共输入 13 个位置。这个算式只统计送入 forward 的位置数，实际耗时还受模型算子、访存和调度影响。本版采用 `use_cache=False` 建立正确性基线，后续版本可以沿同一条请求验证增量计算。

模型对象在后端初始化时调用 `eval()`，使受训练模式影响的层进入评估模式。forward 使用 `torch.inference_mode()`，省去训练所需的自动微分记录。设备实测采用 `cuda:0` 和原生精度，目的在于固定对照条件。两端共用同一模型实现，因此相等的 IDs 能验证本例的生成逻辑，模型权重和底层算子的独立正确性仍需其他证据。

## 6. 把六词例子换成真实模型

对照脚本将 `The first eight prime numbers are` 编码一次，得到初始 IDs `[760,1118,7810,9944,4947,513]` 和六个有效位。在同一 H20、同一模型实例上，先用参考端试跑，确认该输入可连续生成八步。正式对照分别运行上限 1 与 8，两个生成端都关闭缓存和采样，并使用同一组 EOS 与 pad。手写端从初始 IDs 的副本开始，参考端从相同初始值创建自己的张量，因此后续状态是各自推导出来的。

| 核对点 | 真机记录 | 可以发现什么 |
|---|---|---|
| 第一次 forward | logits 为 BF16，形状 `[1,6,248320]` | 检查批次、前缀和词表轴是否与循环约定一致 |
| 上限 1 | 两端均生成 `[220]`，均按长度停止 | 独立检查第一步选词和参考输出去除 prompt 后的边界 |
| 上限 8 | 两端均生成 `[220,17,11,220,18,11,220,20]` | 核对第一次选择传回模型后，后七次的轨迹是否持续一致 |
| 第八次 forward | 两端前缀均为 `[760,1118,7810,9944,4947,513,220,17,11,220,18,11,220]`，mask 含 13 个 1 | 第八个输出 ID 20 要在这次 forward 之后才产生 |

`observe` 把 pre-hook 挂在模型对象上，在真正进入 forward 时记录两端各自的 IDs 和 mask。`check_rows` 要求第 $t$ 步输入等于 prompt 加上本端前 $t-1$ 个输出。参考端返回的完整序列先按初始长度切片，再与手写端逐 ID 比较。若首次分歧发生在第 2 步，先检查双方第 2 次输入是否相同。输入不同可沿第 1 步选词和追加过程回查，输入相同则检查 logits 选取、配置与停止条件。这比只比较最后显示的字符串更容易定位问题。[对照脚本](../../../experiments/compare_single.py)

该版本实测的 1026 个参数张量全部以 BF16 放在同一张卡，另有 3 个 FP32 buffer。原精度快照张量约 66.97 GiB，这一输入八步对照的 PyTorch 峰值 allocated 为 70,904,138,752 字节。前者来自分片索引，后者是实测运行中的分配器统计，两者的计算口径不同。环境安装、显存各阶段数据和可复现命令见[第四课](04-test-environment.md)。

## 7. 与 vLLM 源码对读

只读参考的 vLLM commit 为 `13148496dec601c2ccecb732ce9cc3c073c3e440`。从 `vllm/entrypoints/common/offline.py::_run_engine` 开始，它在有未完成请求时调用 `self.llm_engine.step()`。`vllm/v1/engine/llm_engine.py::LLMEngine.step` 从 engine core 取输出，随后交给 output processor。`vllm/v1/engine/output_processor.py::process_outputs` 把当步新增 IDs 交给对应请求的 detokenizer 更新状态。读这条链时可以一直追问“谁拥有这个请求到目前为止生成的 ID”。在教学版里，答案就在一次调用的 `_Trace.new_ids` 中，结束时 `Engine.generate` 把它交给后端解码。后续引入多个同时在途的请求时，每条生成轨迹都需要明确的归属。[第一课的源码对照](01-single-request.md)
