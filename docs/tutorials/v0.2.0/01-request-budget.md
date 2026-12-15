# v0.2.0 · 在第一次 forward 前检查请求预算

[教程目录](../README.md) · v0.2.0 · 第 02 课　|　[源码：Engine._validate_request](../../../mini_vllm/engine.py#L37) · [对应测试](../../../tests/unit/test_request_budget.py#L28)

[前后对比](#同一个请求两版分别怎样执行) · [检查位置](#新检查插在原调用链的哪一处) · [边界表](#手算边界与停止原因) · [运行测试](#复现)

上一课里，`engine.generate("山水", 8)` 已经能完成一次续写。tokenizer 把“山水”编码为 `[1,2]`，引擎做两次完整前缀 forward，依次选出“清”和 EOS，最后只解码新增 IDs，返回“清”。参数 8 给出了循环最多可以走多少步。现在给同一个服务加上**总共四个 token** 的窗口，它还能接下这个请求吗？[上一课的架构与调用链](../v0.1.0/01-single-request.md) · [“山水”的六词词表](../v0.1.0/01-single-request.md#手算一次山水续写)

## 同一个请求，两版分别怎样执行

把编码后的输入长度记为 P，请求的新增上限记为 M，服务窗口记为 C。继续用上一课的脚本 `[3,4]`，让模型先选“清”，再选 EOS。下面两行只改一个参数。

| 调用 | v0.1.0 的执行路径 | v0.2.0 设置 C=4 后的执行路径 |
|---|---|---|
| `generate("山水", 8)` | 从两个输入 ID 开始生成，第二步遇 EOS，返回“清” | 预算为 2+8=10，超过 4，抛出 ValueError，forward 零次 |
| `generate("山水", 2)` | 第二步追加 EOS，返回“清” | 预算为 2+2=4，进入原循环。两次 forward，新增 IDs 为 [3,4]，原因为 eos |

## 新增代码模块 · 窗口在哪里确定，预算在哪里执行

v0.2.0 改了三个已有模块。窗口在加载阶段确定一次，预算在每次请求编码后判断一次。

| 改动位置 | 新增的逻辑 | 对应的收益与代价 |
|---|---|---|
| `TransformersBackend.__init__` | 从 `config.get_text_config().max_position_embeddings` 读取并校验模型文本窗口 | 服务有快照提供的上界，配置须提供有效的正整数 |
| `load_model` → `Engine.__init__` | 传递可选的 `max_model_len`，默认采用模型上界。显式窗口大于已知上界时拒绝创建引擎 | 调用方可为同一快照设置更小的服务窗口，Engine 只需保存一个整数 |
| `Engine._generate_ids` | 在原有 mask 校验后检查 M 是非负整数并排除布尔值，再比较 `len(prefix) + M` 与窗口 | 超额请求执行零次 forward，提前遇 EOS 原本可能装得下的请求也按申请额度判断 |

提交 `c3911cf` 修改了 `mini_vllm/engine.py::Engine._generate_ids`。旧版在 mask 校验后只用 `if max_new_tokens < 0` 拒绝负数。新版在同一位置加入以下代码，下一行才创建轨迹并准备进入生成循环。[请求执行源码](../../../mini_vllm/engine.py)

```python
if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, Integral) or max_new_tokens < 0:
    raise ValueError("max_new_tokens must be a nonnegative integer")
max_new_tokens = int(max_new_tokens)
if len(prefix) + max_new_tokens > self.max_model_len:
    raise ValueError(f"prompt ({len(prefix)}) + max_new_tokens ({max_new_tokens}) "
                     f"exceeds context window ({self.max_model_len})")
```

在 Python 中 `True` 也满足 `isinstance(True, Integral)`，所以第一行单独检查 `bool`。对“山水”申请 8 步，第二个判断代入 `2 + 8 > 4`，异常中的三个数都来自这次请求，后端调用次数为 0。

## 设计收益：为什么在第一次 forward 前检查预算？

1. **调用方能预先知道长度上限。** v0.1.0 执行到某一步才知道是否遇到 EOS。“山水”若连续生成三个普通 token，总长度就会从 2 增至 5。v0.2.0 只接纳 `P + M ≤ C` 的请求。假设实际生成了 k 个 token，由于 `k ≤ M`，每一步都有 `P + k ≤ C`。即使模型一直没有选中 EOS，已接纳的请求也有足够的位置用完额度。
2. **模型省去超额请求的全部 forward。** 检查放在 tokenizer 之后，是为了把实际加入的特殊 token 也计入 P；放在第一次 forward 之前，是因为此时作决定所需的 P、M、C 已经齐全。上表第一行在 v0.1.0 做了两次 forward，输入长度分别为 2 和 3。在 v0.2.0 中，同一请求被拒绝，两次完整前缀计算都省掉了。
3. **调用方有明确的调整依据。** 超额时，错误信息会列出三项数值，例如 `prompt (2) + max_new_tokens (8) exceeds context window (4)`。调用方据此算出还能申请 `4 − 2 = 2` 个 token。若接受这个额度，只需修改 M 再提交，原 prompt 可以完整保留。

**这项保证的代价**是按最坏情况预留长度额度。上表第一行碰巧在第二步就遇到 EOS，实际结果装得下，服务仍按申请的 8 步拒绝它。实现上，Engine 保存一个窗口整数 C，每个请求增加常数级的类型检查、加法和比较。被拒绝的请求仍需支付编码、复制列表和检查 mask 的成本；长度检查本身只做整数运算。

## 新检查插在原调用链的哪一处

**单请求流程图。** 从上往下读。v0.1.0 从编码直接进入生成循环；v0.2.0 在两者之间插入菱形所示的预算判断。图中以合法的输入和非负整数 M 为前提，C 在加载引擎时已经确定。

```mermaid
flowchart TD
    T["编码 prompt，得到 P 个 token"] --> G{"v0.2.0 新增<br/>P + M ≤ C？"}
    G -->|是| L["沿用 v0.1.0 生成循环<br/>最多执行 M 次 forward"]
    G -->|否| E["抛出 ValueError<br/>执行 0 次 forward"]
    L --> D["解码新增 IDs，返回文本"]
    classDef added fill:#fff1c2,stroke:#8a6100,color:#292000
    class G added
```

把“山水”代入菱形：P=2、C=4。申请 M=2 时恰好装下，沿“是”进入生成循环；申请 M=8 时超额，沿“否”结束。本节把循环画成一个节点，末位置选词、追加 token 和检查 EOS 的逐步调用见[上一版的生成时序图](../v0.1.0/01-single-request.md#手算一次山水续写)。

`TransformersBackend` 从实际模型的 `config.get_text_config().max_position_embeddings` 读取文本上限。默认取该上限作为 C；调用 `load_model(..., max_model_len=4)` 可以缩小服务窗口。超过模型上限的服务配置会抛出 ValueError。自定义后端可以提供正整数属性 `max_model_len`，也可以在构造引擎时显式传入服务窗口。[加载入口](../../../mini_vllm/__init__.py) · [模型后端](../../../mini_vllm/transformers_backend.py)

P 取编码后的 `len(input_ids)`，自动加入的特殊 token 也占一个位置。单请求的 mask 应与 IDs 等长且全为 1。M 必须是非负整数，布尔值、浮点数和字符串会被拒绝。引擎要求 P 至少为 1，且 P + M ≤ C。由于 M ≥ 0，这也保证 P ≤ C。这个设计在执行前为整个请求预留额度；即使模型可能首步就遇到 EOS，超额请求也会直接报错，输入和生成上限都按调用方给定的值处理。

## 手算边界与停止原因

**为什么判断式用 `>` 拒绝，恰好相等仍能生成？** 从 0 开始给位置编号。设已生成 k 个 token，此时序列长度为 P+k，最后一个已写入的位置是 P+k−1。若还有一步可走，下一枚 token 会写入位置 P+k。服务窗口 C 的最后一个合法位置是 C−1，因此这一步需要 P+k<C。要保证申请的 M 步全部可走，只需在最后一次写入前代入 k=M−1，就得到 P+M≤C。M=0 时不会写入，只需检查输入本身装得下。

例如 P=3、M=1、C=4，唯一一次 forward 读取位置 0、1、2，选出的 ID 写到位置 3，请求随即结束。总长度达到了 4，整个过程只做了一次 forward。这也是边界用例需要同时断言**结果长度和调用次数**的原因。[恰好装满窗口的 UT](../../../tests/unit/test_request_budget.py)

沿用“山”=1、“水”=2、“清”=3、EOS 集合为 {4,5} 的小词表。P=3、M=1 时，唯一一次 forward 读入 `[[1,2,1]]` 和 `[[1,1,1]]`。若选出 3，新增 IDs 为 `[3]`，返回“清”，额度耗尽。若选出 5，循环先将 5 写入轨迹，再识别 EOS，所以原因为 `eos`，解码后的可见文本为空。

| C=4 时的请求 | 结果或断言 | forward 次数 |
|---|---|---:|
| P=3，M=1，选出 3 | 新增 [3]，length | 1 |
| P=4，M=0 | 新增 []，空串，length | 0 |
| P=4，M=1，或 P=5，M=0 | ValueError | 0 |
| P=0、mask 长度不符或含无效位 | ValueError | 0 |
| M 为负数、True、False、1.0、字符串或 None | ValueError | 0 |
| P=1，M=3，首步选出 5 | 新增 [5]，eos | 1 |
| P=3，M=1，唯一一步选出 5 | 新增 [5]，eos | 1 |

在上游 vLLM 的只读提交 `13148496dec601c2ccecb732ce9cc3c073c3e440` 中，`vllm/v1/core/sched/scheduler.py::_update_request_with_output` 逐个调用 `request.append_output_token_ids`，随后调用 `vllm/v1/core/sched/utils.py::check_stop`。后者先检查 EOS 与停止 token，再检查总长度和已生成数量，将结果写入 request.status。本课的对应状态在单次调用的 trace 中。P + M 的严格准入是本项目的服务策略。

## 复现

**基线复核。** 开发前 `refs/heads/v0.1.0` 与本地 `refs/heads/main` 同为 `626fc673cb1f5e75fc180d8c11088e089f3efa15`，引擎和 UT 无差异。`V0.2.0` 从该提交建立，实现与 UT 为 `c3911cf`。基线已支持合法零生成、追加后遇 EOS 停止和长度停止；本版为预算拒绝、窗口恰满和最后一步 EOS 补上断言。[生成循环](../../../mini_vllm/engine.py) · [历史 UT](../../../tests/unit/test_generate.py)

从仓库根目录运行。下面第一条只运行预算测试，安装 NumPy 即可。第二条运行当前检出版本的全套测试；在 v1.0.0 分支上，需要先安装完整依赖，命令为 `python -m pip install -r requirements.txt`。[环境准备](../v0.1.0/02-test-environment.md) · [新增 UT](../../../tests/unit/test_request_budget.py)

```shell
python -B -m unittest discover -s tests/unit -p test_request_budget.py -v
python -B -m unittest discover -s tests/unit -v
```

CPU 必验在 Windows / Python 3.12.10 下先收集并通过 8 项新增测试，再收集并通过全部 11 项，失败 0、跳过 0。Linux / Python 3.10.12 的同版本源码也通过全部 11 项。

单卡必验使用已分配且空闲的 H20 和本地 Qwen3.6-35B-A3B 快照。在激活的虚拟环境中设置下列变量后运行。该快照的权重索引和 tokenizer.json 的 SHA-256 前缀分别为 `41b9356101eb` 和 `5f9e4d4901a9`，26 个分片合计 71,903,776,776 字节。启动时 CUDA 可用 102,023,102,464 字节。

```bash
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="$ALLOCATED_GPU_UUID" \
  python -B -m experiments.compare_single --model-dir "$MODEL_DIR" --max-model-len 14
```

输入 `The first eight prime numbers are` 编码为 [760,1118,7810,9944,4947,513]。模型文本窗口为 262144，本例取 C=14。手写端和库端在同一模型上关闭缓存，用单束贪心、EOS 集合 {248044,248046} 和 pad 248044 生成。1 步均得到 [220]；8 步均得到 [220,17,11,220,18,11,220,20]，均因 length 停止。每一步前缀和有效位逐项精确相等，8 次输入长度为 6 至 13；最后一次输出将总长度补到 14。

练习：在 `test_over_budget` 的 P=4 用例中把 M 从 1 改为 0，先预测 forward 次数，再把异常断言换成空串断言。两个请求都执行零次 forward，却分别代表被拒绝的请求和正常完成的请求。

---

[上一课：01 单请求贪心生成](../v0.1.0/01-single-request.md) · [教程目录](../README.md) · [下一课：03 检查模型输出](../v0.3.0/01-model-execution.md)
