# v0.2.0 · 在第一次 forward 前检查请求预算

上一课里，`engine.generate("山水", 8)` 已经能完成一次续写。tokenizer 把“山水”编码为 `[1,2]`，引擎做两次完整前缀 forward，依次选出“清”和 EOS，最后只解码新增 IDs，返回“清”。参数 8 给出了循环最多可以走多少步。现在给同一个服务加上**总共四个 token** 的窗口，它还能接下这个请求吗？[上一课的架构与调用链](../v0.1.0/05-generation-engine.md) · [“山水”的六词词表](../v0.1.0/01-single-request.md)

## 同一个请求，两版分别怎样执行

把编码后的输入长度记为 P，请求的新增上限记为 M，服务窗口记为 C。继续用上一课的脚本 `[3,4]`，让模型先选“清”，再选 EOS。下面两行只改一个参数。

| 调用 | v0.1.0 的执行路径 | v0.2.0 设置 C=4 后的执行路径 |
|---|---|---|
| `generate("山水", 8)` | 从两个输入 ID 开始生成，第二步遇 EOS，返回“清” | 预算为 2+8=10，超过 4，抛出 ValueError，forward 零次 |
| `generate("山水", 2)` | 第二步追加 EOS，返回“清” | 预算为 2+2=4，进入原循环。两次 forward，新增 IDs 为 [3,4]，原因为 eos |

旧循环在每步生成后才知道是否遇到 EOS。上例恰好提前结束；换一个持续输出普通 token 的后端，生成第三个 token 时，总长度就会从 4 变成 5。上一版只检查本次生成的步数，无法兑现四个位置的服务约定。v0.2.0 把判断放到编码之后、第一次 forward 之前：此时已知实际 P 和请求的 M，足以判定整份预算能否容纳。被接纳的请求即使走满 M 步也能留在窗口内，超额请求则在消耗模型计算前得到明确错误。

**代价有两部分。** Engine 在加载时保存一个窗口整数 C。每个请求新增的类型判断、取列表长度、加法和比较都是常数级操作；tokenizer 编码、列表复制与 mask 检查在上一版就已执行，超额请求仍要承担这些前置成本。策略上，引擎按调用方申请的最大额度准入，因此第一行即使实际两步就能结束，仍会被拒绝。调用方可以显式把 M 调整为剩余额度 C−P，正如第二行所示。这里的预算只是长度检查，不会据此分配 M 个位置的显存。

## 新检查插在原调用链的哪一处

```mermaid
flowchart TD
    U["v0.1.0 · Engine.generate(prompt, M)"] --> T["backend.encode：得到 IDs 和 mask"]
    T --> G{"v0.2.0 · Engine 校验 M 和 P+M ≤ C"}
    B["v0.2.0 · 加载时从文本配置和服务上限确定 C"] --> G
    G -->|超额或参数非法| E["ValueError，零次 forward"]
    G -->|合法| L{"v0.1.0 · 还有生成额度？"}
    L -->|有| F["backend.forward：完整前缀 → logits"]
    F --> A["Engine：末位置 argmax，追加 ID 和有效位"]
    A --> H{"命中 EOS？"}
    H -->|否| L
    H -->|是| R["trace：停止原因为 eos"]
    L -->|无| Z["trace：停止原因为 length"]
    R --> D["backend.decode：仅解码新增 IDs"]
    Z --> D
    classDef added fill:#fff1c2,stroke:#8a6100,color:#292000
    class B,G,E added
```

`TransformersBackend` 从实际模型的 `config.get_text_config().max_position_embeddings` 读取文本上限。默认取该上限作为 C；调用 `load_model(..., max_model_len=4)` 可以缩小服务窗口。超过模型上限的服务配置会抛出 ValueError。自定义后端可以提供正整数属性 `max_model_len`，也可以在构造引擎时显式传入服务窗口。[加载入口](../../../mini_vllm/__init__.py) · [模型后端](../../../mini_vllm/transformers_backend.py)

P 取编码后的 `len(input_ids)`，自动加入的特殊 token 也占一个位置。单请求的 mask 应与 IDs 等长且全为 1。M 必须是非负整数，布尔值、浮点数和字符串会被拒绝。引擎要求 P 至少为 1，且 P + M ≤ C。由于 M ≥ 0，这也保证 P ≤ C。这个设计在执行前为整个请求预留额度；即使模型可能首步就遇到 EOS，超额请求也会直接报错，输入和生成上限都按调用方给定的值处理。

## 手算边界与停止原因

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

从仓库根目录运行。CPU 假后端只需要 NumPy；单卡虚拟环境的直接依赖由 requirements.txt 固定，安装命令为 `python -m pip install -r requirements.txt`。[环境准备](../v0.1.0/04-test-environment.md) · [新增 UT](../../../tests/unit/test_request_budget.py)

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
