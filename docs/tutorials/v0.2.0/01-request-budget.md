# v0.2.0 · 在第一次 forward 前检查请求预算

假设服务窗口只有四个 token。输入“山水山”编码为三个 ID，还能请求一个新增 token。若它恰好是 EOS，最终的停止原因是什么？要回答这个问题，需要区分请求的准入时刻和生成后的停止时刻。

## 基线复核

开发前 `refs/heads/v0.1.0` 和 `refs/heads/main` 均指向 `626fc673cb1f5e75fc180d8c11088e089f3efa15`。两者的 `mini_vllm/` 和 `tests/` 无差异，祖先检查通过。项目从本地 main 的这个提交建立 `V0.2.0`，本课实现与 UT 为 `c3911cf`。

上一版 `Engine.generate` 编码一次，调用 `_generate_ids`，最后只解码新增 IDs。基线实跑中，合法输入配零上限得到空串、空轨迹、`length` 和零次 forward。原有三个 UT 分别覆盖末位置选词和新增文本、首步 EOS、连续八次完整前缀及 mask。循环已在追加 token 后检查 EOS，因此我们沿用这个顺序，为窗口恰满和 EOS 与长度同时到达增加断言。[生成循环](../../../mini_vllm/engine.py) · [历史 UT](../../../tests/unit/test_generate.py)

## 请求与模型在哪里相遇

```mermaid
flowchart TD
    A["文本模型配置 max_position_embeddings"] --> B["Engine 确定服务窗口 C"]
    S["可选的服务上限 max_model_len"] --> B
    T["tokenizer 编码 prompt"] --> P["实际 IDs 和 mask"]
    P --> G{"输入与预算是否合法？"}
    B --> G
    M["请求上限 M"] --> G
    G -->|否| E["ValueError，零次 forward"]
    G -->|是| L["执行至多 M 次完整前缀 forward"]
    L --> R["trace 保存新增 IDs 与停止原因"]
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
