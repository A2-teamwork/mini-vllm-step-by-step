# 从引擎内的一步到客户端读到的一个 token

[教程目录](../README.md) · v0.9.0 · 第 18 课　|　[源码：Handler.do_POST](../../../mini_vllm/service.py#L26) · [对应测试](../../../tests/unit/test_service.py#L35)

[调用链](#基线复核) · [接口字段](#http-契约与新增代码) · [七个事件](#逐步回放)

v0.8.0 允许 Python 调用者在 B 仍运行时取得首个 token。本课把同一次交付放到本机 HTTP 接口上。B、C 先占两个槽，A 在 FIFO 排队。客户端读到 B 的首个 ID 后取消 A、B，继续读取 C 到长度终点。

## 基线复核

开工时 `refs/heads/v0.8.0` 和 `refs/heads/main` 均为 `7ed7f4947807c6625a197113af6f843f2b0b5ed0`。两者的引擎和 UT 相同，祖先检查通过。项目环境 Windows / Python 3.12.10 复跑历史 52 项全过。沿 B 追踪，`submit` 编码并入队，`step` 分配槽与 KV 块，`_commit` 追加 ID 并产生 TokenEvent。取消先登记，提交时清除请求缓存、归还块与槽、产生 FinishedEvent。原有流式与竞争 UT 已锁定这个次序。服务只需持有尚待交付的事件。[基线流式 UT](../../../tests/unit/test_stream.py) · [提交竞争 UT](../../../tests/unit/test_cancel.py)

```mermaid
flowchart LR
  U[单个事件消费者] -->|POST /requests 或 /cancel| H[HTTP 处理器]
  H -->|submit 或 cancel| S[v0.8 调度器]
  U -->|POST /events/next| Q[服务的待交付队列]
  Q -->|队列空才调用 step| S
  S -->|同一步已提交的事件| Q
  S -->|分配和归还| K[v0.7 分块 KV]
  Q -->|每次响应一个事件| U
```

## HTTP 契约与新增代码

在同一服务进程内，每个请求使用唯一的字符串 ID。以下各端点都接收 JSON 对象。响应码 200 表示操作已处理，非法 ID、预算或输入返回 400。服务绑定回环地址，面向一个消费整条事件流的客户端。

| POST 路径 | 请求示例 | 响应字段 |
|---|---|---|
| `/requests` | `{"request_id":"B","prompt":"The first eight","max_new_tokens":3}` | 成功入队的 `request_id` 和接收时间 `received_ns`（单调时钟，纳秒） |
| `/cancel` | `{"request_id":"B"}` | accepted 首次登记为 true，重复或已结束为 false |
| `/events/next` | `{}` | `event` 为一个原始 token（request_id、index、token_id）或终态（request_id、reason）。空闲时返回 `{"event": null}` |

收到 400 时先检查请求 ID 和[窗口预算](../v0.2.0/01-request-budget.md#手算边界与停止原因)，再检查[分页容量](../v0.7.0/03-paged-execution.md#缺块时分清这一轮装不下和整个池装不下)。例如，输入 6 个 token、申请再生成 8 个，刚好能放进默认窗口 14；但按块长 2 计算需要 `ceil((6 + 8 - 1) / 2) = 7` 个块，超过默认的 5 个块。此时即使没有其他请求，也不能入队。

`Service.next_event` 持有一个双端队列，先交付上一步剩余事件，再允许下一步执行。一次 forward 选出两个请求的 ID 时，消费者仍可在 B 与 C 的响应之间操作。HTTP 请求按顺序处理，取消可在两次拉取之间登记。单个慢消费者会推迟后续调度和所有请求的交付。上游 `13148496` 的 `vllm/v1/engine/async_llm.py::generate` 通过 `add_request` 建立队列，输出任务写入，异步生成器取走，退出时可调用 `abort`。这里让一次拉取驱动调度，两个取消时刻都可以原样重放。[服务实现](../../../mini_vllm/service.py)

```python
if not self.pending:
    self.pending.extend(self.scheduler.step().events)
return asdict(self.pending.popleft()) if self.pending else None
```

## 逐步回放

固定到达顺序 B（The first eight）、C（The first）、A（The），额度均为 3，两个槽、五个块、块长 2。种子 19 的微型 GPT-2 使用词表 `?、The、first、eight`，从磁盘加载。下表为 Windows CPU 实测，序号从 1 开始。

| 提交步 | 调用方按顺序读到 | 提交后状态 |
|---|---|---|
| 1 | B(1)=3；客户端取消 A、B 后，仍读到 C(1)=2 | B、C 占槽，A 等待；C(1) 已在缓冲区 |
| 2 | A cancelled，B cancelled，C(2)=3 | A 从未执行；B 归还容量；C 继续 |
| 3 | C(3)=3，C length | 两个槽和五个块全部空闲 |
| 空闲拉取 | null | 每个请求只有一个终止事件 |

测试先让直接调度器提交同一组输入，再从真实 CLI 启动独立服务进程和 HTTP 客户端。整条 JSON 事件数组须逐项等于直接调度器的事件，包含原始 ID、序号、终态及跨请求顺序。客户端实测退出码 0。第二个 UT 用无效预算提交，再用相同 ID 成功提交零预算，验证拒绝请求后的服务状态。[固定回放](../../../experiments/replay_service.py) · [进程级 UT](../../../tests/unit/test_service.py)

从仓库根目录按[环境附录](../v0.1.0/02-test-environment.md)创建虚拟环境，安装 `python -m pip install -r requirements.txt`。CPU 必验命令会自动创建临时快照、启动和关闭服务。本课新增 2 项，完整回归实测 54 项全过。实现提交见[变更记录](../../../CHANGELOG.md)。

```bash
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -p test_service.py -v
```

手工回放时在两个终端分别执行下面的命令。GPU 示例使用已绑定的单卡和本地 Qwen 快照。回放进程在读到空闲事件后退出，服务继续接受新 ID，Ctrl+C 结束服务。在交互调用中，可以把取消 B 移到读完 B 的终态之后，检查 accepted 和已经交付的事件。

```bash
python -B -m mini_vllm.service --model-dir "$MODEL_DIR" --device cuda:0 --port 8000
python -B -m experiments.replay_service --port 8000
```

---

[上一课：17 取消与提交竞争](../v0.8.0/03-commit-order.md) · [教程目录](../README.md) · [下一课：19 首 token 延迟与吞吐](02-metrics.md)
