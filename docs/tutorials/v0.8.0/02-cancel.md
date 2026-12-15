# 读到 B 的首个 token 后取消，C 何时能运行？

[教程目录](../README.md) · v0.8.0 · 第 16 课　|　[源码：Scheduler.cancel](../../../mini_vllm/scheduler.py#L87) · [对应测试](../../../tests/unit/test_cancel.py#L28)

[登记与释放](#为什么先登记再由调度器收尾) · [运行测试](#复现)

[上一课](01-token-stream.md)让 B、C 都生成到自然终点。本课加入等待中的 A，使用一个运行槽、两个 KV 块、块长 2。依次提交 B（“水水”，额度 3）、A（“山”，额度 2）、C（“清”，额度 3）。首步只有 B 获准执行。CPU 用微型 GPT-2 验证真实分页写入，表中的 b₁、c₁ 等代表相同输入独立运行时选中的 ID。

| 边界 | 可见事件 | A／B／C 状态 | 运行槽、预留额度、已占块、空闲块数 |
|---|---|---|---|
| 步 1 提交 | B(1)=b₁ | 等待／运行／等待 | B，预留 2，B [0]，空闲 1 |
| 两次 cancel 返回 | 已有事件仍可读 | 等待／运行／等待 | B 仍持有上一步资源 |
| 步 2 提交 | A 结束 cancelled，B 结束 cancelled | 完成／完成／等待 | 空槽，预留 0，无块，空闲 2 |
| 步 3 提交 | C(1)=c₁ | 完成／完成／运行 | C，预留 2，C [0]，空闲 1 |
| 步 5 提交 | C(3)=c₃，C 结束 length | 三者完成 | 空槽，预留 0，无块，空闲 2 |

## 为什么先登记，再由调度器收尾

`Scheduler.cancel(request_id)` 首次接受意图返回 True，未知 ID、重复意图或已结束请求返回 False。提交前选成员时跳过已登记的请求。等待中的 A 从 FIFO 退出，模型调用数为 0。已经取得槽位的 B 在本步提交时释放，因此 C 从下一步开始可以占用该槽。下面是选择与终结的伪代码，省略预算检查与后端调用。[调度器](../../../mini_vllm/scheduler.py)

```python
arrivals = (r for r in waiting if r.request_id not in cancelling)
# 逐个槽位选成员，跳过已取消的运行请求
if rid in cancelled:
    finish(request, "cancelled")   # 保留 request.new_ids
    # 运行请求再由同一提交清理运行槽与页表
```

这张时序图从上往下读，步 2 无 forward。事件里的请求 ID 可与槽位归还记录交叉检查：A 只有终止事件，只有 B 对应一次槽位归还。

```mermaid
sequenceDiagram
    participant U as 消费者
    participant S as 调度器
    participant P as 块池
    S-->>U: B 的首个 token
    U->>S: cancel(A)、cancel(B)
    S->>P: 步 2 提交，归还 B 的块
    S-->>U: A、B 的终止事件
    S->>P: 步 3 为 C 分配块 0
    S-->>U: C 的首个 token
```

**设计收益与代价。** 取消端只提交请求 ID，生成端统一决定哪一个候选能写入输出。已读的 b₁ 始终保留，B 的 KV 有效长度、请求级状态和入场额度随终结一起撤销。实现沿用上一版“先选成员，再执行，最后提交”的顺序，刚释放的运行槽会等一个步边界再分配。上游 vLLM 的 `Scheduler.finish_requests` 同样按请求状态把成员从 waiting/running 移除，再释放请求资源，对读提交为 `13148496`。

## 复现

起点 `a8c2a81`。在[项目虚拟环境](../v0.1.0/02-test-environment.md)运行下列 CPU 必验命令。Windows / Python 3.12.10 在本课提交完整回归 50 项通过，其中新增 2 项。[取消 UT](../../../tests/unit/test_cancel.py)

```bash
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -p test_cancel.py -v
```

`test_cancel_waiting_and_running_then_reuse` 在实际后端计数，步骤 1、2 之后累计 forward 都为 1。测试检查 B.cache 已清空、页表和有效长度记录为空、C 重新取得物理块 0，并将 C 的全部 ID 与单跑比较。试着在第一次 step 之前就取消 A：只要有空槽，后面的可运行请求能在同一次选择中越过它。这由 `test_waiting_cancel_skips_fifo_head` 覆盖。

---

[上一课：15 流式事件](01-token-stream.md) · [教程目录](../README.md) · [下一课：17 取消与提交竞争](03-commit-order.md)
