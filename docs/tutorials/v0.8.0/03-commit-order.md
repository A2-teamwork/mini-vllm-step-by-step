# 最后一个 token 已经算出时，B 还能取消吗？

[教程目录](../README.md) · v0.8.0 · 第 17 课　|　[源码：Scheduler._commit](../../../mini_vllm/scheduler.py#L183) · [对应测试](../../../tests/unit/test_cancel.py#L65)

[时序对照](#两种时序的可见结果) · [重现竞争](#在-cpu-上固定谁先到) · [单卡回放](#用单卡重放流式交付和容量复用)

[上一课](02-cancel.md)让 A 在等待时取消，B 在两个调度步之间取消，C 复用释放的槽。只改变 B 的取消时刻：如果模型已选出 EOS，消费者仍未读到它，必须区分“模型算完”“调度器已提交”和“消费者已读取”。本课以调度器提交为分界。C 继续按自己的额度生成。

## 两种时序的可见结果

| 先发生的操作 | B 可见的新事件 | 状态与资源 |
|---|---|---|
| B 的候选已算出，提交前 cancel 首次返回 True | 一个 cancelled，保留此前全部已提交 ID | B 完成，本步清除请求缓存，归还其槽和块各一次 |
| 提交先于 cancel，最后一个候选为 EOS | 最后的 token，随后一个 eos | 即使消费者只取走了 token，B 也已完成，cancel 返回 False |
| 提交先于 cancel，最后一个普通 token 刚好用尽额度 | 最后的 token，随后一个 length | 终止原因稳定，再调用 step 或 cancel 都不会再次释放 |

时序图突出候选生成和对外可见之间的间隔。提交前登记取消能抑制这个候选；已经执行的 forward 仍计入实际调用次数。

```mermaid
sequenceDiagram
    participant M as 模型线程
    participant S as 调度器
    participant U as 消费者
    M-->>S: B 的最后一个候选就绪
    alt cancel 先登记
        U->>S: cancel(B) 返回 True
        S-->>U: 提交 FinishedEvent(cancelled)
    else 结果先提交
        S-->>U: 提交 TokenEvent 与 FinishedEvent
        U->>S: cancel(B) 返回 False
    end
```

`Scheduler.cancel` 在提交锁内检查 `_live` 和 `_cancelled`。`step` 单步串行执行，模型 forward 期间释放提交锁，使另一个线程可以登记取消。forward 返回后，调度器持同一把提交锁重新检查取消集合，结束时将 ID 从活跃集合移除。这个顺序给两个操作定义了唯一的先后关系。以下是提交段的源码节选。[调度器](../../../mini_vllm/scheduler.py)

```python
if rid in self._cancelled:
    request.stop_reason = "cancelled"
elif rid in pending:
    token, request.cache = pending[rid]
    tokens[rid] = token
    request.new_ids.append(token)
    events.append(TokenEvent(rid, len(request.new_ids), token))
```

**收益与代价。** 调用者可由 cancel 的返回值判断自己是否首次登记成功，最终以 FinishedEvent 为准。模型计算不用持有提交锁；若取消到达时 forward 已经开始，本步的计算成本仍然发生。页表在提交时释放，槽位从下一步重新接纳。上游 `vllm/v1/core/sched/scheduler.py::finish_requests` 跳过缺失或已终结请求，先移出相应队列再设置状态并调用 `_free_request`。本课用单步执行锁和提交锁落实本地同步 API 的顺序。

## 在 CPU 上固定谁先到

本课从 `16aa977` 接续。`test_cancel_during_last_forward_wins_before_commit` 用两个线程和同步事件把模型暂停在候选就绪的位置，主线程连续取消 B 两次，再放行提交。它分别构造原本应以 EOS 和额度结束的候选，断言 B 零新增、只收到 cancelled，`PagedKV.release("B")` 恰被调用一次，另一活跃请求 C 的 IDs 和自然停止原因与单跑一致。测试通过同步事件控制顺序，无需估算 forward 时长。[竞争与资源断言](../../../tests/unit/test_cancel.py)

`test_committed_eos_or_length_survives_late_cancel` 反过来先让消费者取出 B 的最后一个 token，再调用两次 cancel。两次均返回 False，迭代器剩下的只有原终止事件。把第一次取消移到模型暂停点，就能复现表中第一行。在 Windows / Python 3.12.10 和 Linux / Python 3.10.12 的项目虚拟环境中，完整 52 项 CPU UT 各通过 52 项、失败 0、跳过 0。

## 用单卡重放流式交付和容量复用

按[运行附录](../v0.1.0/02-test-environment.md)建立虚拟环境，执行 `python -m pip install -r requirements.txt`。从仓库根目录运行以下两条必验命令。GPU 使用单张 H20，启动前空闲 102,023,102,464 字节。Qwen3.6-35B-A3B 的 26 个分片共 71,903,776,776 字节；权重索引和 tokenizer.json 的 SHA-256 前缀为 `41b9356101eb` 和 `5f9e4d4901a9`。

```bash
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -v
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="$ALLOCATED_GPU_UUID" \
  python -B -m experiments.compare_single --model-dir "$MODEL_DIR" --max-model-len 14 --compare-stream
```

对照脚本在同一 eval 模型上先独立贪心生成，再将 B、C 交错运行并读取流。B 输入 `[760,1118,7810]`，新增 `[3665,314,264]`；C 输入 `[760,1118]`，新增 `[3065,567,1144]`。六个 ID、每个序号及两条 length 终止事件全部与预期一致，首次 next 返回时 B 仍在运行。[真机验收脚本](../../../experiments/compare_stream.py)

再用相同 B、C 加入等待请求 A（文本 The）。取消回放使用一个槽、三个物理块、块长 2。下表为模型实际输入钩子、调度事件和页表联合观测。

| 调度步 | 实际 forward | 可见事件 | 提交后块表，空闲／预留块数 |
|---|---|---|---|
| 1 | B prefill | B(1)=3665 | B [0,1]，1／3 |
| 2 | 零次 | A cancelled，B cancelled | 空，3／0 |
| 3 | C prefill，缓存长 0 | C(1)=3065 | C [0]，2／2 |
| 4 | C decode | C(2)=567 | C [0,1]，1／2 |
| 5 | C decode | C(3)=1144，C length | 空，3／0 |
| 6 | 零次 | 空 | 空，3／0 |

取消回放实际调用模型四次。A 全程等待到取消，B 的交付前缀只有 3665。C 复用块 0、1，输出与独立运行完全相同。真机验证发生在步间取消；候选就绪时的竞争由上述 CPU 测试固定重放。完整流式验收阶段的显存峰值 allocated/reserved 为 70,638,488,576 / 72,754,397,184 字节。[验收记录](../../../CHANGELOG.md)

---

[上一课：16 取消与资源归还](02-cancel.md) · [教程目录](../README.md) · [下一课：18 HTTP 协议与回放](../v0.9.0/01-service.md)
