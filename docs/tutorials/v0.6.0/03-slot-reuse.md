# B 提前完成后，C 怎样复用同一个槽？

[教程目录](../README.md) · v0.6.0 · 第 11 课　|　[源码：Scheduler._commit](../../../mini_vllm/scheduler.py#L183) · [对应测试](../../../tests/unit/test_scheduler.py#L94)

[释放与复用](#槽位可以复用历史随请求结束) · [隔离断言](#三个能区分串用缓存与正确复用的断言) · [单卡复现](#复现单卡对照)

[上一课](02-shared-decode.md)中，A、B 在第 3 步共享 decode。此时 CPU 脚本让 B 得到 EOS 5，C 已在队首，A 还差三步。本课把槽的归还时机从“所有活跃请求都结束”提前到“本请求输出提交完毕”，让 C 在第 4 步取得槽 1。[完整时间线](01-request-state.md#三课共用的预期事件表)

## 槽位可以复用，历史随请求结束

下面的时序图聚焦第 3 到第 5 步。每步只在开始时接纳一次，因此同一步刚腾出的容量会在下个边界交给等待者。

```mermaid
sequenceDiagram
    participant W as 等待队列
    participant S as Scheduler
    participant M as 模型
    W->>S: 步 3 开始，C 等待，容量已满
    S->>M: decode A、B
    M-->>S: A=2，B=5
    S->>S: 提交 B 的 EOS 并清空槽 1
    W->>S: 步 4 开始，C 进入槽 1
    S->>M: C 独立 prefill，cache=None
    S->>M: A 从自己的缓存继续 decode
    S->>M: 步 5，共同 decode A、C
```

在 `Scheduler.step` 的提交阶段，EOS 和长度上限先决定本请求的停止原因，随后同一次提交清除缓存引用、空出槽位并登记释放事件。以下为 `mini_vllm/scheduler.py` 的终结分支。[实现](../../../mini_vllm/scheduler.py)

```python
if request.stop_reason is not None:
    request.status = "finished"
    request.cache = None
    slots[index] = None
    released[rid] = index
```

结束的请求已经离开运行槽，下一步从槽位表枚举成员时就不会再执行 B 或再次归还槽 1。C 是独立的 `Request`，它的缓存初值为 None，因此 prefill 只收到 C 自己的 prompt。上游 `vllm/v1/core/sched/scheduler.py::_free_request` 在终结后归还请求资源，`vllm/v1/worker/gpu/states.py::remove_request` 删除请求 ID 与索引的双向映射并返还空闲索引。本课把运行槽和缓存引用放在同一个同步提交阶段。对读提交为 `13148496`。

**设计收益与代价。** 固定容量 2 时，C 在第 4 步就能开始，A 直到第 6 步才结束。这个保证依赖两个条件：活跃槽只引用当前请求，未提交的模型状态不能覆盖已提交状态。执行阶段先在临时缓存上 forward，所有结果就绪后统一写回。如果 A 的 decode 抛错，同一步已经做过的 C 的 prefill 需要重跑，换来的是重试后不会重复交付 token。常驻模型、临时张量和 PyTorch 分配器各有自己的生命周期，测试中的“释放”指运行槽与请求缓存的归属变化。

## 三个能区分串用缓存与正确复用的断言

从 `256c695` 接续。在 CPU 脚本的第 4 步，模型收到 C 的首次输入 `[3]` 和空缓存。A 的六个 token 跨过两次槽位变化。下面节选自 `test_release_once_and_reuse_without_old_history`。[配套 UT](../../../tests/unit/test_scheduler.py)

```python
self.assertEqual((events[-1].admitted, self.backend.calls[-2]), ({"C": 1}, (True, [[3]])))
# 收集剩余步骤和一个空闲步后
self.assertEqual([e.released for e in events], [{}, {}, {"B": 1}, {}, {"C": 1}, {"A": 0}, {}])
self.assertEqual([e.tokens["A"] for e in events[:6]], [2, 1, 2, 1, 2, 1])
```

把 C 改成和 B 相同的 prompt，再看 C 首次 forward 的缓存参数。即使两行 prompt 内容碰巧相同，C 仍应从 None 开始。`test_failed_step_is_retryable` 注入一次拆缓存失败后重试同一步。`test_tiny_transformer_dynamic_rows` 还在同一微型 GPT-2 上验证三条请求和单跑逐 ID 相同。

## 复现单卡对照

沿用[环境准备](../v0.1.0/02-test-environment.md)和[依赖锁](../../../requirements.txt)。从仓库根目录安装 `python -m pip install -r requirements.txt`。CPU 必验在 Windows / Python 3.12.10 和 Linux / Python 3.10.12 实测各 37 项全过。单卡必验在 Linux 的项目虚拟环境中执行以下命令，由同一实例依次运行单请求和调度路径。

```bash
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -v
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="$ALLOCATED_GPU_UUID" \
  python -B -m experiments.compare_single --model-dir "$MODEL_DIR" --max-model-len 14 --compare-schedule
```

固定快照为 Qwen3.6-35B-A3B，权重索引与 tokenizer.json 的 SHA-256 前缀为 `41b9356101eb`、`5f9e4d4901a9`。26 个分片共 71,903,776,776 字节。单张 H20 启动前可用显存为 102,023,102,464 字节。两端使用相同 eval 模型、贪心选词和原生 BF16 权重，开启缓存，逐请求严格比较原始 ID 和停止原因。GPU 输入沿用同一接纳时间线，给 B 两步额度以固定释放时刻。

| 请求 | 固定输入 ID | 单跑与动态调度实际新增 ID | 停止 |
|---|---|---|---|
| A | 760,1118,7810,9944,4947,513 | 220,17,11,220,18,11 | length |
| B | 760,1118,7810 | 3665,314 | length |
| C | 760,1118 | 3065,567 | length |

模型调用钩子在第 3 步记录到 `[[17],[3665]]` 和位置 `[[7],[3]]`。第 4 步先收到 C 的 `[[760,1118]]`、空缓存、位置 `[[0,1]]`，随后 A 继续输入 `[[11]]`、位置 `[[8]]`。第 5 步的共同输入变为 `[[220],[3065]]`、位置 `[[9],[2]]`。六个逻辑步共执行八次 forward。对照阶段包含三次独立请求的基准运行，实测 allocated/reserved 峰值为 70,639,184,896 / 72,756,494,336 字节。[真机脚本](../../../experiments/compare_schedule.py) · [验收记录](../../../CHANGELOG.md)

---

[上一课：10 共享 decode](02-shared-decode.md) · [教程目录](../README.md) · [下一课：12 块池与所有权](../v0.7.0/01-block-pool.md)
