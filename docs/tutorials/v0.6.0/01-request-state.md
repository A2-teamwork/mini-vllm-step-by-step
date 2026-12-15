# 请求 A 已经开始生成，调用方怎样提交 B？

[教程目录](../README.md) · v0.6.0 · 第 09 课　|　[源码：Scheduler.step](../../../mini_vllm/scheduler.py#L125) · [对应测试](../../../tests/unit/test_scheduler.py#L51)

[入队与执行](#一次调用只推进一个逻辑步) · [六步事件表](#三课共用的预期事件表) · [运行测试](#基线与复现)

[v0.5.0 的固定批次](../v0.5.0/02-row-stop.md)在一次 `generate_batch` 调用里跑完整个循环。请求列表第 i 项、模型缓存第 i 行、输出第 i 项在整批内始终对应。即使短请求结束，长请求仍持有这个批次。要在两次 forward 之间接收新请求，第一步是把循环的控制权交给调用方。

## 一次调用只推进一个逻辑步

以下用法从同一条 A/B/C 时间线截取第一步。容量为 2，三个请求的额度分别为 6、4、2。脚本词表中“山”为 1，“水”为 2，“清”为 3。A 提交后是 waiting，第一个 `step()` 让它从 prompt 生成一个 token，然后调用方就能提交 B。

```python
s = engine.scheduler(capacity=2)
a = s.submit("A", "山", 6)
first = s.step()
assert (first.admitted, first.forwards, first.tokens) == ({"A": 0}, [["A"]], {"A": 2})
assert (a.status, a.new_ids) == ("running", [2])
b = s.submit("B", "水水", 4)
```

下面的流程图从左往右读。原生成循环的 forward、选词与 EOS 判断仍在中间。新增的等待队列决定本步谁能进入，提交阶段把输出写回相应的请求。

```mermaid
flowchart LR
    U["submit：编码、校验窗口和请求 ID"] --> W["FIFO 等待队列"]
    W --> S["step 开始：按空闲槽位选择成员"]
    S --> M["模型 forward，逐行选 token"]
    M --> R["按请求 ID 提交输出和停止原因"]
    R --> D{"达到额度或 EOS？"}
    D -->|是| F["finished"]
    D -->|否| A["running，供下一步选择"]
```

`Engine.scheduler` 创建独立的调度器。`Scheduler.submit` 复用上一版的预算检查，然后增加以下状态。request_id 在这个调度器的生命周期内唯一。调用者拿到的 `Request` 可以在各步之间读取输出和状态。[入口](../../../mini_vllm/engine.py) · [请求与步事件](../../../mini_vllm/scheduler.py)

```python
request = Request(request_id, list(ids), int(max_new_tokens))
self.waiting.append(request)
self._ids.add(request_id)
return request
```

**为什么把接纳和提交放在步边界？** 一次 forward 的行数在模型执行前已经确定。先选成员、再执行、最后提交，可以让同一步中每个运行请求恰好接收一个 token。一个逻辑步可以包含多个物理 forward。事件的 `forwards` 为每次物理调用保留单独的一组 ID，`waiting` 为本步接纳后仍在排队的 ID，`released` 记录提交后释放的槽位。代价是新到达的请求要等到下一次选成员，且调用者需要显式驱动同步的 `step()`。

## 三课共用的预期事件表

下表是本版终点的 CPU 脚本预期。括号内是同一次 forward 的请求，两个括号表示两次调用。槽 0 归 A；第 2 步 B 进入槽 1。第 3 步调用前提交 C，当步两个槽仍满。第二课解释第 3 步，第三课解释第 4 步。

| 步 | 新提交 | 仍等待 | 实际 forward | 本步新增 ID | 释放 |
|---|---|---|---|---|---|
| 1 | A | 空 | (A) | A=2 | 无 |
| 2 | B | 空 | (B)、(A) | A=1，B=2 | 无 |
| 3 | C | C | (A,B) | A=2，B=5 | B，槽 1 |
| 4 | 无 | 空 | (C)、(A) | A=1，C=1 | 无 |
| 5 | 无 | 空 | (A,C) | A=2，C=2 | C，槽 1 |
| 6 | 无 | 空 | (A) | A=1 | A，槽 0 |

上游 vLLM 提交 `13148496` 的 `vllm/v1/core/sched/scheduler.py::schedule` 从等待队列取出可运行请求，加入 running 集合。随后 `_update_request_with_output` 针对具体 request 追加 token 并判断停止。本课按这两个时点划分一次 step，固定容量和 FIFO 使接纳顺序可以手算。

## 基线与复现

起点 `refs/heads/v0.5.0` 与开工时 `refs/heads/main` 均为 `624dfde2c97b85751d4f4898d7f80804c3500139`，生产代码和 UT 无差异。复核了 `Engine.generate_batch`、`_generate_batch_ids`、`forward_cached`、`last_positions` 及 `test_batch.py` 的固定行、早停和逐行单跑断言。Windows / Python 3.12.10 项目虚拟环境先实测历史 30 项通过。每课的终点提交见[变更记录](../../../CHANGELOG.md)。

从仓库根目录在虚拟环境运行 CPU 必验。安装使用 `python -m pip install -r requirements.txt`。[依赖锁](../../../requirements.txt) · [环境准备](../v0.1.0/02-test-environment.md)

```bash
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -v
```

本课提交实测 32 项通过。`test_single_request_boundaries` 将 A 的额度缩为 2，断言 waiting → running → finished、实际执行成员、最终 IDs 和停止原因均符合预期。`test_validation_and_zero_budget` 覆盖重复 ID、无效容量和非法预算。把额度改成 0，预测步事件：请求以 length 完成，`forwards` 为空。[调度 UT](../../../tests/unit/test_scheduler.py)

---

[上一课：08 批内独立停止](../v0.5.0/02-row-stop.md) · [教程目录](../README.md) · [下一课：10 共享 decode](02-shared-decode.md)
