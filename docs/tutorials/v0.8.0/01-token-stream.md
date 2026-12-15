# B 的第一个 token 何时可以读？

[教程目录](../README.md) · v0.8.0 · 第 15 课　|　[源码：Scheduler.stream](../../../mini_vllm/scheduler.py#L66) · [对应测试](../../../tests/unit/test_stream.py#L13)

[事件契约](#事件契约与调用处) · [运行测试](#基线与复现)

[v0.7.0](../v0.7.0/03-paged-execution.md) 已能把每个调度步选中的 ID 追加到对应请求，并在完成时归还运行槽和 KV 块。现在把这一处提交公开给消费者：调用者可以先读一个 ID，再决定是否让同一请求继续执行。

三课使用 A（“山”）、B（“水水”）、C（“清”）。本课先让 B、C 自然完成，记录可供后两课对照的输出。脚本后端根据完整历史选词，B 的第二个 ID 为 EOS 5。下表的 B、C 共用两个运行槽，资源列记录每步提交后的槽主。

| 步 | 调用者依次看到的事件（括号内为请求内序号） | B／C 状态 | 槽主 |
|---|---|---|---|
| 1 | B(1)=2，C(1)=1 | running／running | B、C |
| 2 | B(2)=5，B 结束 eos，C(2)=2 | finished／running | 空、C |
| 3 | C(3)=1，C 结束 length | finished／finished | 空、空 |

## 事件契约与调用处

`TokenEvent(request_id, index, token_id)` 携带原始 ID，index 从 1 开始，仅在该请求提交一个 token 时递增。EOS 也占一个序号。`FinishedEvent(request_id, reason)` 是该请求的最后一个事件。达到额度为 length，选中 EOS 为 eos；两者在最后一步同时满足时 EOS 优先。合法零额度只产生一个 length 事件。按请求收集 token_id 后，可以用同一 tokenizer 解码全部新增 IDs。

从左往右读这张数据流图。消费者第一次调用 `next` 驱动一个完整调度步，之后逐个取出该步已提交的事件。

```mermaid
flowchart LR
    F["上一版模型 forward"] --> P["候选写入 pending"]
    P --> W["step 提交到 Request.new_ids"]
    W --> E["TokenEvent，若结束再发 FinishedEvent"]
    E --> R["消费者 next()"]
```

在 v1.0.0 分支中，`Scheduler.step` 最终进入 [`_commit`](../../../mini_vllm/scheduler.py#L183)，调用 `request.new_ids.append(token)` 之后构造 `TokenEvent(rid, len(request.new_ids), token)`。结束时清除 request.cache、归还槽位，再构造终止事件。`Step.events` 是整步交付接口；`Scheduler.stream()` 按顺序展开各步。下面只展示对外路径。[调度器](../../../mini_vllm/scheduler.py)

```python
s = engine.scheduler(2)
b = s.submit("B", "水水", 4)
s.submit("C", "清", 3)
events = s.stream()
first = next(events)
assert first.token_id == 2 and b.status == "running"
```

**收益与代价。** B 的用户在第 1 步结束后已能显示进度，等到 EOS 才读会多等一次 forward。延迟粒度为整个调度步，B 和 C 本步的结果一起提交。消费者停在某个 yield 时，剩余事件留在本步，下一步等消费者继续拉取。每个实际 token 需要一个小事件对象。上游 vLLM `13148496` 的 `vllm/v1/engine/output_processor.py` 同样用请求状态和 DELTA 输出追踪新增内容，本课消费粒度是原始 token ID。

## 基线与复现

开工时 `refs/heads/v0.7.0` 与 `refs/heads/main` 均为 `de5923bf38cb990e28504129706ed91fee217250`，实现与 UT 无差异。原 `Scheduler.step` 的 pending 保管候选，提交段追加 token、判 EOS 或长度，再经 `PagedKV.release → BlockPool.release` 归还物理块。清空运行槽会在下次准入时归还额度；清除请求缓存引用会释放其卷积与递推状态。基线的分页测试验证了这个顺序和失败重试。

Windows / Python 3.12.10 项目环境开工前复跑历史 46 项全部通过。本课新增 2 项，完整 CPU 回归 48 项通过。进入[项目虚拟环境](../v0.1.0/02-test-environment.md)，使用 `python -m pip install -r requirements.txt` 安装依赖。

```bash
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -p test_stream.py -v
```

在 `test_first_token_before_completion_and_interleaved_ids` 中，首个 next 之后先断言 B.new_ids 仅有 [2]，再按 request_id 筛选所有事件与独立运行逐项比较。可把 B 的额度改为 1，预测它是否还会交付 EOS。[流式 UT](../../../tests/unit/test_stream.py) · [各课提交与验收记录](../../../CHANGELOG.md)

---

[上一课：14 分页执行与容量](../v0.7.0/03-paged-execution.md) · [教程目录](../README.md) · [下一课：16 取消与资源归还](02-cancel.md)
