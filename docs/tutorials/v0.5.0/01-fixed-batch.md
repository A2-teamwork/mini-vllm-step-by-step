# 两个不同长度的 prompt 怎样共享一次 forward？

[教程目录](../README.md) · v0.5.0 · 第 07 课　|　[源码：Engine._generate_batch_ids](../../../mini_vllm/engine.py#L55) · [对应测试](../../../tests/unit/test_batch.py#L32)

[批量输入](#从单行执行边界到两行输入) · [位置对齐](#把位置mask-和-logits-对到同一行) · [运行测试](#复现与练习)

[v0.4.0](../v0.4.0/02-incremental.md) 已经能先读完整 prompt，再用缓存每步只读一个 token。现在“山”和“山山水”同时到达，各生成三步。逐条调用 `generate` 要执行六次 forward。本课的 `engine.generate_batch(["山", "山山水"], 3)` 只执行三次，每次模型都能看到两行。返回的两个字符串按输入顺序排列。

## 从单行执行边界到两行输入

基线 `refs/heads/v0.4.0` 与当时的 `refs/heads/main` 均为 `c226b53750517a045b7a5e1bdbe767ad812d9fe6`。它比引擎提交 `3a5f8fd` 多收录了七篇教程的修改。两个分支的引擎与 UT 一致，开工时在 Windows / Python 3.12.10 的项目虚拟环境复跑 24 项，全数通过。

沿旧调用链看三个接口。预算检查可以逐行复用。`TransformersBackend.forward_cached` 已经能把二维列表转成设备张量，整批可以传一个缓存句柄。原先 `Engine._generate_ids` 把一条 query 包成单行，`last_position` 又将输出限制为 `[1,Q,V]`。这两处需要扩展。历史 `test_three_full_prefixes`、`test_steps_and_release_on_length` 和 `test_transformers_fp32_cache` 保留单请求的长度、缓存和选词基线。[引擎](../../../mini_vllm/engine.py) · [执行接口](../../../mini_vllm/execution.py) · [缓存后端](../../../mini_vllm/transformers_backend.py)

下面的架构图从上往下读。新增路径先排好各行，再进入上一版已有的缓存后端。

```mermaid
flowchart TD
    S["旧入口 generate"] --> U["单行循环"]
    B["新入口 generate_batch"] --> P["逐行编码、校验预算、左侧补齐"]
    P --> L["固定批次循环"]
    U --> F["共用 forward_cached 和模型实例"]
    L --> F
    F --> O["logits 和更新后的缓存"]
    O --> R["批路径取每行末列，分别选 token"]
```

## 把位置、mask 和 logits 对到同一行

设 A 的 IDs 为 `[1]`，B 为 `[1,1,2]`，脚本后端的 pad 为 4。prefill 宽度 W=3。对于长度为 L 的行，真实位置 j 出现在物理列 W−L+j，最后一个真实位置总在 W−1。mask 告诉注意力哪些键可见，position 告诉模型每个真实 token 在本请求中的编号。短行的“山”在第 2 列，逻辑位置仍是 0。

| 调用 | query，形状 | 每行 mask | 每行 position | 有效上下文长度 |
|---|---|---|---|---|
| prefill | `[[4,4,1],[1,1,2]]`，2×3 | `001 / 111` | `[0,0,0] / [0,1,2]` | 1 / 3 |
| decode 1 | `[[3],[2]]`，2×1 | `0011 / 1111` | `[1] / [3]` | 2 / 4 |
| decode 2 | `[[1],[2]]`，2×1 | `00111 / 11111` | `[2] / [4]` | 3 / 5 |

提交 `f6e2a3d` 在 `mini_vllm/engine.py::Engine._generate_batch_ids` 的首次 forward 前加入以下代码。预算检查发生在补齐之前，整批校验通过才开始推理。

```python
padding = width - len(ids)
query.append([pad] * padding + list(ids))
masks.append([0] * padding + [1] * len(ids))
positions.append([0] * padding + list(range(len(ids))))
```

在同一循环中，下面三行衔接后端与选词。`last_positions` 校验 `[B,Q,V]` 后返回 `logits[:, -1]`，形状为 `[B,V]`。argmax 沿词表轴给每行返回一个 ID。表中第二次调用虽然两行共用物理缓存宽度 3，A 的下一位置仍应为 1。把宽度当成每行位置会给 A 错填 3。

```python
logits, cache = self.backend.forward_cached(query, masks, positions, cache)
# 此处源码还检查返回的缓存句柄
scores = last_positions(logits, len(inputs), len(query[0]))
tokens = scores.argmax(-1).tolist()
```

上游 vLLM 的同一原则可在提交 `13148496` 的 `vllm/v1/worker/gpu/model_runner.py` 中追踪。runner 用每个请求本轮的 token 数构造 `query_start_loc`，调用 `input_batch.py::prepare_pos_seq_lens`，内核以该请求已计算的长度加上本轮偏移得到位置。runner 再用 `input_batch.logits_indices` 选取采样所需的隐藏状态。上游把 query 紧凑排列，本课用二维左填充接入已有模型接口，两者都要分别定位每个请求最后一个真实 token。

**收益与代价。** 这个例子把模型调用从六次降到三次，复用了 v0.4.0 的增量缓存。首轮实际只有四个有效输入，却要构造六个张量位置，其中两个 padding 位也占用批次宽度。两条请求长度相差越大，prefill 的空位越多。这个例子测得的是调用次数与张量形状，耗时提升需要单独计时。

## 复现与练习

从仓库根目录在项目虚拟环境执行。依赖和镜像准备见[运行附录](../v0.1.0/02-test-environment.md)及[依赖锁](../../../requirements.txt)。

```bash
python -m pip install -r requirements.txt
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -p test_batch.py -v
```

CPU 必验实测收集 6 项，其中本课覆盖 4 项。`test_padded_prefill_and_cached_decode` 核对上表中每次调用的两行，逐行比较单跑和合批 IDs，并通过公开入口得到“清山清”和“水水水”。`test_logits_shape_and_last_valid_column` 给每个位置填不同分数，验证整行选取。`test_tiny_model_matches_single` 使用微型 FP32 GPT-2 真实缓存核对生成 ID。`test_zero_and_rejected_batches_do_no_forward` 确认空批、零预算及包含非法请求的批次均无模型调用。[批处理 UT](../../../tests/unit/test_batch.py)

把 A 延长为“山山”，手算首轮的 mask 与第二轮的位置。首轮 A 只剩一个 padding，第二轮位置变为 2。下一课保持原始长短输入，改变 EOS 条件，观察其中一行提前结束。

---

[上一课：06 增量解码](../v0.4.0/02-incremental.md) · [教程目录](../README.md) · [下一课：08 批内独立停止](02-row-stop.md)
