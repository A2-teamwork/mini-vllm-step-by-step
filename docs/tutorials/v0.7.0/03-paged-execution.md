# 把块表接进模型后，A 怎样在缺块时完成？

[教程目录](../README.md) · v0.7.0 · 第 14 课　|　[源码：BlockAttention.update](../../../mini_vllm/paged_attention.py#L22) · [对应测试](../../../tests/unit/test_paged_scheduler.py#L45)

[模型接入](#模型在哪一行用到块表) · [容量与重试](#缺块时分清这一轮装不下和整个池装不下) · [单卡对照](#单卡跨块对照)

[上一课](02-block-table.md)已经能从非相邻物理块读回 A 的逻辑前缀。本课把这次读写插入模型每个完整注意力层的 cache update。沿用三块、块长 2 的例子，调用 `engine.scheduler(2, num_blocks=3, block_size=2)` 启用分块路径；`engine.scheduler(2)` 是对照的连续缓存路径。

## 模型在哪一行用到块表

这张调用图从上向下读。调度器沿用上一版的 FIFO、运行槽、prefill/decode 分组和提交时机。变化发生在实际 forward 前的块分配，以及 attention 取得历史 K/V 的位置。

```mermaid
flowchart TD
    S["Scheduler.step 选 A、B"] --> P["按本轮最后一个逻辑位置扩充各自块表"]
    P --> F["TransformersBackend.forward_cached"]
    F --> Q["完整注意力层产生本轮 K 和 V"]
    Q --> U["BlockAttention.update 按请求和层写块、读有效历史"]
    U --> D["左补齐并组行，原注意力算子计算输出"]
    F --> G["Qwen 线性层更新卷积和递推状态"]
    G --> C["按请求保存新状态，提交选词、处理结束"]
    D --> C
```

在 `paged_attention.py::BlockAttention.update`，每个请求的起点是已提交缓存长度。只有调用位置与该层已写长度相符，才允许追加。模型收到的是按逻辑顺序拼回的 K、V，两者的形状都是 `[batch, kv_heads, width, head_dim]`。下面是函数节选。[后端适配器](../../../mini_vllm/paged_attention.py)

```python
if self.pages.lengths.get((rid, layer_idx), 0) != start:
    raise ValueError(f"stale KV prefix for {rid} at layer {layer_idx}")
self.pages.append(rid, layer_idx, key_states[row], value_states[row])
k, v = self.pages.read(rid, layer_idx)
```

Qwen 的普通注意力按上述接口消费真实物理块。线性注意力沿用 Transformers 的卷积和递推实现：本步按执行成员组行，结束后按请求拆回状态。已提交 `Request.cache` 仅保留这些状态。支持的分块后端为本项目验证的文本 GPT-2 与 Qwen3.5-MoE 模型类，目标 Qwen3.6 快照由后者加载。

**收益与代价。** 不相邻的空闲块可以接续长请求，每次持久化只写入新增的 KV。为了接入现有注意力算子，每一层仍按块表收集、复制、补齐整个有效前缀。这条路径验证分块管理和数值正确性，本轮没有计时基准。上游 vLLM `13148496` 的 `KVCacheManager.allocate_slots` 检查可用块与保留量，worker 用块表生成物理槽；生产实现还能让专用 attention 内核直接接收分页布局。

## 缺块时分清“这一轮装不下”和“整个池装不下”

设 P 为 prompt 长度，M 为新增上限。若 M>0，最后一次 forward 需要存入 P+M−1 个位置，因为最后选出的 token 已直接返回。块长 S 时，入场额度为 ⌈(P+M−1)/S⌉；M=0 的额度为 0。接纳时按这个上界保留额度，每一步才分配真正用到的物理块。[预算与调度实现](../../../mini_vllm/scheduler.py)

| 三块池内的边界 | 运行中的请求、块表／有效长度 | 物理空闲 |
|---|---|---:|
| 步 1 提交后 | A [0]／1 | 2 |
| 步 2 提交后 | A [0]／2，B [1]／1 | 1 |
| 步 3 提交后 | A [0,2]／3，B 已释放 1，C 仍等待 | 1 |
| 步 4 提交后 | C [1]／1，A 已释放 0、2 | 2 |
| 步 5 提交后 | C 完成，所有块归还 | 3 |

把池缩到两块，A 仍申请四步，B 即使看到空运行槽也要在 FIFO 等待。A 的两块额度足以运行到底，提交后，B 在下一步入场。把池再缩到一块，单 token prompt 申请三步需要两块，`submit` 会在加入队列前抛出 `ValueError`。这种保守准入避免多个请求彼此占块而无法结束；代价是可能提前遇 EOS 的请求也按最坏情况占用额度，后到的小请求仍受 FIFO 队首约束。

**如果某层写完后下一层失败呢？** `PagedKV.begin_step` 复制块表、空闲队列和有效长度，并共享底层存储。本步只向已提交前缀以外追加；释放的块在下个步边界才提供给新成员。失败时不会提交新增长度，重试会覆盖未提交后缀。CPU 测试在真实 attention 写入后注入异常，验证旧前缀、B 的等待状态与重试结果。[跨层读写与重试测试](../../../tests/unit/test_paged_scheduler.py)

## 单卡跨块对照

从 `b3aca9a` 接续，三步的实现提交见[变更记录](../../../CHANGELOG.md)。从仓库根目录，在[准备好的虚拟环境](../v0.1.0/02-test-environment.md)执行以下必验命令；依赖按 `python -m pip install -r requirements.txt` 安装。Windows / Python 3.12.10、Linux / Python 3.10.12 各通过 CPU 完整 46 项。新增执行测试覆盖连续与分块逐层 KV 对照、两类容量耗尽、EOS 释放及重试。

```bash
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -v
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="$ALLOCATED_GPU_UUID" \
  python -B -m experiments.compare_single --model-dir "$MODEL_DIR" --max-model-len 14 --compare-pages
```

GPU 复用 v0.6.0 的原始输入与到达步；较长的真实 prompt 需要八个物理块，块长仍为 2。Qwen3.6-35B-A3B 在同一张 H20 上只加载一次，贪心生成，BF16 参数。权重索引和 tokenizer.json 的 SHA-256 前缀为 `41b9356101eb` 和 `5f9e4d4901a9`。26 个分片共 71,903,776,776 字节，启动前空闲显存 102,023,102,464 字节。

| 步 | 实际 forward | 提交后块表／有效长度 | 空闲 |
|---|---|---|---:|
| 1 | A | A [0,1,2]／6 | 5 |
| 2 | B，再 A | A [0,1,2,5]／7，B [3,4]／3 | 2 |
| 3 | A+B | A [0,1,2,5]／8；B 完成 | 4 |
| 4 | C，再 A | A [0,1,2,5,4]／9，C [3]／2 | 2 |
| 5 | A+C | A [0,1,2,5,4]／10；C 完成 | 3 |
| 6 | A | A 完成 | 8 |

| 请求 | 固定输入 IDs | 连续缓存新增 IDs | 分块缓存新增 IDs | 双方停止原因 |
|---|---|---|---|---|
| A | 760,1118,7810,9944,4947,513 | 220,17,11,220,18,11 | 220,17,11,220,18,11 | length |
| B | 760,1118,7810 | 3665,314 | 3665,314 | length |
| C | 760,1118 | 3065,567 | 3065,567 | length |

实际有 10 个完整注意力层写入块池。第 4 步 C 复用 B 的块 3，同时 A 用 B 归还的块 4 延长自己的块表，两个请求分别在第 5、6 步完成。连续与分块的每次接纳、forward 成员、选词和释放事件精确相等。含单跑参照的分块阶段峰值 allocated/reserved 为 70,639,494,144 / 72,756,494,336 字节。[验收脚本](../../../experiments/compare_schedule.py)

练习：将 CPU 三块池缩为两块，再复算每步 FIFO 的队首及空闲块数。可用 `test_temporary_shortage_resolves_at_release` 逐步核对预测。

---

[上一课：13 块表与跨块读写](02-block-table.md) · [教程目录](../README.md) · [下一课：15 流式事件](../v0.8.0/01-token-stream.md)
