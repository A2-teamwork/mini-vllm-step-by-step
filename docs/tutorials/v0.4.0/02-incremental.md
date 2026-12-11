# 第二次 forward 为什么只需要一个 token？

上一课的“山水山”生成三个 token 时，三次 forward 依次读取 3、4、5 个位置。第二次调用又读了一遍最初的三个 ID。因果模型中，旧位置的状态只依赖它之前及当前位置的输入。在相同模型、相同前缀和相同绝对位置下，可以把这些状态交给下一步继续用。[全前缀基线](01-full-prefix.md)

## 新增代码模块与缓存归属

这张时序图从上往下读。Engine 持有本次请求的缓存句柄，后端把句柄和输入交给模型，模型更新缓存后将其返回。每次新请求都从空句柄开始。

```mermaid
sequenceDiagram
    participant E as Engine._generate_ids
    participant B as TransformersBackend.forward_cached
    participant M as 模型实例
    E->>B: prefill：输入 1,2,1，位置 0,1,2
    B->>M: past_key_values=None，use_cache=True
    M-->>B: 三行 logits，含三个位置的缓存
    B-->>E: logits 和缓存
    E->>B: decode：输入 3，位置 3，四位有效 mask
    B->>M: 上一步缓存和新输入
    M-->>B: 一行 logits，更新后的缓存
    B-->>E: logits 和缓存
    E->>E: 选出 2，再输入 2 完成第三步
```

| 步 | 已缓存位置数 | 送入模型的 IDs | position_ids | attention_mask | 选出 ID |
|---|---:|---|---|---|---:|
| prefill | 0 | 1,2,1 | 0,1,2 | 1,1,1 | 3 |
| decode | 3 | 3 | 3 | 1,1,1,1 | 2 |
| decode | 4 | 2 | 4 | 1,1,1,1,1 | 1 |

1. **Engine 决定送哪些位置。** 后端实现 `forward_cached` 时，公开入口默认走增量路径。首步取整个 prompt，以后取刚选出的一个 token。若 mask 长度为 L、本次输入长度为 Q，位置取半开区间 `[L-Q,L)`。mask 覆盖全部有效上下文。显式 `use_cache=False` 可复跑上一课的重算对照，原有仅实现 `forward` 的后端也仍走重算。[引擎](../../../mini_vllm/engine.py)
2. **后端处理模型协议。** 新增的 `TransformersBackend.forward_cached` 把 IDs、mask 和 position 放到模型设备上，把上一轮输出的 `past_key_values` 原样传回。首次传入 None，由模型构造适合其架构的缓存。例如目标 Qwen 同时包含线性注意力层和完整注意力层，其缓存还有卷积、递推状态。请求结束后局部句柄随调用退出，共享的后端只持有模型和 tokenizer 等模型级对象。[后端实现](../../../mini_vllm/transformers_backend.py)
3. **执行边界按 Q 检查 logits。** 两条路径共用 `last_position`，期望 `[1,Q,V]`。第二步的正确形状是 `[1,1,6]`，而有效上下文已有四个位置。Engine 对这一行执行原有的 argmax、追加和 EOS 判断。最后选出的 ID 可以直接交付，本次请求到此结束，省去一次多余的 forward。[形状检查](../../../mini_vllm/execution.py)

## 设计收益与代价

三次 forward 处理的输入位置由 12 个降为 5 个，同时两条轨迹必须选出相同的三个 ID。缓存使每次 decode 可以省去旧位置的前向计算，代价是请求存活期间需要保留模型状态，完整注意力层的缓存还会随序列增长。本例统计输入位置，运行时延需另外计时。Engine 保留完整逻辑前缀和 mask，构建设备 mask 仍需处理 L 个有效位。

上游 vLLM 提交 `13148496dec601c2ccecb732ce9cc3c073c3e440` 的 `vllm/v1/worker/gpu/model_runner.py` 同样区分已计算的 token 数和本次 query 长度。runner 维护请求的 `num_computed_tokens`，调用 `prepare_pos_seq_lens` 填写本轮位置和序列长度。本课的对应量是上表第二列和 position_ids，物理缓存由模型库管理。

## 用两个独立请求核对生命周期

起点为 `3bc76d6`，实现提交为 `bbaf606`。沿用上课的 Linux / Python 3.10.12 与依赖锁。以下 CPU 必验命令分别收集 5 项与完整 24 项，实测均通过。[增量 UT](../../../tests/unit/test_incremental.py) · [依赖锁](../../../requirements.txt)

```bash
python -m pip install -r requirements.txt
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -p test_incremental.py -v
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -v
```

- `test_steps_and_release_on_length` 逐步核对表中的位置、有效上下文、分数和输出。函数返回后通过弱引用检查缓存已释放。
- `test_first_eos_then_independent_request` 令首步选出 EOS 5，要求恰好一次 forward。紧接着用同一引擎生成“水”，首步位置重新从 0 开始。若把缓存误放在共享后端，第二次请求会带上前一条请求的状态。
- `test_empty_generation_allocates_no_cache` 检查合法零生成和超预算拒绝都产生零次模型调用。
- `test_transformers_fp32_cache` 在同一微型 GPT-2 上独立运行两条路径，逐元素比较整行 FP32 logits，同时要求每步选中 ID 精确相等。

## 在单卡上复现

使用本地 Qwen3.6-35B-A3B 快照，模型索引与 tokenizer.json 的 SHA-256 前缀分别为 `41b9356101eb`、`5f9e4d4901a9`。26 个分片约 66.97 GiB，单卡还需容纳运行时缓冲和请求缓存。按运行附录复查空闲 GPU 后，从仓库根目录执行必验命令。[环境与显存预检](../v0.1.0/02-test-environment.md) · [同实例对照入口](../../../experiments/compare_single.py)

```bash
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="$ALLOCATED_GPU_UUID" \
  python -B -m experiments.compare_single --model-dir "$MODEL_DIR" --max-model-len 14 --compare-cache
```

两端共用一个 eval 模型，贪心单束，初始输入固定。先用前三个 ID `[760,1118,7810]` 生成三步，再用完整六个 ID `[760,1118,7810,9944,4947,513]` 检验 1 步和 8 步。六 token 输入的历史预期分别是 `[220]` 和 `[220,17,11,220,18,11,220,20]`。三个 token 的输入改变了上下文，以同次重算结果为参照。

### 为什么分三层验证

vLLM 提交 `13148496` 的 `tests/kernels/mamba/test_replayssm_prefill_decode_equivalence_gdn.py` 固定算子输入，对比分块计算和逐位置递推的输出及最终状态。它给 BF16 激活使用的容差是 `rtol=0.06, atol=0.1`。这个数值对应 GDN 张量。在本项目中，运行时调用 Transformers 的算子，按同一思路设置以下检查。

| 要回答的问题 | 对照与断言 | 单 H20 实测 |
|---|---|---|
| 同一段输入能否正确延续 GDN 状态？ | 从目标模型取实际绑定的 chunk 和 recurrent 函数，用种子 42 生成相同的 8 个位置。逐位置比较输出，再比较最终状态，两处都用上述 GDN 容差 | 输出最大绝对差 0.00001526，最终状态最大绝对差约 0.000000209 |
| 引擎传递缓存后，模型是否得到原生缓存路径的分数？ | 同一实例上调用原生 `generate(use_cache=True, output_logits=True)`。逐步比较整行原始 BF16 logits，要求最大绝对差为 0，同时核对手写端的 query、mask、绝对位置与缓存长度 | 3、1、8 步用例合计 12 步，每步 248,320 个候选分数逐元素相等 |
| 改为增量后，调用方看到的结果是否一致？ | 对重算、手写缓存和原生缓存逐步比贪心 ID，检查预算内的调用次数及停止。重算与缓存之间的 BF16 分数差另行记录 | 三组分别生成 `[3665,314,264]`、`[220]`、`[220,17,11,220,18,11,220,20]`，都因长度停止 |

第一行隔离了 GDN 算子，使用固定张量。后两行走真实 prompt 和完整模型。CPU 的 `test_gdn_outputs_and_final_state` 还故意只破坏最后一步返回的状态：即使输出仍正确，状态断言也必须失败。[验收脚本](../../../experiments/compare_single.py) · [对应 UT](../../../tests/unit/test_incremental.py)

**如何读旧阈值。** 脚本继续记录 BF16 重算与缓存的 `recompute_max_abs` 和 `outside_old_threshold`（原阈值 `atol=0.25, rtol=0.02`）。例如八步用例第八步的最大绝对差是 4.125，107,182 个分数超限，但手写缓存与原生缓存的同一行逐元素相等，两者均选出 20。原阈值缺少对应模型的跨路径基线，现用于观测数值漂移。FP32 微型模型仍要求增量与重算在 `atol=rtol=1e-5` 内一致。[完整验收记录](../../../CHANGELOG.md)

将脚本后端的第一个输出改成 EOS，预测两条路径会各自送入多少个位置。两者都只执行一次长度为 3 的 prefill，增量的计算收益从第二次调用才开始出现。
