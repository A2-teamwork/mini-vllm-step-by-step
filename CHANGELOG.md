# 迭代记录

## Unreleased

## v1.0.0 · 2026-12-14 · 稳定版

- 2026-12-14，独立执行者 Codex `/root/independent_reader` 验收候选 `0eda40dc204c3072c01c40124f9e93120d06097c`。全新 Linux checkout 和 Python 3.10.12 venv，59 项依赖与锁完全相同，模型 37 个文件 SHA-256 全部通过。[复现教程](docs/tutorials/v1.0.0/01-independent-reproduction.md)
- 禁用 CUDA 后完整收集并通过历史 56 项 UT，失败 0、跳过 0。独立服务客户端的七个事件与直接调度完全一致。单 H20 上两条必验命令均退出 0，验证 1/8 步 IDs、12 步增量分数、批处理、分页与取消后复用。[逐项签收及日志](docs/acceptance/v1.0.0-signoff.md)
- 服务基准 1 轮预热、3 轮测量。本轮 6 个有效 TTFT 样本均值 437.173 ms，12 个输出 / 1.708985507 s = 7.022 token/s。峰值 allocated/reserved 为 70,541,785,088 / 72,754,397,184 字节。[本轮原始时间戳与事件](docs/acceptance/v1.0.0-evidence/service.jsonl)

### v0.9.0 · 服务入口、端到端回放与基准（可发布）

- 开工时 `refs/heads/v0.8.0` 与 `refs/heads/main` 均为 `7ed7f4947807c6625a197113af6f843f2b0b5ed0`。调度器实现与 UT 相同，项目环境复跑历史 52 项全部通过。
- 第 01 课（`8efc1c9`）通过本机 HTTP 暴露提交、逐事件拉取和取消。独立客户端和服务进程回放微型 GPT-2 的 B、C、A 场景，事件逐项等于直接调度。A 零输出取消，B 保留 [3]，C 以 length 完成 [2,3,3]，回放退出码 0。完整 CPU 回归通过 54 项。[协议、启动命令与轨迹](docs/tutorials/v0.9.0/01-service-and-metrics.md#问题一http-服务到底包住了什么) · [服务 UT](tests/unit/test_service.py)
- 第 02 课（`e716bf0`）在服务端接收请求、客户端读到首个 token 和终态时使用同机单调时钟计时。可控时钟 UT 核验 125 ms、8 token / 2 s = 4 token/s、零输出取消无 TTFT。最终 Windows / Python 3.12.10 与 Linux / Python 3.10.12 各通过完整 56 项，失败 0、跳过 0。[指标教程](docs/tutorials/v0.9.0/01-service-and-metrics.md#问题四ttft-和-tokens-从哪些时间点计算) · [指标 UT](tests/unit/test_metrics.py)
- F04 在 `dbe3f5c` 冻结了公开接口、Linux 依赖锁、含 26 个权重分片在内的 37 个模型文件 SHA-256、固定输入、上游 commit、覆盖范围及逐项判据。独立读者的干净环境复现安排在 v1.0.0。[冻结清单](docs/acceptance/v1.0.0.md)
- 冻结后在 103 空闲单 H20 以 Qwen3.6-35B-A3B 重跑验收。同实例无缓存 1/8 步对照通过，经真实 HTTP 预热 1 轮、测量 3 轮。每轮 B [3665] 后取消、A 排队取消、C 完成 [3065,567,1144]，每请求唯一终态。6 个有效 TTFT 样本均值 431.498 ms，12 个输出 / 1.733984773 s = 6.920 token/s，峰值 allocated/reserved 为 70,541,785,088 / 72,754,397,184 字节，退出码 0。[纳秒级原始数据](docs/acceptance/v0.9.0-h20.jsonl) · [基准代码](experiments/benchmark_service.py)

### v0.8.0 · 流式输出与请求取消（可发布）

- 开工时 `refs/heads/v0.7.0` 与 `refs/heads/main` 均指向 `de5923bf38cb990e28504129706ed91fee217250`。项目环境复跑历史 CPU UT，46 项全部通过。原调度器在每步提交时追加 token、判定停止原因、清除请求缓存并归还运行槽及物理块。本版在同一提交点生成可见事件并处理取消。[基线与复现](docs/tutorials/v0.8.0/01-token-stream-and-cancel.md#cpu-必验)
- 第 01 课（`a8c2a81`）按请求从 1 编号并交付 token。EOS 也作为 token 交付，随后产生一个终止事件。两个交错请求的序号和 ID 各自与独立运行一致。完整回归 48 项通过。[流式教程](docs/tutorials/v0.8.0/01-token-stream-and-cancel.md#问题二一个-token-从模型到调用方经过什么) · [流式 UT](tests/unit/test_stream.py)
- 第 02 课（`16aa977`）支持取消 FIFO 中的 A 和已交付一个 token 的 B。两者在同一步终结，B 的槽位与容量从下一步起可供 C 使用。完整回归 50 项通过。[取消教程](docs/tutorials/v0.8.0/01-token-stream-and-cancel.md#问题三取消一个请求时哪些东西被保留或释放) · [取消 UT](tests/unit/test_cancel.py)
- 第 03 课（`fdedd71`）以调度器提交锁确定先后。取消先登记时丢弃尚未提交的候选，EOS 或长度终止先提交时保留原原因。CPU 通过同步事件固定两种顺序，验证重复取消后终止事件和资源归还各一次，其他请求的输出与单跑一致。最终 Windows / Python 3.12.10 与 Linux / Python 3.10.12 各通过 52 项 CPU UT，失败 0、跳过 0。[竞争时序与复现](docs/tutorials/v0.8.0/01-token-stream-and-cancel.md#问题五为什么事件顺序要由提交锁决定)
- 103 单 H20 使用同一 Qwen3.6-35B-A3B 实例。B 和 C 的流式新增 ID 分别为 `[3665,314,264]`、`[3065,567,1144]`，逐项等于非流式结果，各以 length 结束一次；读到 3665 时 B 仍在运行。在取消回放中 A 的 forward 次数为 0，B 只交付 3665。取消提交后空闲块恢复到 3、预留降到 0，C 从空缓存复用物理块 0、1 并生成相同的三个 ID。取消回放合计四次实际 forward，最后一个空闲步没有事件。[逐步资源与输出记录](docs/tutorials/v0.8.0/01-token-stream-and-cancel.md#单卡复现) · [同实例对照断言](experiments/compare_stream.py)

### v0.7.0 · 分块 KV 缓存（可发布）

- 开工时 `refs/heads/v0.6.0` 与 `refs/heads/main` 均为 `0b80e25bb92c6165748488baa45c690510cf07fb`，实现及 UT 无差异。原调度器管理请求 ID、等待队列和运行槽，Request.cache 保存单请求缓存。本版将完整注意力的 K/V 按 token 分块，Qwen 的卷积和递推状态随请求保存。项目环境复跑历史 37 项全部通过。
- [01 · 块池与所有权](docs/tutorials/v0.7.0/01-paged-kv-cache.md#第-2-步a-的第一块写满了旁边又来了-b)（`d975c51`）交付独占分配、整次申请检查与幂等归还。[块池 UT](tests/unit/test_block_pool.py) 加入 2 项，完整回归 39 项通过。
- [02 · 块表与跨块读写](docs/tutorials/v0.7.0/01-paged-kv-cache.md#怎样算出物理地址)（`b3aca9a`）在非相邻的物理块 0、2 读写 A 的 K/V，B 的块 1 归还后交给 C，按请求和层的有效长度限制可读范围。[块表 UT](tests/unit/test_paged_kv.py) 加入 2 项，完整回归 41 项通过。
- [03 · 后端与容量耗尽](docs/tutorials/v0.7.0/01-paged-kv-cache.md#对照源码模型怎样使用块表)（`bae7b64`）接入真实 attention cache update。入场预留完成额度，物理块按已处理位置分配。暂时缺块时 FIFO 等待、活跃请求继续；申请超过全池容量时入队前报错。[执行 UT](tests/unit/test_paged_scheduler.py) 加入 5 项。Windows / Python 3.12.10 与 Linux / Python 3.10.12 各运行 CPU 完整 46 项，各通过 46、失败 0、跳过 0。Linux 命令为 `CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -v`。
- 103 空闲单 H20 离线加载 Qwen3.6-35B-A3B 一次。原 1/8 步单请求回归通过。开启 `--compare-pages` 后，同实例先运行连续缓存调度，再运行块长 2、八块池的调度。10 个完整注意力层实际使用物理块。A 跨入非连续块 5，B 在第 3 步归还块 3、4，第 4 步 C 取得块 3、A 取得块 4。三请求两端的新增 ID、停止原因和逐步事件精确一致，第 6 步八块全部空闲。[实际输出、块表与复现命令](docs/tutorials/v0.7.0/01-paged-kv-cache.md#单卡跨块对照) · [对照断言](experiments/compare_schedule.py)

### v0.6.0 · 连续批调度（可发布）

- 基线 `refs/heads/v0.5.0` 和开工时的 `refs/heads/main` 均为 `624dfde2c97b85751d4f4898d7f80804c3500139`，引擎与 UT 无差异。项目环境实测 30 项历史 CPU UT 全部通过。固定批次靠列表下标对应请求、输出和整批缓存行，新入口 `engine.scheduler(capacity)` 用请求 ID 跟踪输出，在步边界重新选择模型行。
- [01 · 请求入队与状态转换](docs/tutorials/v0.6.0/01-continuous-batching.md#问题二提交请求后谁决定它何时开始)（`d2ad0d5`）增加 FIFO、运行槽、逐步提交和可读取的完成结果。CPU 回归 32 项通过。
- [02 · 解码中途接纳](docs/tutorials/v0.6.0/01-continuous-batching.md#问题四两条请求怎样共享一次解码)（`256c695`）给新请求独立 prefill，将已有请求的 KV、卷积与递推状态按成员组行并共享 decode。CPU 回归 34 项通过。
- [03 · 完成退出与资源复用](docs/tutorials/v0.6.0/01-continuous-batching.md#问题五复用槽位会继承历史吗)（`3abbcc6`）在提交完成输出时释放该槽。CPU 中 B 在第 3 步以 EOS 5 结束，C 在第 4 步以空缓存进入槽 1，A 连续输出 `[2,1,2,1,2,1]`。[调度 UT](tests/unit/test_scheduler.py) 同时覆盖释放次数、失败重试、缓存内容与微型 GPT-2 的实际生成结果。
- CPU 必验命令 `CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -v`。Windows / Python 3.12.10 和 Linux / Python 3.10.12 各通过 37 项（历史 30、新增 7），失败 0、跳过 0。
- 103 空闲单张 H20 离线加载 Qwen3.6-35B-A3B 一次，1,026 个 BF16 参数张量和 3 个 FP32 buffer 均驻留在 cuda:0。无缓存 1/8 步历史对照通过。新增 `--compare-schedule` 逐请求对照调度结果，A/B/C 分别生成 6/2/2 个 ID，10 个 ID 全部相同，三条停止原因均为 length。B 使用两步额度固定结束时刻。第 3 步 A/B 实际共享一次双行 decode，C 等待；第 4 步 C 空缓存入槽，第 5 步 A/C 共享 decode。六个逻辑步实际执行八次 forward。固定输入、逐步输出、显存与复现命令见[单卡对照与历史结果](docs/tutorials/v0.6.0/01-continuous-batching.md#单卡对照与历史结果)。[真机断言](experiments/compare_schedule.py)

### v0.5.0 · 变长固定批处理（可发布）

- 开工时 `refs/heads/v0.4.0` 与 `refs/heads/main` 均为 `c226b53750517a045b7a5e1bdbe767ad812d9fe6`，引擎与 UT 无差异。该提交保留了 `3a5f8fd` 之后七篇教程的修改。Windows / Python 3.12.10 项目环境先通过 24 项历史 CPU UT。
- 实现与 UT 提交 `f6e2a3d`。新增 `Engine.generate_batch(prompts, max_new_tokens)`，固定行号，左填充 prefill，后续共用一次缓存 forward。形状检查覆盖批维、query 长度和词表维。CPU 脚本中两行的三步输出逐行等于单跑，模型调用由六次降为三次。[步骤 01 与核心代码](docs/tutorials/v0.5.0/01-fixed-batch.md)
- 首步 EOS 用例中 A 的新增输出为 `[3]`、原因为 eos，B 为 `[2,2,2]`、原因为 length。两种行序均与单跑相同，全部结束后停止 forward。新增 6 项，Windows 和 Linux / Python 3.10.12 分别执行完整 30 项，各通过 30、失败 0、跳过 0。Linux 命令为 `CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -v`。[逐行停止](docs/tutorials/v0.5.0/01-fixed-batch.md#问题五一行提前结束怎么办) · [复现命令](docs/tutorials/v0.5.0/01-fixed-batch.md#cpu-测试与单卡复现) · [新增 UT](tests/unit/test_batch.py)
- 单 H20 在获准的空闲卡上离线加载 Qwen3.6-35B-A3B 一次。1,026 个 BF16 参数张量和 3 个 FP32 buffer 均驻留在 cuda:0。历史无缓存 1/8 步对照通过。新增缓存对照使用同一组 3-token 和 6-token 输入，各运行 1 步与 8 步，两行合计比较 18 个新增 ID，全部与逐条运行精确相等，停止原因均为 length。8 步合批实际输入形状为一次 2×6、七次 2×1，有效上下文由 (3,6) 增到 (10,13)。该对照阶段显存峰值 allocated/reserved 为 70,415,408,640 / 72,752,300,032 字节。[真实模型对照](experiments/compare_single.py)

### v0.4.0 · 单请求增量解码（分层验收通过，可发布）

- 基线 `refs/heads/v0.3.0` 和本地 `refs/heads/main` 均为 `9ae7de51958c6fee97f456aac5eb32072c285f73`。生产代码与 UT 无差异。Linux / Python 3.10.12 在项目虚拟环境中禁用 CUDA，开工前复跑 18 项，通过 18 项。
- [步骤 01 · 重算基线](docs/tutorials/v0.4.0/01-kv-cache-and-incremental-decoding.md#问题一重复算了什么)（`3bc76d6`）给请求轨迹添加可选的末行 logits 快照。`[1,2,1]` 输入生成三步，forward 长度为 `[3,4,5]`，新增 `[3,2,1]`，停止原因为 length。新增 1 项，完整回归 19 项通过。[重算 UT](tests/unit/test_recompute.py)
- [步骤 02 · 增量解码](docs/tutorials/v0.4.0/01-kv-cache-and-incremental-decoding.md#问题三缓存怎样逐步更新)（`bbaf606`）在请求局部持有模型缓存，prefill 后仅输入上次生成的 token。同一 CPU 用例长度为 `[3,1,1]`，有效上下文长度为 `[3,4,5]`。检查了完整 mask、绝对位置、EOS、零生成、请求隔离、句柄释放和真实微型 GPT-2 的逐元素 FP32 误差。[增量 UT](tests/unit/test_incremental.py)
- CPU 必验命令为 `CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -v`。18 项历史、5 项新增，共 23 项通过，失败 0，跳过 0。依赖为 NumPy 2.2.6、PyTorch 2.9.1、Transformers 5.3.0、tokenizers 0.22.2、Accelerate 1.14.0。
- 103 单张 H20 离线加载 Qwen3.6-35B-A3B，26 分片合计 71,903,776,776 字节，1,026 个 BF16 参数张量与 3 个 FP32 buffer 在同一张卡。六 token 输入在关闭缓存时通过库端 1 步与 8 步回归。三 token 输入 `[760,1118,7810]` 首步两端都得到 3665，整行分数精确相同。第 2 步重算输入长度 4，增量输入 `[3665]`、位置 3、全 1 mask 长度 4，传入的 `Qwen3_5MoeDynamicCache` 长度 3。两端均选出 314，248,320 个 BF16 分数中有 199 个超出预定 `atol=0.25, rtol=0.02`，最大绝对差 0.5087890625（词表索引 23737）。该项触发首轮发布阻塞。[复现脚本](experiments/compare_single.py)

- 复测在启动前空闲 102,023,102,464 字节的单 H20 上完成。三步新增 IDs 均为 `[3665,314,264]`。六 token 输入的 1 步通过，8 步两端均为 `[220,17,11,220,18,11,220,20]`。8 步的首个分数分歧同样在第 2 步，重算输入长 7，增量输入 `[220]`，位置 6，缓存长 6，双方选出 17，2,747 个分数超限，最大绝对差 0.6484375。两个失败用例各自让 Transformers 原生 `generate(use_cache=True)` 独立管理缓存，在首个分歧步，其整行原始 logits 与手写增量逐元素相等。具体产生偏差的层和算子尚未定位。8 步对照（含诊断）峰值 allocated/reserved 为 70,370,512,384 / 72,758,591,488 字节。

- 按 vLLM `13148496` 的 GDN 算子等价测试分层复验。固定八位置输入，对照目标模型实际绑定的分块与递推函数，BF16 输出最大绝对差为 0.0000152587890625，最终状态最大绝对差为 0.0000002086163，均通过算子阈值 `rtol=0.06, atol=0.1`。新增 CPU 用例覆盖仅最终状态损坏的反例。完整 CPU UT 共 24 项通过，失败 0，跳过 0。
- 单张 H20 上的 3、1、8 步请求共 12 步，手写增量的全部原始 logits 与同模型原生缓存逐元素相等，三路生成的 token ID 一致。跨路径 BF16 全词表旧阈值改为诊断，八步末步重算与缓存的最大绝对差 4.125，107,182 个分数超出旧阈值。发布判断采用算子输出和状态、同路径逐步分数、跨路径生成结果这三项。运行命令与结果见[增量教程](docs/tutorials/v0.4.0/01-kv-cache-and-incremental-decoding.md#在单卡上复现)。

### v0.3.0 · 模型执行接口与权重映射（可发布）

- 基线 `refs/heads/V0.2.0` 与本地 main 均为 `16d45d3`。先运行历史 11 项 UT，全部通过。
- [步骤 01](docs/tutorials/v0.3.0/01-model-execution.md)（`6772d2b`）沿用 backend.forward，将批次封装、logits 形状检查与末位置提取收在执行边界。[新增 2 项 UT](tests/unit/test_execution.py) 通过。相同脚本下两版的长度停止、EOS 和超预算轨迹分别调用 1、2、0 次 forward。
- [步骤 02](docs/tutorials/v0.3.0/01-model-execution.md#问题五权重名字不同怎么办)（`85f2662`）支持精确参数别名并严格检查库的加载报告。[新增 5 项权重 UT](tests/unit/test_weights.py) 通过，包括真实落盘的微型快照、缺失键、意外键、形状不匹配和目标名冲突。
- Linux / Python 3.10.12 在禁用 CUDA 的环境运行 `python -B -m unittest discover -s tests/unit -v`。新增 7、历史 11，合计通过 18、失败 0、跳过 0。
- 103 单张 H20、Qwen3.6-35B-A3B、BF16、窗口 14、同实例、无 cache。1 步两端均为 [220]，8 步两端均为 [220,17,11,220,18,11,220,20]，均以 length 停止。8 次 forward 的完整 IDs 及全 1 mask 精确一致，长度为 6 至 13。1026 个 BF16 参数张量与 3 个 FP32 buffer 均位于 cuda:0。加载峰值 allocated/reserved 为 70,214,746,112 / 70,269,272,064 字节，8 步为 70,904,138,752 / 72,752,300,032 字节。

### v0.2.0 · 输入预算与停止原因（可发布）

- [请求预算教程](docs/tutorials/v0.2.0/01-request-budget.md)记录分支基线与接口。按编码后长度和有效服务窗口预检，超额与非法请求在第一次 forward 前抛出 ValueError；合法请求支持满窗口零生成和最后一步 EOS 优先。
- [新增边界 UT](tests/unit/test_request_budget.py) 8 项通过。[历史回归](tests/unit/test_generate.py) 3 项通过。根目录运行 `python -B -m unittest discover -s tests/unit -v`，合计通过 11、失败 0、跳过 0。
- 单 H20 复用 Qwen3.6-35B-A3B 实例，服务窗口设为 14。1 步与 8 步新增 IDs、逐步前缀及 mask 与库生成精确一致，P=6、M=8 恰好填满窗口。

### v0.1.0

- [单卡运行附录](docs/tutorials/v0.1.0/02-test-environment.md)在独立虚拟环境固定四项直接依赖。103 单 H20 实测 Qwen3.6 同实例 1 步和 8 步新增 IDs 精确一致，逐步前缀和 mask 核验通过，CPU UT 3 项通过。v0.1.0 可发布。

- [Qwen3.6-35B-A3B 真机复测](docs/tutorials/v0.1.0/01-single-request.md#从快照构造真实后端)：103 上 26 个分片齐全，张量共 66.97 GiB，离线编码成功。复查时 8 张 H20 均有计算进程，当前 Transformers 4.57.6 无法解析目标架构。单卡 1 步与 8 步验收待测，CPU 回归 3 项通过。

目标版本 `v0.1.0` 的[第一课](docs/tutorials/v0.1.0/01-single-request.md)已完成 CPU 单请求闭环。手写循环从完整前缀的末位置 logits 贪心选词，追加 token 与有效 mask 位，遇 EOS 或达到上限后解码新增 IDs。

- CPU 必验已运行。从根目录执行 `python -B -m unittest discover -s tests/unit -v`，收集 3、通过 3、失败 0、跳过 0。覆盖首末位置选词、首步 EOS、逐步前缀与 mask、8 步上限和返回文本范围。见[测试代码](tests/unit/test_generate.py)。
- [模型后端](docs/tutorials/v0.1.0/01-single-request.md#模型后端的接口)接入单卡离线加载与[同实例对照入口](experiments/compare_single.py)，记录逐步 IDs、mask、首次分歧及阶段显存。完整 CPU UT 再次通过 3、失败 0、跳过 0。
- 103 单卡预检实测：33 个分片的张量共 105.84 GiB，启动前空闲 95.33 GiB。Transformers 4.57.6 的 AutoConfig 也无法识别该架构。原生 tokenizer 已离线编码；目标模型加载、1 步和 8 步 IDs、mask 与显存峰值待测，版本保持 Unreleased。
