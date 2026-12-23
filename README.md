# vLLM Step by Step

从生成第一个 token 开始，对照 vLLM 源码，逐步实现一个推理引擎。每轮实现配套中文教程，每个版本都有单元测试。

学完 `v0.1.0` 到 `v1.0.0`，你可以基于 PyTorch 和 Transformers 搭建一个单卡文本推理服务。模型库负责文本编码、权重读取和模型 `forward`，你负责生成循环、请求调度、KV 缓存管理和服务接口。再读 vLLM 源码时，你可以沿同一个请求找到模型执行的位置、管理请求状态的组件，以及缓存被归还的时刻。

[从第一课开始](docs/tutorials/v0.1.0/01-single-request.md) · [全部中文教程](docs/tutorials/README.md) · [迭代记录](CHANGELOG.md)

## 先在 CPU 上跑通第一课

第一课只需 Python 3.10 和 NumPy。测试后端用固定的词表分数驱动引擎的生成循环，在 CPU 上就能验证输出。

克隆仓库后，在仓库根目录运行 `python -m venv .venv`。Windows CMD 用 `.venv\Scripts\activate.bat` 激活环境，PowerShell 用 `.\.venv\Scripts\Activate.ps1`，Linux 用 `source .venv/bin/activate`。进入环境后，安装 NumPy 并运行第一组测试。

```bash
python -m pip install numpy==2.2.6
python -B -m unittest discover -s tests/unit -p "test_generate.py" -v
```

预期有 3 项测试通过。打开 `test_last_position_and_new_text`，跟着 `engine.generate("山水", 8)` 走一遍。第一次 `forward` 读取“山水”并选中“清”，第二次读取“山水清”并选中结束标记（EOS）。看看测试怎样断言引擎只返回新增的“清”。[测试用例](tests/unit/test_generate.py) · [生成循环](mini_vllm/engine.py)

## 从 v0.1.0 到 v1.0.0 能掌握什么

| 版本与教程入口 | 学完后能独立完成的工作 |
|---|---|
| [v0.1.0 · 单请求生成](docs/tutorials/v0.1.0/01-single-request.md) | 读取末位置的 logits，用 `argmax` 选出下一个 token，把编码、生成与解码串成只返回新增文本的贪心循环。 |
| [v0.2.0 · 输入边界](docs/tutorials/v0.2.0/01-request-budget.md) | 在首次模型调用前判断输入和生成预算能否放进窗口，处理零生成，并区分 EOS 与长度上限两种停止原因。 |
| [v0.3.0 · 模型执行](docs/tutorials/v0.3.0/01-model-execution.md)与[权重加载](docs/tutorials/v0.3.0/01-model-execution.md#问题五权重名字不同怎么办) | 校验模型输出的批次、序列和词表维度，映射权重名称，把缺失键、意外键和形状错误定位到具体参数。 |
| [v0.4.0 · 增量解码](docs/tutorials/v0.4.0/01-kv-cache-and-incremental-decoding.md#问题三缓存怎样逐步更新) | 在 prefill 时计算整个提示，后续 decode 每次只输入一个新 token。用全前缀重算核对位置、mask、缓存状态和输出。 |
| [v0.5.0 · 变长批处理](docs/tutorials/v0.5.0/01-fixed-batch.md) | 用左填充将不同长度的请求合批，让每一行独立停止，并验证逐行输出与单独运行一致。 |
| [v0.6.0 · 连续批调度](docs/tutorials/v0.6.0/01-continuous-batching.md#六步时间线) | 在已有请求生成途中接纳新请求，按请求 ID 提交结果，在短请求结束时释放槽位，让等待中的请求接续执行。 |
| [v0.7.0 · 分块 KV 缓存](docs/tutorials/v0.7.0/01-paged-kv-cache.md#第-2-步a-的第一块写满了旁边又来了-b) | 把逻辑 token 位置映射到物理块和块内偏移，验证跨块读写、请求间隔离和块复用，判断容量不足时应等待还是拒绝。 |
| [v0.8.0 · 流式输出与取消](docs/tutorials/v0.8.0/01-token-stream-and-cancel.md#问题二一个-token-从模型到调用方经过什么) | 在生成结束前交付 token，处理排队中和执行中的取消，验证取消与自然完成相遇时终止事件只发一次、资源只归还一次。 |
| [v0.9.0 · 服务入口](docs/tutorials/v0.9.0/01-service-and-metrics.md#问题一http-服务到底包住了什么)与[性能基准](docs/tutorials/v0.9.0/01-service-and-metrics.md#问题四ttft-和-tokens-从哪些时间点计算) | 通过本地 HTTP 提交请求、读取事件和取消请求，从客户端时间戳和 token 计数计算首 token 延迟（TTFT）与输出吞吐。 |
| [v1.0.0 · 独立复现](docs/tutorials/v1.0.0/01-independent-reproduction.md) | 固定代码、依赖和模型快照，在干净环境中重跑 CPU 测试与单卡服务回放，依据原始 token ID、事件轨迹和退出码判断版本能否发布。 |

## 每一版怎么学

按上表从早到晚读。每版先看教程开头的问题，写下你预期的 token、调用次数或请求状态，再读实现、运行对应测试。想知道某项能力究竟改了哪些代码，可以留在 `main`，用教程标出的起止提交做对比。例如学习 v0.4.0 时，下面的命令展示从全前缀重算到增量解码的实现和 UT 改动。

```bash
git diff 3bc76d6 bbaf606 -- mini_vllm/ tests/unit/
```

读这份差异时可以用一个问题自测：同一个 3-token 输入生成 3 步，为什么两种实现的 `forward` 输入长度分别是 `[3,4,5]` 和 `[3,1,1]`，新增 token ID 却应该相同？沿测试里的断言找到前缀、位置和缓存句柄的传递位置，再用同样的方法读调度器的请求轨迹与块池的分配记录。[重算基线](docs/tutorials/v0.4.0/01-kv-cache-and-incremental-decoding.md#问题一重复算了什么) · [增量解码 UT](tests/unit/test_incremental.py)

学完一版，可以从对应的 UT 回到实现，看请求状态究竟归谁维护。学到连续批调度时，先在测试里找到 B 结束、C 到达的那一步，再去调度器里找释放槽位和提交输出的位置。[调度 UT](tests/unit/test_scheduler.py) · [调度器](mini_vllm/scheduler.py)

要复现整套引擎，先按验收清单安装锁定的依赖，从仓库根目录运行 `python -B -m unittest discover -s tests/unit -v`。`v1.0.0` 的验收基线是 56 项 CPU 测试。具备单张 H20 和 Qwen3.6-35B-A3B 快照后，再按清单运行真实模型对照和 HTTP 服务回放。签收报告列出了可逐项核对的输出与日志。量化、多卡并行、推测解码和多模态的上游源码入口也收录在清单中。[独立读者验收清单](docs/acceptance/v1.0.0.md) · [本版签收报告](docs/acceptance/v1.0.0-signoff.md)
