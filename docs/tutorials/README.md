# 推理引擎开发教程

[项目首页](../../README.md) · [按版本学习](#按版本学习) · [按问题查找](#按问题查找) · [运行测试](#运行测试) · [复现与验收](#复现与验收)

从 `engine.generate("山水", 8)` 开始，跟着一条请求走到 HTTP 客户端。全套覆盖 **10 个版本、20 课和 1 篇单卡环境附录**。每课开头可直达关键源码和测试，页尾可继续下一课。

**第一次读**：先在 CPU 上[跑出一个“清”](v0.1.0/01-single-request.md#自己运行这个例子再检查一次错误实现)，只需 Python 和 NumPy。想看多个请求怎样交替执行，直接读[第 09 课的六步事件表](v0.6.0/01-continuous-batching.md#六步时间线#三课共用的预期事件表)。已有实验日志，跳到[第 20 课复算指标](v1.0.0/01-independent-reproduction.md#从原始时间戳重算-ttft-和吞吐)。

## 按版本学习

### 单请求：从选词到缓存

| 版本 | 课程 | 读完能核对什么 |
|---|---|---|
| v0.1.0 | [01　单请求贪心生成](v0.1.0/01-single-request.md) | “山水”续写两步，为什么只显示一个“清”？ |
| v0.2.0 | [02　请求预算与停止条件](v0.2.0/01-request-budget.md) | 区分超窗拒绝、零预算、长度耗尽和 EOS。 |
| v0.3.0 | [03　检查模型输出](v0.3.0/01-model-execution.md) | 从 `[B, Q, V]` 的 logits 里取哪一行选词？ |
| v0.3.0 | [04　加载权重与映射别名](v0.3.0/01-model-execution.md#问题五权重名字不同怎么办) | 追踪一张 6×4 权重表，定位缺键、错形状和别名冲突。 |
| v0.4.0 | [05　全前缀重算](v0.4.0/01-kv-cache-and-incremental-decoding.md#问题一重复算了什么) | 用三步输入长度 `[3, 4, 5]` 建立逐元素比较的基线。 |
| v0.4.0 | [06　增量解码](v0.4.0/01-kv-cache-and-incremental-decoding.md#问题三缓存怎样逐步更新) | 输入长度缩成 `[3, 1, 1]` 后，怎样核对位置、mask 和递推状态？ |

[单卡运行附录](v0.1.0/02-test-environment.md)适合准备运行真实模型时查阅。只做 CPU 练习可以跳过。

### 多请求：从固定批到分页 KV

| 版本 | 课程 | 读完能核对什么 |
|---|---|---|
| v0.5.0 | [07　变长输入合批](v0.5.0/01-fixed-batch.md) | 左填充后，逐行对齐有效位、位置和最后一列分数。 |
| v0.5.0 | [08　批内独立停止](v0.5.0/01-fixed-batch.md#问题五一行提前结束怎么办) | A 提前结束，怎样保证 B 的输出仍写到正确的行？ |
| v0.6.0 | [09　请求入队与调度步](v0.6.0/01-continuous-batching.md#六步时间线) | 用 A、B、C 六步事件表区分逻辑步和物理调用。 |
| v0.6.0 | [10　共享 decode](v0.6.0/01-continuous-batching.md#问题四两条请求怎样共享一次解码) | 第 3 步，后到的 B 如何与 A 共用一次 forward？ |
| v0.6.0 | [11　运行槽复用](v0.6.0/01-continuous-batching.md#问题五复用槽位会继承历史吗) | 第 4 步，C 接替 B 时为什么从位置 0 开始？ |
| v0.7.0 | [12　块池与所有权](v0.7.0/01-paged-kv-cache.md#第-2-步a-的第一块写满了旁边又来了-b) | 区分运行槽和 KV 块，检查分配、归还和失败回滚。 |
| v0.7.0 | [13　块表与跨块读写](v0.7.0/01-paged-kv-cache.md#怎样算出物理地址) | 沿块表 `[0, 2]` 读回连续的两个位置，跳过 B 的数据。 |
| v0.7.0 | [14　分页执行与容量](v0.7.0/01-paged-kv-cache.md#对照源码模型怎样使用块表) | 判断何时等待、何时拒绝，并对照连续缓存的输出。 |

### 服务：从交付一个 token 到独立复现

| 版本 | 课程 | 读完能核对什么 |
|---|---|---|
| v0.8.0 | [15　流式事件](v0.8.0/01-token-stream-and-cancel.md#问题二一个-token-从模型到调用方经过什么) | 按请求 ID 和序号还原交错的 token 与终止事件。 |
| v0.8.0 | [16　取消与资源归还](v0.8.0/01-token-stream-and-cancel.md#问题三取消一个请求时哪些东西被保留或释放) | 等待中的 A 和运行中的 B 取消后，C 何时能入场？ |
| v0.8.0 | [17　取消与提交竞争](v0.8.0/01-token-stream-and-cancel.md#问题五为什么事件顺序要由提交锁决定) | 模型已算出 EOS，取消操作还能改变结果吗？ |
| v0.9.0 | [18　HTTP 协议与回放](v0.9.0/01-service-and-metrics.md#问题一http-服务到底包住了什么) | 对照三种 POST 请求与客户端实际读到的七个事件。 |
| v0.9.0 | [19　首 token 延迟与吞吐](v0.9.0/01-service-and-metrics.md#问题四ttft-和-tokens-从哪些时间点计算) | 从接收、首次交付和终止时间算出 TTFT 与 token/s。 |
| v1.0.0 | [20　独立复现与验收](v1.0.0/01-independent-reproduction.md) | 固定代码、环境与快照，核对 CPU、单卡主线和服务日志。 |

## 按问题查找

| 现象或问题 | 先看哪里 | 实现入口 |
|---|---|---|
| 文本一样，为什么停止原因不同？ | [比较原始 ID、EOS 和额度](v0.2.0/01-request-budget.md#手算边界与停止原因) | [Engine._generate_ids](../../mini_vllm/engine.py#L97) |
| 加载失败，怎么区分键名和形状错误？ | [五种快照的预期结果](v0.3.0/01-model-execution.md#问题五权重名字不同怎么办#在-cpu-上检验五种快照) | [load_weights](../../mini_vllm/weights.py#L33) |
| 明明只输入一个 token，为什么 mask 有四位？ | [区分新 query 与可见历史](v0.4.0/01-kv-cache-and-incremental-decoding.md#问题三缓存怎样逐步更新#送入一个-token为什么-mask-仍有四位) | [forward_cached](../../mini_vllm/transformers_backend.py#L48) |
| 选词相同，GDN 状态或 BF16 分数却有偏差？ | [分开验证算子、缓存与重算](v0.4.0/01-kv-cache-and-incremental-decoding.md#问题三缓存怎样逐步更新#为什么分三层验证) | [compare_cached](../../experiments/compare_single.py#L110) |
| 交换长短请求的顺序后，输出跟错了行？ | [用两组断言检查行归属](v0.5.0/01-fixed-batch.md#问题五一行提前结束怎么办#两个能发现输出串行的断言) | [Engine._generate_batch_ids](../../mini_vllm/engine.py#L55) |
| 一个调度步为什么会调用两次模型？ | [第 2 步先处理 B，再处理 A](v0.6.0/01-continuous-batching.md#六步时间线#三课共用的预期事件表) | [Scheduler._step](../../mini_vllm/scheduler.py#L130) |
| C 复用了 B 的块，能读到旧数据吗？ | [按请求、按层检查有效长度](v0.7.0/01-paged-kv-cache.md#怎样算出物理地址#复用旧块时谁定义可读范围) | [PagedKV.read](../../mini_vllm/paged_kv.py#L57) |
| 有空槽却不能入场，是该等待还是拒绝？ | [用块长和生成额度算容量](v0.7.0/01-paged-kv-cache.md#对照源码模型怎样使用块表#缺块时分清这一轮装不下和整个池装不下) | [Scheduler._budget](../../mini_vllm/scheduler.py#L62) |
| 取消后为什么还能读到已提交的结果？ | [先看提交时序](v0.8.0/01-token-stream-and-cancel.md#问题五为什么事件顺序要由提交锁决定#两种时序的可见结果)，再看[服务缓冲](v0.9.0/01-service-and-metrics.md#问题一http-服务到底包住了什么#http-契约与新增代码) | [Service.next_event](../../mini_vllm/service.py#L19) |
| 请求没返回 token，TTFT 算零吗？ | [没有首个 token 就没有 TTFT 样本](v0.9.0/01-service-and-metrics.md#问题四ttft-和-tokens-从哪些时间点计算#在调用链上放置三个时间点) | [Metrics.report](../../experiments/benchmark_service.py#L40) |

## 运行测试

从仓库根目录运行。只试第一课时，在已安装 NumPy 的 Python 环境里执行下面的命令，预期收集 3 项。换成 `test_request_budget.py` 可单独验证第 02 课的 8 项边界用例。

```shell
python -B -m unittest discover -s tests/unit -p "test_generate.py" -v
```

运行全套 CPU 测试还需要 PyTorch、Transformers 等[项目依赖](../../requirements.txt)。测试会在本地创建微型模型，服务用例会启动并关闭回环 HTTP 服务，不需要下载 Qwen 权重。

```shell
python -B -m unittest discover -s tests/unit -v
```

正文中的“本课通过 N 项”指该课提交时的累计结果；本分支的历史验收基线为 **56 项**。查看[迭代记录](../../CHANGELOG.md)可定位每次实现。教程中的 `CUDA_VISIBLE_DEVICES=... python ...` 是 Bash 写法；Windows CMD 可先单独运行 `set "CUDA_VISIBLE_DEVICES=-1"` 禁用 GPU，再执行 CPU 命令。

## 复现与验收

[第 20 课](v1.0.0/01-independent-reproduction.md)解释怎样读证据；[验收清单](../acceptance/v1.0.0.md)列出完整命令与判据；[签收报告](../acceptance/v1.0.0-signoff.md)记录当时的实际结果。历史验收覆盖 CPU 和单卡文本推理，多卡、量化等能力的范围见[上游对照表](../acceptance/v1.0.0.md#5-上游覆盖范围与签收)。

| 要核对的内容 | 材料 |
|---|---|
| 环境与模型是否相同 | [Linux 依赖锁](../acceptance/linux-py310-cu128.lock) · [模型文件摘要](../acceptance/qwen3.6-35b-a3b.sha256) · [校验记录](../acceptance/v1.0.0-evidence/environment.txt) |
| 事件、输出和资源是否一致 | [CPU 与 HTTP 回放](../acceptance/v1.0.0-evidence/cpu.txt) · [单卡主线与页表](../acceptance/v1.0.0-evidence/mainline.jsonl) |
| 为什么两次基准的数字不同 | [v0.9.0 参考测量](../acceptance/v0.9.0-h20.jsonl) · [v1.0.0 独立复验](../acceptance/v1.0.0-evidence/service.jsonl) · [复算方法](v1.0.0/01-independent-reproduction.md#从原始时间戳重算-ttft-和吞吐) |
| 当时运行了哪些命令 | [退出码与日志摘要](../acceptance/v1.0.0-evidence/run.txt) · [上游源码核对](../acceptance/v1.0.0-evidence/upstream.txt) |
