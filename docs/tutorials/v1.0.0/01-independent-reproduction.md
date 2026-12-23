# 用干净环境沿一条请求核验终版

[教程目录](../README.md) · v1.0.0 · 第 20 课　|　[源码：run](../../../experiments/compare_single.py#L217) · [HTTP 测试](../../../tests/unit/test_service.py#L35) · [验收清单](../../acceptance/v1.0.0.md)

[候选与环境](#从候选-sha-开始) · [CPU事件](#由-cpu-事件判断公开接口) · [单卡主线](#将同一条请求放回单卡主线) · [复算指标](#从原始时间戳重算-ttft-和吞吐)

v0.9.0 已经能从 HTTP 提交 B、C、A，在读到 B 的首个 token 后取消 A、B，并统计首 token 延迟。终版把这个场景交给独立执行者。完整复现需要候选仓库、冻结的依赖和模型快照，以及一张空闲 H20。只想核对结果时，可以直接查看下表的归档记录，不必安装模型或切换分支。本课沿同一条请求说明怎样判断环境相同、输出相同，以及本轮的时间怎样算出来。[冻结清单和完整命令](../../acceptance/v1.0.0.md)

| 先查什么 | 打开哪份记录 | 重点核对 |
|---|---|---|
| 环境和快照 | [环境与摘要](../../acceptance/v1.0.0-evidence/environment.txt) | Python 3.10.12，37 个文件摘要全部通过。 |
| CPU 与 HTTP | [测试和回放](../../acceptance/v1.0.0-evidence/cpu.txt) | 56 项通过，B、C、A 的七个事件顺序一致。 |
| 单卡与分页 | [主线记录](../../acceptance/v1.0.0-evidence/mainline.jsonl) | 找 `native_max_abs`、`tables` 和 `free`，末步 8 块归还。 |
| 延迟与吞吐 | [服务时间戳](../../acceptance/v1.0.0-evidence/service.jsonl) | 去掉预热，剩 3 轮、6 个 TTFT 样本、12 个输出 ID。 |

## 从候选 SHA 开始

开工时 `refs/heads/v0.9.0` 和 `refs/heads/main` 都指向 `0eda40dc204c3072c01c40124f9e93120d06097c`。祖先检查通过，两个分支的服务、基准和测试无差异。选择这个 SHA 作为候选，可以把所有实验直接追溯到已冻结的接口。签收提交另外保存教程与证据。

下面的检出命令只在**单独的新克隆**中执行。候选 SHA 固定了当时的被测代码，不等同于随后归档证据的标签或当前分支。请在当前教程页保留上表链接，候选快照本身不含后续的签收记录。若使用 Git bundle 传输，`git clone -b v1.0.0 candidate.bundle checkout` 也会保留原始 Git 对象。将临时文件和虚拟环境放在仓库外、空间充足的同一数据盘。本轮机器的系统临时分区只剩约 2.8 GiB，可在执行清单前这样选择目录：

```bash
RUN=$(mktemp -d "$HOME/f04-XXXXXXXX")
mkdir "$RUN/tmp"
export TMPDIR="$RUN/tmp"
export CANDIDATE_SHA=0eda40dc204c3072c01c40124f9e93120d06097c
git checkout --detach "$CANDIDATE_SHA"
git rev-parse HEAD
test -z "$(git status --porcelain)"
```

按[清单第 1 节](../../acceptance/v1.0.0.md#1-固定制品和环境)用 Python 3.10.12 新建 venv。安装后同时执行 pip check 和包表 diff。前者检查依赖关系，后者能发现多装、少装或版本不同。模型也需要两层证据：索引给出参数到分片的映射，逐文件 SHA-256 则能发现同名分片的内容变化。37 个摘要包括 26 个权重分片与 11 个配置、词表等文件。快照目录只读，校验命令在该目录执行，清单使用绝对路径。

## 由 CPU 事件判断公开接口

下图从左向右读。保留 v0.8.0 的调度提交点与 v0.9.0 的服务缓冲，读者在最右侧观察实际交付的结果。

```mermaid
flowchart LR
    Q[B、C、A 三次 HTTP 提交] --> H[服务解码请求 JSON 并计时]
    H --> S[调度器入队与单步提交]
    S --> E[服务缓冲本步事件]
    E --> R[客户端拉取一个事件并计时]
    R -->|读到 B 的首个 ID 后取消 A、B| H
    S -->|终态提交| K[释放槽位、请求缓存与物理块]
```

在 [service.py](../../../mini_vllm/service.py) 里找到这段。调度器已经算出的 C(1) 可以在 B(1) 之后保留到下一次拉取。跨请求合批不会改变各请求的序号。

```python
if not self.pending:
    self.pending.extend(self.scheduler.step().events)
return asdict(self.pending.popleft()) if self.pending else None
```

先执行 `CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -v`。微型 GPT-2 使用固定种子和词表。观察事件顺序应为 B(1)=3、C(1)=2、A cancelled、B cancelled、C(2)=3、C(3)=3、C length。A 进入队列后零输出取消；B 已交付的 3 留在结果中；C 已提交的首个 token 仍可读取。每个终态只出现一次。HTTP 进程级用例还与直接调用调度器逐事件对照。[服务 UT](../../../tests/unit/test_service.py) · [取消竞争 UT](../../../tests/unit/test_cancel.py)

## 将同一条请求放回单卡主线

按[清单第 4 节](../../acceptance/v1.0.0.md#4-同实例单卡主线与服务基准)依次启动两个独立 Python 进程。每次启动前查指定 UUID 的使用率、空闲显存和计算进程，两次使用同一张卡。第一条命令依次验证无缓存基线、固定批、连续与分页调度、取消和增量分数；第二条命令运行无缓存基线后从服务入口测量。每个进程独立加载一次模型。

从主线日志中查找 `manual` 与 `reference`，先对照 1 步与 8 步的原始 IDs，再查 `native_max_abs` 查看手写增量与原生缓存路径的逐步分数差。对 GDN 检查输出和最终状态，对分页查 `tables`、`free` 及 `released`。这样可以区分“最后选词相同”和“下一次请求确实可以复用空块”。[同实例对照](../../../experiments/compare_single.py) · [分页轨迹](../../../experiments/compare_schedule.py)

## 从原始时间戳重算 TTFT 和吞吐

读到服务日志的 `service_round` 行时，跳过第 0 轮预热。以 B 为例，从服务回执的 received_ns 到客户端读完第一个 token 的 first_ns 都属于 TTFT。A 没有 first_ns，仍然有终止时刻。每轮分子为 B 的 1 个加 C 的 3 个，窗口由最早的接收到最晚的终止决定。合并三轮时使用总 token 数除以总窗口，避免不同窗口长度造成权重差异。

下面的 Bash 示例默认读取仓库已归档的 `service.jsonl`，从含有归档的仓库根目录运行，只需 Python 标准库。复算自己的实验时，把 `LOG` 的值换成 `"$OUT/service.log"`，其中 `OUT` 是验收清单创建的日志目录。

```bash
LOG=docs/acceptance/v1.0.0-evidence/service.jsonl
python - "$LOG" <<'PY'
import json
import statistics
import sys

samples, tokens, duration = [], 0, 0
with open(sys.argv[1], encoding="utf-8") as log:
    for line in log:
        if not line.startswith('{"service_round"'):
            continue
        row = json.loads(line)
        if row["warmup"]:
            continue
        reqs = row["requests"].values()
        samples.extend((r["first_ns"] - r["received_ns"]) / 1e6
                       for r in reqs if r["first_ns"] is not None)
        tokens += sum(r["tokens"] for r in reqs)
        duration += max(r["finished_ns"] for r in reqs) - min(r["received_ns"] for r in reqs)
assert len(samples) == 6 and tokens == 12 and duration > 0
print(statistics.mean(samples), "ms", tokens * 1e9 / duration, "token/s")
PY
```

使用上述归档，四舍五入到三位小数应为 **437.173 ms、7.022 token/s**。第 19 课的 [v0.9.0 参考数据](../../acceptance/v0.9.0-h20.jsonl)来自另一次测量，结果为 431.498 ms、6.920 token/s。两次计算口径相同，复算时不要混用日志。

可用 CPU 指标用例中的 10.000、10.125 和 12.000 秒手算一次：首个 token 等待 125 ms，窗口内交付 8 个 ID 得到 4 token/s。再把首次可见时刻推迟到 10.250 秒，终止时刻和输出数保持固定，此时 TTFT 翻倍，吞吐相同。[可控时钟 UT](../../../tests/unit/test_metrics.py) · [本轮签收与实测数据](../../acceptance/v1.0.0-signoff.md)

---

[上一课：19 首 token 延迟与吞吐](../v0.9.0/01-service-and-metrics.md#问题四ttft-和-tokens-从哪些时间点计算) · [教程目录](../README.md) · [查看签收报告](../../acceptance/v1.0.0-signoff.md)
