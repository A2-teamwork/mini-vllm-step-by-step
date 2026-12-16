# 迭代记录

## Unreleased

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
