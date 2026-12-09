# 迭代记录

## Unreleased

目标版本 `v0.1.0` 的[第一课](docs/tutorials/v0.1.0/01-single-request.md)已完成 CPU 单请求闭环。手写循环从完整前缀的末位置 logits 贪心选词，追加 token 与有效 mask 位，遇 EOS 或达到上限后解码新增 IDs。

- CPU 必验已运行。从根目录执行 `python -B -m unittest discover -s tests/unit -v`，收集 3、通过 3、失败 0、跳过 0。覆盖首末位置选词、首步 EOS、逐步前缀与 mask、8 步上限和返回文本范围。见[测试代码](tests/unit/test_generate.py)。
- 103 单卡必验集成待测。下一轮在相同模型实例和初始输入下，对照 1 步与 8 步的原始新增 IDs。
