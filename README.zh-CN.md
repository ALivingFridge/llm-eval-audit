# LLM Eval Audit · 大模型实验审计

**作者与维护者 · ALivingFridge**

我为自己的模型实验开发并测试了批跑、重试记账和结果审计工具。

[English](README.md) · [运行目录与预算](docs/runs.md) · [隐私](SECURITY.md)

模型批跑中途退出时，一道题可能既有上次的成功记录，又有本次没写完的结果。这个工具保留历次尝试，按最新一次核对每道题。它也支持配对输入、重试预算、批次写锁和已知数据重叠检查。

## 两条合成样本就能验证续跑

在 macOS 或 Linux 上使用 Python 3.11 以上版本，从项目根目录运行。无需模型和密钥。

```sh
python3 -IB cli.py demo
```

| 阶段 | 最新结果完整 | 未完成 | 累计模拟调用 |
| --- | ---: | ---: | ---: |
| 两题首次完成 | 2 | 0 | 2 |
| 一题有更新的未完成尝试 | 1 | 1 | 2 |
| 恢复缺失结果 | 2 | 0 | 3 |
| 再次续跑 | 2 | 0 | 3 |

[预期输出](examples/expected.json)中，最新尝试缺结果会报告错误。恢复后仍提示后端是否实施随机种子无法确认。演示把恢复预算设为 2，未登记的新尝试也会占一次预算。默认恢复预算为 1，普通失败默认不重试。

## 保存并检查记录

```sh
python3 -IB cli.py demo --save demo-run
python3 -IB cli.py audit demo-run/*
python3 -IB cli.py batch validate --config examples/offline.json
python3 -IB cli.py overlap --candidate examples/candidate.jsonl --exposed data/prompts/api-smoke-v1.jsonl
```

保存目录必须是新路径。最后一条命令应返回 1，两条候选中有一条与已用输入完全相同。它不检测语义复述或训练数据污染。审计只核对记录与完整性，不能推断安全性、回答正确率或费用。

可选安装命令为 `python3 -m pip install .`，安装后运行 `llm-audit demo`。从源码运行 `python3 -IB -m unittest discover -s tests -v` 执行测试，部分测试需要监听本机回环地址。真实运行前请阅读[批跑指南](docs/runs.md)，只有明确选择实际运行才应产生模型请求。请勿公开真实运行目录。

[来源与取舍](docs/origin.md) · [贡献](CONTRIBUTING.md) · [MIT](LICENSE)
