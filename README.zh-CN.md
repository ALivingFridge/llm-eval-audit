# LLM Eval Audit

[English](README.md)

模型评测在重试时中断了。翻到其中一道题的目录，第一次的结果还在，第二次只留下了一个空目录。

```text
attempt-0001/result.json
attempt-0002/    （空目录）
```

审计程序把这道题记为**未完成**。如果用第一次的成功记录顶上，统计表就会掩盖这次中断。旧答案仍然保留，审计报告会标出 `latest_attempt_missing_result`。

我为自己的模型评测写了这套批跑工具。每道题的请求、结果和重试分别记录，方便决定哪些题需要重跑，哪些可以保留。

## 跟着一道题走一遍

在 macOS 或 Linux 上用 Python 3.11 或更高版本，从仓库根目录运行。

```sh
python3 -IB cli.py demo
```

[演示脚本](demo.py)用两道合成题运行批处理程序，在内存中模拟模型响应。第一次跑完后，脚本给其中一道题增加一个空的重试目录。全程无需密钥，也不联网。

| 操作 | 已完成题数 | 累计模拟调用 |
| --- | ---: | ---: |
| 首次跑完 | 2 | 2 |
| 一题重试中断 | 1 | 2 |
| 第一次续跑 | 2 | 3 |
| 第二次续跑 | 2 | 3 |

第一次续跑只补了中断的那一题。第二次续跑没有增加调用。可以直接对照[预期输出](examples/expected.json)，也可以把记录留下来检查。

```sh
python3 -IB cli.py demo --save demo-run
python3 -IB cli.py audit demo-run/*
```

请为 `--save` 选择一个尚不存在的目录。打开运行目录下的 `cases/`，会看到中断那道题的 `attempt-0002` 仍然为空，新结果写在 `attempt-0003` 里。演示把恢复重试上限设为 2，因为那次中断也占一次预算。默认只允许恢复重试 1 次，已经明确失败的请求默认不重试。

## 换成自己的实验之前

- **看完成数。** `audit` 发现完整性错误时返回 1。只有警告时可能返回 0，即使还有题没跑。请看 `cases.execution_status` 和 `issue_counts`。演示恢复后仍有种子警告，因为请求里写了 seed，无法据此确认后端是否采用。
- **核对预算。** 本地没有结果，服务商也可能已经计费。真实续跑会产生新请求。操作前先读[运行目录、预算和接口说明](docs/runs.md)。
- **保护原始记录。** 运行目录可能含提示词、回答和标识符。按[隐私说明](SECURITY.md)保存记录，提问题时请用[合成样例](CONTRIBUTING.md)。

## 不调用模型，先检查输入

```sh
python3 -IB cli.py batch validate --config examples/offline.json
python3 -IB cli.py overlap --candidate examples/candidate.jsonl --exposed data/prompts/api-smoke-v1.jsonl
```

第二条命令预期返回 1。两条候选里有一条与已用提示完全相同。重叠检查依赖精确匹配和已声明的分组编号，语义改写可能漏掉。另一个命令 `signals` 只筛查部分中英文短语。这些检查都不能判定回答是否正确或安全。

批跑程序支持兼容 Chat Completions 的接口和 LM Studio 原生接口。离线演示未测试这两类真实服务。

在虚拟环境中执行 `python3 -m pip install .` 可安装 `llm-audit`。从源码运行 `python3 -IB -m unittest discover -s tests -v` 可执行测试，其中接口测试需要临时监听本机回环地址。

工具由 **ALivingFridge** 开发和维护。原批跑程序与公开版的差异、AI 辅助整理的范围见[来源说明](docs/origin.md)。[MIT 许可](LICENSE)
