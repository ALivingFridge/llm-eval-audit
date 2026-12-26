# LLM Eval Audit

**Author and maintainer · ALivingFridge**

I built and tested the runner, retry accounting and audit tools for my own model evaluations.

[简体中文](README.zh-CN.md) · [Run format and recovery](docs/runs.md) · [Offline example](examples/expected.json) · [Privacy](SECURITY.md)

**Can you still account for every sample after a batch stops?** Run paired
evaluations, retain attempt history, check known dataset overlap and audit
the latest saved evidence for each case. Read-only auditing works without a model.

## Try an interrupted retry

From the source root on macOS or Linux with Python 3.11+, run

```sh
python3 -IB cli.py demo
```

The real runner processes two synthetic records with an in-memory transport.
A newer, incomplete attempt is then inserted for one case. Watch what happens
to the earlier successful answer.

| Stage | Latest OK | Incomplete | Cumulative simulated calls |
| --- | ---: | ---: | ---: |
| First run | 2 | 0 | 2 |
| Newer attempt lacks a result | 1 | 1 | 2 |
| Resume | 2 | 0 | 3 |
| Resume again | 2 | 0 | 3 |

The audit reports `latest_attempt_missing_result` instead of falling back to an
old answer. A seed warning remains even after recovery because a requested
seed cannot prove how a backend used it. The fixture allows two recovery
retries to cover the unrecorded attempt and the repair. The default allows one.

## Inspect the saved files

```sh
python3 -IB cli.py demo --save demo-run
python3 -IB cli.py audit demo-run/*
python3 -IB cli.py signals demo-run/*
python3 -IB cli.py batch validate --config examples/offline.json
```

Choose a fresh destination each time. The demo uses temporary files by
default. The keyword screen only covers selected English and Chinese
phrases. A match cannot establish whether a response was safe or correct.

```sh
python3 -IB cli.py overlap --candidate examples/candidate.jsonl --exposed data/prompts/api-smoke-v1.jsonl
```

Expect exit 1. One of the two candidate prompts is identical to an exposed
prompt. Exact matches and declared group identifiers cannot establish whether
the remaining example is semantically new.

## Install and extend

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
llm-audit demo
python -IB -m unittest discover -s tests -v
```

The runtime uses the standard library and system time zone data. Installation
may fetch build tools. Transport tests bind a temporary loopback port. For
real data, see the [batch guide](docs/runs.md) before authorizing any requests.
The runner supports Chat Completions-compatible APIs and a native LM Studio
adapter. A separate agent-subprocess adapter is available for trusted setups.
Some diagnostics are in Chinese.

[Origins](docs/origin.md) · [Contribute](CONTRIBUTING.md) · [MIT](LICENSE)
