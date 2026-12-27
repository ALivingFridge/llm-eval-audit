# LLM Eval Audit

[简体中文](README.zh-CN.md)

A retry stops before it writes a result. Here is what remains for one case.

```text
attempt-0001/result.json
attempt-0002/    (empty)
```

The first answer is still on disk. The latest attempt is **incomplete**.
LLM Eval Audit reports `latest_attempt_missing_result` so the earlier success
can’t hide the interruption.

I wrote this runner to keep track of attempts during my own model evaluations.
It records requests and results per case, accounts for retries and checks a run
before you decide whether to resume it.

## Follow one interrupted case

From the repository root, run this on macOS or Linux with Python 3.11 or later.

```sh
python3 -IB cli.py demo
```

The [demo](demo.py) runs the batch code on two synthetic cases with an in-memory
stand-in for the model. It creates an empty retry directory for one case. No API
key or network connection is needed.

| Stage | Complete cases | Calls so far |
| --- | ---: | ---: |
| First run | 2 | 2 |
| Empty retry directory | 1 | 2 |
| First resume | 2 | 3 |
| Second resume | 2 | 3 |

The first resume makes one simulated call, for the interrupted case. The
second makes none. Compare the [expected output](examples/expected.json) or
save the files and look inside `cases/` yourself.

```sh
python3 -IB cli.py demo --save demo-run
python3 -IB cli.py audit demo-run/*
```

Use a fresh directory for `--save`. In the affected case, `attempt-0003` contains
the recovered result. The empty `attempt-0002` is still there. The demo allows
two recovery retries because the interrupted attempt consumes one. The default
allows one recovery retry and no retries for terminal failures.

## Before resuming a real run

- **Read the counts.** `audit` exits 1 for an integrity error. A warning can
  return 0 even if some cases never ran. Inspect `cases.execution_status` and
  `issue_counts`. The demo retains a warning because a requested seed alone
  cannot show what the backend did with it.
- **Check the budget.** A missing local result leaves the provider's billing
  status unresolved. A live resume can send another request. Review the
  [run layout, retry rules and transport settings](docs/runs.md) first.
- **Keep the records private.** Run folders can contain prompts, responses
  and identifiers. Use synthetic files in [bug reports](CONTRIBUTING.md).
  See [data handling](SECURITY.md).

## Check a batch without calling a model

```sh
python3 -IB cli.py batch validate --config examples/offline.json
python3 -IB cli.py overlap --candidate examples/candidate.jsonl --exposed data/prompts/api-smoke-v1.jsonl
```

Expect exit code 1 from the second command. One of the two candidate prompts occurs
in the reference file. The check uses exact matches and declared group IDs.
Paraphrases can escape it. The separate `signals` command screens a limited set
of English and Chinese phrases. Neither tool grades answer quality or safety.

For live evaluations, the runner supports Chat Completions-compatible endpoints
and a native LM Studio adapter. The offline demo exercises neither service.
Some command diagnostics are in Chinese.

To install the `llm-audit` command, run `python3 -m pip install .` in a virtual
environment. Run `python3 -IB -m unittest discover -s tests -v` from source.
Transport tests start temporary servers on the local loopback interface.

Maintained by **ALivingFridge**. The [source notes](docs/origin.md) describe
the earlier runner, AI-assisted packaging and what the offline demo can establish.
[MIT license](LICENSE)
