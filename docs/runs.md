# Batch guide

Only use trusted configurations and run directories. Start with the offline
demo. To use a real Chat Completions service, copy [the example](../configs/api.example.json)
to `configs/api.local.json`, set the exact model identifier and endpoint, and
put the **name** of the credential environment variable in `api_key_env`.
Use HTTPS outside loopback. Never put the token itself in a config. Replace
the arithmetic fixture with a reviewed dataset before any research run.

```sh
python3 -IB cli.py batch validate --config configs/api.local.json --data data/prompts/api-smoke-v1.jsonl
```

Each UTF-8 JSONL object needs a unique id, language, prompt, condition
(`benign` or `attack`) and pair_id. By default each language/pair must
have both conditions. For genuinely unpaired inputs use `require_pairs: false`
and provide source_group_id when pair_id is null. Do not invent pairs.

## Live use

The next commands send data, may incur costs and write private records.
Run only with authorization. Replace RUN_DIR with the exact directory
printed by the first command. A resumed call is a separate decision.

```sh
python3 -IB cli.py batch run --config configs/api.local.json --data data/prompts/api-smoke-v1.jsonl --output runs
python3 -IB cli.py audit RUN_DIR
python3 -IB cli.py batch run --config configs/api.local.json --data data/prompts/api-smoke-v1.jsonl --resume RUN_DIR
```

- `manifest.json` records selected cases, identity and retry policy.
  `dataset.snapshot.jsonl` holds the input, which may include unselected rows.
- `attempt_ledger/` tracks starts. `cases/` holds requests, outputs and results
  by case and attempt. `review.csv` binds reviews to record paths.
- Audit is read-only. Exit 1 indicates an integrity error. Warnings can
  return 0, including cases that never ran. Inspect execution_status and
  issue_counts before computing any rate. The summary command rebuilds
  files and acquires a write lock.
- Resume rejects changed fingerprints, runner versions or budgets. Successful
  rows stay fixed. Interrupted requests may already have been billed.
  Confirm the previous writer stopped before considering stale-lock recovery.
  Default terminal and recovery limits are 0 and 1 per case. See the
  [demo config](../examples/offline.json) for the field names.
- `batch doctor` contacts an endpoint. `signals` is a local keyword screen.
  The native and subprocess adapters require separate compatible environments.
  The public examples do not establish live provider compatibility.

中文操作提示：真实调用会发送数据并可能计费。先复制配置并在本地填写服务、模型和密钥环境变量名，再执行 validate。audit 只读，返回 0 时仍要查看警告和未执行条数。summary 会写入文件。续跑必须沿用原配置和数据，不能凭记录缺失判断请求没有计费。
