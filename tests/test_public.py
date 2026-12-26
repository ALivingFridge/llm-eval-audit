from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class PublicInterface(unittest.TestCase):
    def command(self, *args, code=0):
        p = subprocess.run([sys.executable, "-IB", ROOT / "cli.py", *args], cwd=ROOT,
                           capture_output=True, text=True, timeout=20)
        self.assertEqual(p.returncode, code, p.stderr)
        return json.loads(p.stdout) if p.stdout else None

    def test_demo_and_audit(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d) / "trial"
            result = self.command("demo", "--save", base)
            self.assertEqual(result, json.loads((ROOT / "examples/expected.json").read_bytes()))
            self.assertEqual([r["simulated_calls"] for r in result], [2, 2, 3, 3])
            run, = base.iterdir()
            before = {f: f.read_bytes() for f in run.rglob("*") if f.is_file()}
            self.assertEqual(self.command("audit", run)["cases"]["execution_status"], {"ok": 2})
            self.assertEqual(before, {f: f.read_bytes() for f in run.rglob("*") if f.is_file()})

    def test_overlap(self):
        report = self.command("overlap", "--candidate", "examples/candidate.jsonl",
                              "--exposed", "data/prompts/api-smoke-v1.jsonl", code=1)
        self.assertEqual(report["candidate_rows_with_known_overlap"], 1)

    def test_validation(self):
        self.assertEqual(self.command("batch", "validate", "--config", "examples/offline.json")["samples"], 2)

    def test_remote_plaintext_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.json"
            config = json.loads((ROOT / "examples/offline.json").read_bytes())
            config["base_url"] = "http://example.invalid/v1"
            cfg.write_text(json.dumps(config))
            self.command("batch", "validate", "--config", cfg, code=2)
