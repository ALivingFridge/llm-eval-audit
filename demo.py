"""Replay a partial retry using the real runner, with no model service."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import cc_batch
from audit_run import audit_run


def replay(output):
    args = argparse.Namespace(output=output, resume=None, limit=None,
                              data=ROOT / "data/prompts/api-smoke-v1.jsonl")
    config, samples = cc_batch.read_inputs(ROOT / "examples/offline.json", args.data)
    fake = dict(status="ok", answer="4", model_reported="synthetic-target",
                duration_seconds=0.01, request={"model": "synthetic-target", "seed": 17},
                response={"choices": []}, raw_response='{"choices":[]}')
    timeline = []
    with patch("api_transport.generate", return_value=fake) as calls:
        def run():
            with contextlib.redirect_stdout(io.StringIO()):
                if cc_batch.run_batch(args, config, samples):
                    raise RuntimeError("Synthetic run failed")

        def capture(stage):
            report = audit_run(args.resume)
            timeline.append(dict(stage=stage, simulated_calls=calls.call_count,
                                 integrity=report["integrity_status"],
                                 counts=report["cases"]["execution_status"],
                                 issues=[i["code"] for i in report["issues"]]))

        run()
        args.resume, = output.iterdir()
        capture("baseline")
        case = sorted((args.resume / "cases").iterdir())[0]
        # Simulate a newer attempt interrupted before result.json was written.
        (case / "attempt-0002").mkdir()
        capture("interrupted")
        run()
        capture("recovered")
        run()
        capture("resume_again")
    return timeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path, help="keep synthetic run in a NEW directory")
    args = parser.parse_args()
    if args.save:
        args.save.mkdir(exist_ok=False)
        result = replay(args.save)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            result = replay(Path(tmp))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
