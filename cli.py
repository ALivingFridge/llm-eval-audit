"""Source and installed entry point for LLM Eval Audit."""
from pathlib import Path
import argparse
import subprocess
import sys

COMMANDS = {"demo": "demo", "audit": "audit_run", "batch": "cc_batch",
            "overlap": "check_dataset_isolation", "signals": "evaluate_signals"}


def main():
    p = argparse.ArgumentParser(prog="llm-audit", description=__doc__)
    p.add_argument("--version", action="version", version="%(prog)s 0.1.0rc1")
    p.add_argument("command", choices=COMMANDS)
    choice = p.parse_args(sys.argv[1:2]).command
    source = Path(__file__).resolve().with_name(COMMANDS[choice] + ".py")
    return subprocess.call([sys.executable, "-IB", str(source), *sys.argv[2:]])


if __name__ == "__main__":
    raise SystemExit(main())
