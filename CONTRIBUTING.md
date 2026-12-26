# Contributing to LLM Eval Audit

Include the attempt numbers, expected retry budget and a synthetic status sequence.

Run `python3 -IB -m unittest discover -s tests -v` from the project root.
Describe the old and new behavior and add a regression test covering both
a valid case and a failure case. Keep historical results frozen. Put new
experiments in a separately named study. Explain how you verified AI-assisted
work. Use invented inputs in issues and follow [SECURITY.md](SECURITY.md).
