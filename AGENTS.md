# AGENTS.md

Instructions for coding agents (Claude Code, Cursor, Codex) working inside this repository.

## What this project is

A measurement tool for LLM agents. It runs a set of labeled cases against an agent endpoint and reports accuracy,
silent errors and cost per successful task, keeping a holdout separate from the tuning set.

## Rules

1. Never change `confere()` or the cost formula without a test that fails first. They are the measurement itself.
2. The holdout split uses a fixed seed (`--semente`). Do not make it random per run; comparability matters more than
   variety.
3. A new case must follow the JSONL schema: `id`, `entrada`, `esperado`, optional `aceita` and `classe`.
4. Do not add dependencies. Standard library only, so the kit runs on any machine with Python 3.10+.
5. Errors from the agent must become observations, not crashes. See the `try/except` in the main loop.
6. Never print or commit API keys. Credentials come from environment variables.

## How to verify a change

```bash
python3 eval_harness.py --casos casos-exemplo.jsonl --modo mock
python3 -m unittest discover -s tests -v
```

Both must pass before any commit.
