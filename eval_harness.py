#!/usr/bin/env python3
"""Measure what an LLM agent actually does.

Runs a labeled case set against an agent and reports three numbers that matter:
accuracy, silent errors and cost per successful task. Keeps a holdout split you
did not tune on, measures run-to-run stability, and can fail a build when
accuracy drops.

Usage:
    python3 eval_harness.py --cases example-cases.jsonl --mode mock
    python3 eval_harness.py --cases cases-60.jsonl --mode http --url $URL --model $MODEL --holdout 0.3
    python3 eval_harness.py --cases cases-60.jsonl --mode http ... --repeat 3 --fail-under 0.80

Case format (JSONL, one per line):
    {"id":"c1","input":"customer message","expected":"correct behavior",
     "accepted":["other accepted wording"],"class":"billing"}

Exit codes: 0 ok, 1 accuracy below --fail-under, 2 invalid input.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PRICING = {"input": 0.30, "cached_input": 0.003, "output": 1.20}  # USD per 1M tokens
MOCK_ACCURACY = 0.70  # simulated agent accuracy, so the demo shows hits and misses


# --------------------------------------------------------------------------- grading
def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def matches(obtained: str, case: dict) -> bool:
    """Deterministic rule: normalized equality against expected or any accepted wording."""
    targets = [case.get("expected", "")] + list(case.get("accepted") or [])
    got = normalize(obtained)
    return any(got == normalize(t) for t in targets if t)


def looks_close(obtained: str, case: dict) -> bool:
    """Heuristic for silent errors: answered, looked plausible, did not match."""
    if not obtained or len(obtained.strip()) < 2:
        return False
    target = normalize(case.get("expected", ""))
    got = normalize(obtained)
    if not target:
        return bool(got)
    words = [w for w in target.split() if len(w) > 3]
    if not words:
        return bool(got)
    return sum(1 for w in words if w in got) / len(words) >= 0.5


# --------------------------------------------------------------------------- agents
def call_mock(case: dict, rng: random.Random) -> dict:
    hit = rng.random() < MOCK_ACCURACY
    text = case.get("expected", "") if hit else "i am not sure how to handle this"
    return {"text": text, "input_tokens": 420, "cached_tokens": 0, "output_tokens": 60, "latency_s": 0.4}


def call_http(case: dict, url: str, model: str, key: str, session: str, timeout: int) -> dict:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": case["input"]}],
        "max_tokens": 800,
    }).encode()
    request = urllib.request.Request(url, data=payload, headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {key}",
        "User-Agent": "agent-eval-kit/1.0",
        "x-session-id": session,
    })
    started = time.time()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read())
    usage = body.get("usage") or {}
    return {
        "text": (body["choices"][0]["message"].get("content") or "").strip(),
        "input_tokens": usage.get("prompt_tokens", 0),
        "output_tokens": usage.get("completion_tokens", 0),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
        "latency_s": round(time.time() - started, 2),
    }


def call_with_retry(case, mode, cfg) -> tuple[dict, str | None]:
    """Transport errors become observations, not crashes. Reads only, so retry is safe."""
    attempts, last_error = 0, None
    while attempts < cfg["retries"] + 1:
        attempts += 1
        try:
            if mode == "http":
                return call_http(case, cfg["url"], cfg["model"], cfg["key"], cfg["session"], cfg["timeout"]), None
            return call_mock(case, cfg["rng"]), None
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempts <= cfg["retries"]:
                time.sleep(cfg["backoff"] * attempts)
    empty = {"text": "", "input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "latency_s": 0}
    return empty, last_error


def cost_of(usage: dict, pricing: dict) -> float:
    fresh = max(0, usage["input_tokens"] - usage["cached_tokens"])
    return (fresh * pricing["input"]
            + usage["cached_tokens"] * pricing["cached_input"]
            + usage["output_tokens"] * pricing["output"]) / 1_000_000


# --------------------------------------------------------------------------- input
def load_cases(path: Path) -> list[dict]:
    if not path.exists():
        sys.exit(f"cases file not found: {path}")
    cases = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            case = json.loads(line)
        except json.JSONDecodeError as exc:
            sys.exit(f"line {number} is not valid JSON: {exc}")
        if not case.get("input"):
            sys.exit(f"line {number} has no 'input'")
        case.setdefault("id", f"c{number}")
        case.setdefault("class", "general")
        cases.append(case)
    if not cases:
        sys.exit("no cases in file")
    return cases


def split_cases(cases: list[dict], holdout_ratio: float, seed: int) -> set[str]:
    if len(cases) < 3 or holdout_ratio <= 0:
        return set()
    shuffled = cases[:]
    random.Random(seed).shuffle(shuffled)
    size = max(1, int(len(shuffled) * holdout_ratio))
    return {c["id"] for c in shuffled[:size]}


# --------------------------------------------------------------------------- run
def run(cases, mode, cfg, holdout_ids) -> list[dict]:
    rows = []
    for case in cases:
        runs = []
        for _ in range(cfg["repeat"]):
            usage, error = call_with_retry(case, mode, cfg)
            correct = matches(usage["text"], case) if not error else False
            runs.append({
                "correct": correct,
                "silent_error": bool(not error and not correct and looks_close(usage["text"], case)),
                "technical_failure": error,
                "cost": round(cost_of(usage, cfg["pricing"]), 6),
                "latency_s": usage["latency_s"],
                "obtained": (usage["text"] or "")[:300],
            })
        passed = sum(1 for r in runs if r["correct"])
        rows.append({
            "id": case["id"],
            "class": case.get("class", "general"),
            "split": "holdout" if case["id"] in holdout_ids else "tuning",
            "correct": passed == len(runs),
            "pass_rate": round(passed / len(runs), 4),
            "silent_error": any(r["silent_error"] for r in runs),
            "technical_failure": next((r["technical_failure"] for r in runs if r["technical_failure"]), None),
            "cost": round(sum(r["cost"] for r in runs), 6),
            "latency_s": round(statistics.mean(r["latency_s"] for r in runs), 2),
            "obtained": runs[-1]["obtained"],
        })
    return rows


def summarize(rows: list[dict]) -> dict:
    total = len(rows)
    correct = sum(1 for r in rows if r["correct"])
    cost = sum(r["cost"] for r in rows)
    rates = [r["pass_rate"] for r in rows]
    return {
        "cases": total,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "silent_errors": sum(1 for r in rows if r["silent_error"]),
        "silent_error_rate": round(sum(1 for r in rows if r["silent_error"]) / total, 4) if total else 0.0,
        "technical_failures": sum(1 for r in rows if r["technical_failure"]),
        "total_cost_usd": round(cost, 6),
        "cost_per_success_usd": round(cost / correct, 6) if correct else None,
        "accuracy_stddev": round(statistics.pstdev(rates), 4) if len(rates) > 1 else None,
        "avg_latency_s": round(statistics.mean(r["latency_s"] for r in rows), 2) if total else 0.0,
    }


def build_report(cases, mode, args, rows) -> dict:
    classes = {}
    for row in rows:
        classes.setdefault(row["class"], []).append(row)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": mode,
        "repeat": args.repeat,
        "holdout_ratio": args.holdout,
        "seed": args.seed,
        "pricing_per_1m_usd": args.pricing_used,
        "overall": summarize(rows),
        "by_split": {name: summarize([r for r in rows if r["split"] == name]) for name in ("tuning", "holdout")},
        "by_class": {name: summarize(group) for name, group in sorted(classes.items())},
        "results": rows,
    }


# --------------------------------------------------------------------------- output
def print_summary(report: dict) -> None:
    overall = report["overall"]
    print(f"cases: {overall['cases']} | accuracy: {overall['accuracy']*100:.1f}% | "
          f"silent errors: {overall['silent_error_rate']*100:.1f}% | "
          f"technical failures: {overall['technical_failures']} | cost: US$ {overall['total_cost_usd']:.4f}")
    tuning, holdout = report["by_split"]["tuning"], report["by_split"]["holdout"]
    if holdout["cases"]:
        print(f"  tuning: {tuning['accuracy']*100:.1f}% ({tuning['cases']}) | "
              f"holdout: {holdout['accuracy']*100:.1f}% ({holdout['cases']})")
        gap = tuning["accuracy"] - holdout["accuracy"]
        if gap > 0.15:
            print(f"  warning: tuning is {gap*100:.0f} points above holdout. The holdout is the number that counts.")
    if overall["accuracy_stddev"] is not None:
        print(f"  stability: accuracy varies {overall['accuracy_stddev']*100:.1f} points between runs")
    for name, block in report["by_class"].items():
        print(f"  class {name:<14} accuracy {block['accuracy']*100:5.1f}% | "
              f"silent {block['silent_error_rate']*100:4.1f}% | n={block['cases']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate an LLM agent against a labeled case set.")
    parser.add_argument("--cases", required=True, help="JSONL file with labeled cases")
    parser.add_argument("--mode", choices=["mock", "http"], default="mock", help="mock runs a simulated agent")
    parser.add_argument("--url", default=os.environ.get("AGENT_URL", ""), help="OpenAI-compatible endpoint")
    parser.add_argument("--model", default=os.environ.get("AGENT_MODEL", ""))
    parser.add_argument("--key", default=os.environ.get("AGENT_KEY", ""))
    parser.add_argument("--holdout", type=float, default=0.3, help="fraction reserved as holdout")
    parser.add_argument("--seed", type=int, default=7, help="split seed, keep it fixed for comparability")
    parser.add_argument("--repeat", type=int, default=1, help="runs per case, for stability measurement")
    parser.add_argument("--retries", type=int, default=1, help="retries on transport errors")
    parser.add_argument("--timeout", type=int, default=90, help="seconds per call")
    parser.add_argument("--backoff", type=float, default=1.5, help="seconds between retries")
    parser.add_argument("--fail-under", type=float, default=None, help="exit 1 when accuracy is below this")
    parser.add_argument("--pricing", default="", help="JSON file with input, cached_input and output prices per 1M")
    parser.add_argument("--output", default="", help="write the JSON report to this path")
    args = parser.parse_args()

    cases = load_cases(Path(args.cases))
    pricing = dict(DEFAULT_PRICING)
    if args.pricing:
        pricing.update(json.loads(Path(args.pricing).read_text(encoding="utf-8")))
    args.pricing_used = pricing

    if args.mode == "http" and not (args.url and args.model and args.key):
        sys.exit("mode http requires --url, --model and --key")
    if args.repeat < 1:
        sys.exit("--repeat must be at least 1")

    holdout_ids = split_cases(cases, args.holdout, args.seed)
    cfg = {"url": args.url, "model": args.model, "key": args.key, "timeout": args.timeout,
           "retries": args.retries, "backoff": args.backoff, "repeat": args.repeat,
           "pricing": pricing, "rng": random.Random(args.seed), "session": f"eval-{int(time.time())}"}

    rows = run(cases, args.mode, cfg, holdout_ids)
    report = build_report(cases, args.mode, args, rows)
    print_summary(report)

    if args.output:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  report: {target}")

    if args.fail_under is not None and report["overall"]["accuracy"] < args.fail_under:
        print(f"  FAIL: accuracy {report['overall']['accuracy']*100:.1f}% is below the {args.fail_under*100:.0f}% threshold")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
