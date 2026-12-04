# agent-eval-kit

Measure what your agent actually does: accuracy, silent errors and cost per successful task, with a holdout you did
not tune on.

```
$ python3 eval_harness.py --cases example-cases.jsonl --mode mock --repeat 2
cases: 12 | accuracy: 66.7% | silent errors: 0.0% | technical failures: 0 | cost: US$ 0.0048
  tuning: 66.7% (9) | holdout: 66.7% (3)
  stability: accuracy varies 23.6 points between runs
  class billing        accuracy 100.0% | silent  0.0% | n=2
```

## Why this exists

Half of 157 companies shipped an agent that passed internal evals and failed in front of the customer.
VentureBeat Pulse Research, June 2026. A quarter of them saw it happen more than once.

The eval was not broken. It was measuring the cases the team could see while they were tuning. When the cases
stopped being the ones they had adjusted for, the agent stopped being right.

Observability tells you the agent is alive. It does not tell you it is correct. In the same period, 89% of teams
reported having observability and only 37% evaluated real traffic (LangChain, 1,340 responses).

## What it measures

| Number | Meaning |
|---|---|
| **accuracy** | the answer matches the expected behavior, by a rule you declare |
| **silent errors** | the agent answered, looked right, and did not match. The failure nobody reports |
| **cost per success** | dollars per task the agent actually got right, not per call |
| **stability** | how much accuracy moves between runs, because agents are not deterministic |

The case set is split into **tuning** and **holdout** before you touch anything. If the two diverge by more than 15
points, the report tells you the gain is probably overfitting.

## What is here, free

| File | What it does |
|---|---|
| `eval_harness.py` | runs the cases, splits the holdout, measures accuracy, silent errors, cost and stability |
| `example-cases.jsonl` | 12 example cases to learn the format |
| `tests/` | the harness own test suite, 10 tests |
| `.github/workflows/eval.yml` | template to run the eval on every pull request |

## What the paid kit adds

60 labeled cases across 6 classes (billing, cancellation, logistics, exchange, commercial, escalation), the
one-page report generator in markdown and HTML, a sample report produced by the harness, a pricing file for your
provider, the two-hour runbook and email support for install issues. Link in the repository description.

## Quickstart

```bash
python3 eval_harness.py --cases example-cases.jsonl --mode mock --repeat 2
```

`mock` runs a simulated agent, so you see the output before connecting anything.

Connect your agent, any OpenAI-compatible endpoint:

```bash
export AGENT_KEY=...
python3 eval_harness.py --cases my-cases.jsonl --mode http \
  --url https://your-endpoint/v1/chat/completions --model your-model \
  --holdout 0.3 --repeat 2 --output report.json
```

Case format, one per line:

```json
{"id":"c1","input":"what the customer wrote","expected":"the correct behavior",
 "accepted":["another acceptable wording"],"class":"billing"}
```

## What it does not do

- It does not fix your agent.
- It does not invent labels. If nobody knows the correct answer, the case does not go in.
- It does not replace tracing tools. Those show what happened; this measures whether it was right.

## License

MIT. See `LICENSE`.
