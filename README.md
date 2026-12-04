# agent-eval-kit

Measure what your agent actually does: accuracy, silent errors and cost per successful task, with a holdout you did
not tune on.

```
$ python3 eval_harness.py --casos casos.jsonl --modo http --url $URL --modelo $MODEL --holdout 0.3
casos: 60 | acerto: 71.7% | erro silencioso: 6.7% | falha técnica: 0 | custo: US$ 0.0481
  ajuste: 73.8% (42) · holdout: 66.7% (18)
```

## Why this exists

Half of 157 companies shipped an agent that passed internal evals and failed in front of the customer.
VentureBeat Pulse Research, June 2026. A quarter of them saw it happen more than once.

The eval was not broken. It was measuring the cases the team could see while they were tuning. When the cases
stopped being the ones they had adjusted for, the agent stopped being right.

Observability tells you the agent is alive. It does not tell you it is correct. In the same period, 89% of teams
reported having observability, and only 37% evaluated real traffic (LangChain, 1,340 responses).

## What it measures

| Number | Meaning |
|---|---|
| **accuracy** | the answer matches the expected answer, by a rule you declare |
| **silent errors** | the agent answered, looked right, and did not match. The failure nobody reports |
| **cost per success** | dollars per task the agent actually got right, not per call |

And it splits `ajuste` from `holdout`: the cases you tune on and the cases you don't. If the two diverge by more
than 15 points, the framework tells you the gain is probably overfitting.

## Quickstart

```bash
git clone <this repo>
cd agent-eval-kit
python3 eval_harness.py --casos casos-exemplo.jsonl --modo mock
```

`mock` runs a simulated agent so you can see the output before connecting anything.

Connect your agent (any OpenAI-compatible endpoint):

```bash
export AGENTE_CHAVE=...
python3 eval_harness.py --casos casos-exemplo.jsonl --modo http \
  --url https://your-endpoint/v1/chat/completions \
  --modelo your-model \
  --holdout 0.3 --saida relatorio
```

Case format, one per line:

```json
{"id":"c1","entrada":"what the customer wrote","esperado":"the correct answer",
 "aceita":["another acceptable wording"],"classe":"billing"}
```

## What is free and what is paid

This repo is MIT and includes the runner and 12 example cases.

The paid kit adds: 60 labeled cases across 6 error classes, the one-page report generator, the 2-hour runbook, a
12-minute screencast and email support for install issues. Link in the repo description.

## What it does not do

- It does not fix your agent.
- It does not invent labels. If nobody knows the correct answer, the case does not go in.
- It does not replace tracing tools. Those show what happened; this measures whether it was right.

## License

MIT for the code in this repository. See `LICENSE`.
