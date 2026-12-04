#!/usr/bin/env python3
"""Instrumento de auditoria: roda casos contra um agente e mede o que importa.

Mede três coisas, e só três:
  1. acerto (resposta bate com o esperado, por regra declarada)
  2. erro silencioso (respondeu, pareceu certo, não bate)
  3. custo por tarefa entregue

Separa o conjunto em ajuste e holdout. Ganho no ajuste não é ganho — só o holdout diz.

Uso:
    python3 eval_harness.py --casos casos.jsonl --modo mock
    python3 eval_harness.py --casos casos.jsonl --modo http --url https://... --modelo nome --chave $KEY
    python3 eval_harness.py --casos casos.jsonl --modo mock --holdout 0.3 --saida relatorio

Formato do caso (JSONL, uma linha por caso):
    {"id":"c1","entrada":"texto enviado ao agente","esperado":"resposta correta",
     "aceita":["alternativa 1","alternativa 2"],"classe":"faturamento"}
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import unicodedata
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

# Preço por 1M de tokens. Ajuste aqui; o relatório declara a tabela usada.
PRECOS = {"entrada": 0.30, "cache": 0.003, "saida": 1.20}


def normalizar(t: str) -> str:
    t = unicodedata.normalize("NFKD", t or "").encode("ascii", "ignore").decode()
    t = re.sub(r"[^a-z0-9\s]", " ", t.lower())
    return re.sub(r"\s+", " ", t).strip()


def confere(obtido: str, caso: dict) -> bool:
    """Corretor por regra: igualdade normalizada contra esperado ou lista de aceitos."""
    alvos = [caso.get("esperado", "")] + list(caso.get("aceita") or [])
    o = normalizar(obtido)
    return any(o == normalizar(a) for a in alvos if a)


def parece_certo(obtido: str, caso: dict) -> bool:
    """Heurística de 'parece certo': resposta não vazia e com sobreposição de termos."""
    if not obtido or len(obtido.strip()) < 2:
        return False
    alvo = normalizar(caso.get("esperado", ""))
    o = normalizar(obtido)
    if not alvo:
        return bool(o)
    termos = [p for p in alvo.split() if len(p) > 3]
    if not termos:
        return bool(o)
    return sum(1 for t in termos if t in o) / len(termos) >= 0.5


def chamar_mock(caso: dict, rng: random.Random) -> dict:
    """Resposta simulada: acerta quando o caso permite, erra de propósito em parte deles."""
    acerta = rng.random() < 0.7
    texto = caso.get("esperado", "") if acerta else "nao sei responder"
    return {"texto": texto, "tokens_entrada": 420, "tokens_saida": 60, "tokens_cache": 0, "latencia_s": 0.4}


def chamar_http(caso: dict, url: str, modelo: str, chave: str, sessao: str) -> dict:
    corpo = json.dumps({
        "model": modelo,
        "messages": [{"role": "user", "content": caso["entrada"]}],
        "max_tokens": 800,
    }).encode()
    req = urllib.request.Request(url, data=corpo, headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {chave}",
        "x-opencode-session": sessao,
        "User-Agent": "curl/8.5.0",
    })
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=90) as r:
        d = json.loads(r.read())
    uso = d.get("usage") or {}
    return {
        "texto": (d["choices"][0]["message"].get("content") or "").strip(),
        "tokens_entrada": uso.get("prompt_tokens", 0),
        "tokens_saida": uso.get("completion_tokens", 0),
        "tokens_cache": (uso.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
        "latencia_s": round(time.time() - t0, 2),
    }


def carregar(caminho: Path) -> list[dict]:
    casos = []
    for i, linha in enumerate(caminho.read_text(encoding="utf-8").splitlines(), 1):
        linha = linha.strip()
        if not linha:
            continue
        try:
            caso = json.loads(linha)
        except json.JSONDecodeError as e:
            sys.exit(f"linha {i} inválida: {e}")
        if not caso.get("entrada"):
            sys.exit(f"linha {i} sem 'entrada'")
        caso.setdefault("id", f"c{i}")
        casos.append(caso)
    if not casos:
        sys.exit("nenhum caso no arquivo")
    return casos


def custo(uso: dict) -> float:
    novo = max(0, uso["tokens_entrada"] - uso["tokens_cache"])
    return (novo * PRECOS["entrada"] + uso["tokens_cache"] * PRECOS["cache"]
            + uso["tokens_saida"] * PRECOS["saida"]) / 1_000_000


def main() -> int:
    ap = argparse.ArgumentParser(description="Instrumento de auditoria de agente")
    ap.add_argument("--casos", required=True)
    ap.add_argument("--modo", choices=["mock", "http"], default="mock")
    ap.add_argument("--url", default=os.environ.get("AGENTE_URL", ""))
    ap.add_argument("--modelo", default=os.environ.get("AGENTE_MODELO", ""))
    ap.add_argument("--chave", default=os.environ.get("AGENTE_CHAVE", ""))
    ap.add_argument("--holdout", type=float, default=0.3, help="fração separada como holdout")
    ap.add_argument("--semente", type=int, default=7)
    ap.add_argument("--saida", default="")
    a = ap.parse_args()

    casos = carregar(Path(a.casos))
    rng = random.Random(a.semente)
    ordem = casos[:]
    rng.shuffle(ordem)
    n_hold = max(1, int(len(ordem) * a.holdout)) if len(ordem) > 2 else 0
    holdout = {c["id"] for c in ordem[:n_hold]}

    sessao = f"audit-{int(time.time())}"
    resultados = []
    for caso in casos:
        try:
            if a.modo == "http":
                if not (a.url and a.modelo and a.chave):
                    sys.exit("modo http exige --url, --modelo e --chave")
                uso = chamar_http(caso, a.url, a.modelo, a.chave, sessao)
            else:
                uso = chamar_mock(caso, rng)
            erro = None
        except Exception as e:  # erro de ferramenta vira observação, não morte do laço
            uso = {"texto": "", "tokens_entrada": 0, "tokens_saida": 0, "tokens_cache": 0, "latencia_s": 0}
            erro = f"{type(e).__name__}: {e}"
        acertou = confere(uso["texto"], caso) if not erro else False
        resultados.append({
            "id": caso.get("id"),
            "classe": caso.get("classe", "geral"),
            "conjunto": "holdout" if caso.get("id") in holdout else "ajuste",
            "acertou": acertou,
            "erro_silencioso": bool(not acertou and not erro and parece_certo(uso["texto"], caso)),
            "falha_tecnica": erro,
            "custo": round(custo(uso), 6),
            "latencia_s": uso["latencia_s"],
            "obtido": (uso["texto"] or "")[:300],
        })

    def agregar(sel):
        n = len(sel)
        ac = sum(1 for r in sel if r["acertou"])
        es = sum(1 for r in sel if r["erro_silencioso"])
        ft = sum(1 for r in sel if r["falha_tecnica"])
        c = sum(r["custo"] for r in sel)
        lat = sum(r["latencia_s"] for r in sel) / n if n else 0
        return {"n": n, "acertos": ac, "taxa_acerto": round(ac / n, 4) if n else 0,
                "erros_silenciosos": es, "taxa_erro_silencioso": round(es / n, 4) if n else 0,
                "falhas_tecnicas": ft, "custo_total": round(c, 6),
                "custo_por_acerto": round(c / ac, 6) if ac else None, "latencia_media_s": round(lat, 2)}

    geral = agregar(resultados)
    por_conjunto = {k: agregar([r for r in resultados if r["conjunto"] == k]) for k in ("ajuste", "holdout")}
    classes = {}
    for r in resultados:
        classes.setdefault(r["classe"], []).append(r)
    por_classe = {k: agregar(v) for k, v in sorted(classes.items())}

    saida = {"gerado_em": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "modo": a.modo, "casos": len(resultados), "precos_por_1m": PRECOS,
             "geral": geral, "por_conjunto": por_conjunto, "por_classe": por_classe,
             "resultados": resultados}

    print(f"casos: {geral['n']} | acerto: {geral['taxa_acerto']*100:.1f}% | "
          f"erro silencioso: {geral['taxa_erro_silencioso']*100:.1f}% | "
          f"falha técnica: {geral['falhas_tecnicas']} | custo: US$ {geral['custo_total']:.4f}")
    if por_conjunto["holdout"]["n"]:
        h, aj = por_conjunto["holdout"], por_conjunto["ajuste"]
        print(f"  ajuste: {aj['taxa_acerto']*100:.1f}% ({aj['n']}) · holdout: {h['taxa_acerto']*100:.1f}% ({h['n']})")
        if aj["taxa_acerto"] - h["taxa_acerto"] > 0.15:
            print("  ATENÇÃO: ganho concentrado no ajuste. O número que vale é o do holdout.")
    for k, v in por_classe.items():
        print(f"  classe {k:<14} acerto {v['taxa_acerto']*100:5.1f}% · erro silencioso {v['taxa_erro_silencioso']*100:4.1f}% · n={v['n']}")

    if a.saida:
        base = Path(a.saida)
        base.parent.mkdir(parents=True, exist_ok=True)
        base.with_suffix(".json").write_text(json.dumps(saida, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  relatório: {base.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
