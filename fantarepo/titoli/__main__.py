"""Backtest del filone "giocatori come titoli".

    python -m fantarepo.titoli --stagione 2023-24 --semi 20 --semi-simulati 50
    python -m fantarepo.titoli --stagione 2025-26 --budget 100 --puntata-minima 1

Scrive in data/outputs/titoli/<stagione>/ (con un budget diverso da 1.000 €
in data/outputs/titoli/<stagione>_budget<budget>/):
- diagnostica.json      qualità delle previsioni
- riassunto_reali.csv   esiti reali, quote sintetiche con `semi` semi diversi
- riassunto_simulati.csv  esiti simulati dalla posteriori di fine stagione
- traiettorie_*.parquet, registro_*.parquet, pool_*.csv
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd

from fantarepo import config
from fantarepo.titoli import backtest, mercato

BUDGET_BASE = 1000.0


def cartella(stagione: str, budget: float = BUDGET_BASE) -> Path:
    nome = stagione if budget == BUDGET_BASE else f"{stagione}_budget{budget:g}"
    return config.OUT_DIR / "titoli" / nome


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stagione", default="2023-24")
    ap.add_argument("--semi", type=int, default=20)
    ap.add_argument("--semi-simulati", type=int, default=50)
    ap.add_argument("--budget", type=float, default=BUDGET_BASE)
    ap.add_argument("--puntata-minima", type=float, default=0.0)
    ap.add_argument("--processi", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)

    out_dir = cartella(a.stagione, a.budget)
    out_dir.mkdir(parents=True, exist_ok=True)
    imp = backtest.Impostazioni(stagione=a.stagione, budget=a.budget, puntata_minima=a.puntata_minima)
    prep = backtest.prepara(a.stagione)
    print(f"Priori stimata sulla stagione prima: {prep.priori.descrizione()}")

    diag = backtest.diagnostica(prep.tab)
    (out_dir / "diagnostica.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print("Previsioni:", json.dumps(diag))

    pd.set_option("display.width", 200)
    for nome, semi, sim in (("reali", a.semi, False), ("simulati", a.semi_simulati, True)):
        if semi <= 0:
            continue
        print(f"Esiti {nome}:")
        t0 = time.time()
        r = backtest.esegui_molti(prep, imp, mercato.SCENARI, semi, sim, a.processi)
        print(f"  {len(mercato.SCENARI) * semi} stagioni in {time.time() - t0:.0f} s")
        r["registro"].to_parquet(out_dir / f"registro_{nome}.parquet", index=False)
        r["traiettorie"].to_parquet(out_dir / f"traiettorie_{nome}.parquet", index=False)
        r["pool"].to_csv(out_dir / f"pool_{nome}.csv", index=False)
        ria = backtest.riassunto(r["traiettorie"], r["registro"], imp.budget)
        ria.to_csv(out_dir / f"riassunto_{nome}.csv", index=False)
        print(ria.round(3).to_string(index=False))
    print(f"Risultati in {out_dir}")


if __name__ == "__main__":
    main()
