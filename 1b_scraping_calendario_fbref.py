#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Scarica il calendario della Serie A da FBref per una stagione
e salva il risultato in un file Excel, riga dopo riga.
"""

import io
import re
import sys
import requests
import pandas as pd
from bs4 import BeautifulSoup, Comment
from openpyxl import Workbook

LEAGUE_COMP_ID = 11  # Serie A

def _fetch_html(url: str) -> str:
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    return r.text

def _read_all_tables_from_html(html: str) -> list[pd.DataFrame]:
    soup = BeautifulSoup(html, "lxml")
    blobs = [str(soup)]
    for c in soup.find_all(string=lambda t: isinstance(t, Comment)):
        blobs.append(c)
    tables = []
    for blob in blobs:
        try:
            for t in pd.read_html(io.StringIO(blob)):
                tables.append(t)
        except ValueError:
            pass
    return tables

def _looks_like_fixture_table(df: pd.DataFrame) -> bool:
    cols = {str(c).strip().lower() for c in df.columns}
    need_any = [
        {"wk", "date", "home", "away"},
        {"round", "date", "home", "away"},
    ]
    return any(n <= cols for n in need_any)

def _normalize_fixture_df(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {"Wk": "Wk", "Round": "Wk", "Date": "Date", "Home": "Home", "Away": "Away"}
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    df = df[[c for c in ["Wk", "Date", "Home", "Away"] if c in df.columns]].copy()
    if "Date" in df.columns:
        df = df[df["Date"].astype(str).str.lower() != "date"]
    if "Wk" in df.columns:
        df["Wk"] = pd.to_numeric(df["Wk"], errors="coerce")
    if "Date" in df.columns:
        df["Datetime"] = pd.to_datetime(df["Date"], errors="coerce")
    return df.dropna(subset=["Home", "Away"], how="any")

def _try_urls_for_season(season: str) -> list[str]:
    return [
        f"https://fbref.com/en/comps/{LEAGUE_COMP_ID}/{season}/schedule/{season}-Serie-A-Scores-and-Fixtures",
        "https://fbref.com/en/comps/11/schedule/Serie-A-Scores-and-Fixtures",
    ]

def load_fixtures(season: str) -> pd.DataFrame:
    last_err = None
    for url in _try_urls_for_season(season):
        try:
            html = _fetch_html(url)
            tables = _read_all_tables_from_html(html)
            cand = [t for t in tables if _looks_like_fixture_table(t)]
            if not cand:
                continue
            df = _normalize_fixture_df(cand[0])
            if "Datetime" in df.columns and re.match(r"^\d{4}-\d{4}$", season):
                y1, y2 = map(int, season.split("-"))
                df = df[df["Datetime"].dt.year.between(y1, y2, inclusive="both")]
            return df.sort_values(["Wk", "Datetime"], kind="mergesort").reset_index(drop=True)
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"Impossibile caricare il calendario per '{season}': {last_err}")

def save_to_excel(df: pd.DataFrame, season: str):
    wb = Workbook()
    ws = wb.active
    ws.title = "Calendario"

    row = 1
    for wk, gdf in df.groupby("Wk", dropna=True):
        if pd.isna(wk):
            continue
        # data di inizio giornata
        start_date = pd.to_datetime(gdf["Datetime"]).min()
        start_str = start_date.strftime("%d/%m/%y") if pd.notna(start_date) else "N/D"

        ws.cell(row=row, column=1, value=f"{int(wk)} ({start_str})")
        row += 1
        for _, r in gdf.iterrows():
            home = r['Home']
            away = r['Away']
            if home == 'Hellas Verona' :
                home = 'Verona'
            if away == 'Hellas Verona':
                away = 'Verona'

            ws.cell(row=row, column=1, value=f"{home}-{away}")
            row += 1
        #row += 1  # riga vuota

    out_xlsx = f"seriea_{season.replace('-','_')}_calendar.xlsx"
    wb.save(out_xlsx)
    print(f"[OK] Salvato Excel: {out_xlsx}")

def main(season: str):
    df = load_fixtures(season)
    save_to_excel(df, season)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python scarica_calendario_fbref_excel.py 2025-2026")
        sys.exit(1)
    main(sys.argv[1])
