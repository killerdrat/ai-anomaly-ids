"""Живое демо: имитация потока сетевых соединений через детектор, как это видел бы аналитик SOC.

    python demo.py                    # 40 случайных соединений из testing-set
    python demo.py --n 100 --delay 0  # без пауз
    python demo.py --csv my_flows.csv # свои записи в формате UNSW-NB15

Перед запуском: python run_all.py (обучает и сохраняет модели в models/).
"""
import argparse
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from src.data import clean, load_raw
from src.xai import explain_alert

os.system("")  # включает ANSI-цвета в консоли Windows
RED, YEL, GRN, DIM, RST = "\033[91m", "\033[93m", "\033[92m", "\033[2m", "\033[0m"


def risk_level(score, thr):
    r = score / thr
    if r >= 3:
        return f"{RED}КРИТИЧНО{RST}", 3
    if r >= 1:
        return f"{YEL}ПОДОЗРИТЕЛЬНО{RST}", 2
    return f"{GRN}норма{RST}", 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--delay", type=float, default=0.15)
    ap.add_argument("--csv", type=str, default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    models = Path(__file__).parent / "models"
    pre = joblib.load(models / "preprocessor.joblib")
    bundle = joblib.load(models / "autoencoder.joblib")
    ae, thr = bundle["model"], bundle["threshold"]

    if args.csv:
        flows = clean(pd.read_csv(args.csv, encoding="utf-8-sig").assign(
            **{c: 0 for c in ("id",)}))
        for c in ("attack_cat", "label"):
            if c not in flows:
                flows[c] = "?" if c == "attack_cat" else -1
    else:
        _, test = load_raw()
        flows = clean(test).sample(args.n, random_state=args.seed)

    X = pre.transform(flows)
    scores = ae.score(X)
    print(f"\nДетектор аномалий (автоэнкодер), порог = {thr:.3f}. Обработка {len(flows)} соединений…\n")
    print(f"{'#':>3}  {'proto':<5} {'service':<8} {'bytes→':>8} {'←bytes':>8}  {'оценка':>7}  {'вердикт':<24} истина")
    stats = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for i, (row, x, s) in enumerate(zip(flows.itertuples(), X, scores), 1):
        verdict, lvl = risk_level(s, thr)
        truth = row.attack_cat if row.label != -1 else "?"
        print(f"{i:>3}  {row.proto:<5} {row.service:<8} {int(row.sbytes):>8} {int(row.dbytes):>8}  "
              f"{s:>7.3f}  {verdict:<33} {DIM}{truth}{RST}")
        if lvl:
            why = ", ".join(f"{f} ({sh:.0%})" for f, _, sh in explain_alert(ae, x, pre.columns_, top=3))
            print(f"     {DIM}└ почему: {why}{RST}")
        if row.label in (0, 1):
            key = ("tp" if lvl else "fn") if row.label == 1 else ("fp" if lvl else "tn")
            stats[key] += 1
        time.sleep(args.delay)

    if sum(stats.values()):
        print(f"\nИтог: атак поймано {stats['tp']}/{stats['tp'] + stats['fn']}, "
              f"ложных тревог {stats['fp']}/{stats['fp'] + stats['tn']} нормальных соединений.")


if __name__ == "__main__":
    main()
