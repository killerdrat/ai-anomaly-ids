"""Загрузка, очистка и предобработка UNSW-NB15.

Ключевая идея темы 6: детектор обучается только на нормальном трафике.
Метки атак используются исключительно для оценки (и для фильтра "Normal"
при обучении — эквивалент "чистого" периода наблюдения в реальной сети).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

CATEGORICAL = ["proto", "service", "state"]
# Признаки TTL — известный артефакт стенда UNSW-NB15: у атакующих хостов
# sttl почти всегда 254, у нормальных — 31. В реальной сети это не так,
# поэтому основная модель обучается без них (см. отчёт, раздел "Ограничения").
LEAKY_TTL = ["sttl", "dttl", "ct_state_ttl"]
# Сильно скошенные объёмные признаки — логарифмируем.
LOG_FEATURES = [
    "dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sload", "dload",
    "sloss", "dloss", "sinpkt", "dinpkt", "sjit", "djit", "stcpb", "dtcpb",
    "tcprtt", "synack", "ackdat", "smean", "dmean", "trans_depth",
    "response_body_len",
]
TOP_PROTO = ["tcp", "udp", "unas", "arp", "ospf", "sctp"]


MIRROR = "https://huggingface.co/datasets/Mireu-Lab/UNSW-NB15/resolve/main/"
# В зеркале имена перепутаны: test.csv = официальный training-set (175 341 строк)
FILES = {"UNSW_NB15_training-set.csv": "test.csv", "UNSW_NB15_testing-set.csv": "train.csv"}


def download():
    import urllib.request
    RAW.mkdir(parents=True, exist_ok=True)
    for local, remote in FILES.items():
        if not (RAW / local).exists():
            print(f"Скачиваю {local} …")
            urllib.request.urlretrieve(MIRROR + remote, RAW / local)


def load_raw():
    """Официальное разбиение: training-set (175 341) и testing-set (82 332)."""
    download()
    train = pd.read_csv(RAW / "UNSW_NB15_training-set.csv", encoding="utf-8-sig")
    test = pd.read_csv(RAW / "UNSW_NB15_testing-set.csv", encoding="utf-8-sig")
    return train, test


def clean(df):
    df = df.drop(columns=["id"]).copy()
    df["service"] = df["service"].replace("-", "none")
    df["proto"] = df["proto"].where(df["proto"].isin(TOP_PROTO), "other")
    df["state"] = df["state"].where(df["state"].isin(["FIN", "INT", "CON", "REQ", "RST"]), "other")
    return df


class Preprocessor:
    """log1p + one-hot + StandardScaler. Обучается только на нормальном трафике."""

    def __init__(self, drop_ttl=True):
        self.drop_ttl = drop_ttl

    def _encode(self, df):
        X = df.drop(columns=["attack_cat", "label"])
        if self.drop_ttl:
            X = X.drop(columns=LEAKY_TTL)
        X[LOG_FEATURES] = np.log1p(X[LOG_FEATURES].clip(lower=0))
        X = pd.get_dummies(X, columns=CATEGORICAL, dtype=float)
        return X

    def fit(self, df):
        X = self._encode(df)
        self.columns_ = list(X.columns)
        self.scaler_ = StandardScaler().fit(X.values)
        # Защита от признаков с нулевой дисперсией у нормального трафика
        self.scaler_.scale_[self.scaler_.scale_ < 1e-6] = 1.0
        return self

    def transform(self, df):
        X = self._encode(df).reindex(columns=self.columns_, fill_value=0.0)
        Z = self.scaler_.transform(X.values)
        # Ограничиваем экстремальные z-оценки, чтобы один признак не доминировал
        return np.clip(Z, -10, 10)


def prepare(drop_ttl=True, seed=42):
    """Возвращает словарь с выборками и обученным препроцессором.

    train_normal — нормальный трафик из training-set без дубликатов (для обучения);
    val          — отложенные 20% нормального + все атаки training-set
                   (для выбора порога/гиперпараметров; порог берётся только по нормальным);
    test         — официальный testing-set, не используется до финальной оценки.
    """
    train_raw, test_raw = load_raw()
    train, test = clean(train_raw), clean(test_raw)

    normal = train[train.label == 0].drop_duplicates()
    attacks = train[train.label == 1]
    tr_norm, val_norm = train_test_split(normal, test_size=0.2, random_state=seed)
    val = pd.concat([val_norm, attacks.sample(n=min(len(attacks), 4 * len(val_norm)), random_state=seed)])

    pre = Preprocessor(drop_ttl=drop_ttl).fit(tr_norm)
    return {
        "pre": pre,
        "X_train": pre.transform(tr_norm),
        "X_val": pre.transform(val), "y_val": val.label.values, "cat_val": val.attack_cat.values,
        "X_val_norm": pre.transform(val_norm),
        "X_test": pre.transform(test), "y_test": test.label.values, "cat_test": test.attack_cat.values,
        "test_df": test, "train_df": train, "train_normal_df": tr_norm, "val_df": val,
        "features": pre.columns_,
    }
