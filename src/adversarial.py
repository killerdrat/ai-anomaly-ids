"""Безопасная симуляция атак на детектор — только преобразования записей датасета,
никакого воздействия на реальные системы.

1. Evasion (мимикрия): атакующий подгоняет признаки, которые он контролирует
   (объём, число пакетов, длительность, темп отправки), под медиану нормального трафика.
2. Шум: случайные искажения измерений (±k %) — проверка стабильности.
3. Poisoning / загрязнение: в "нормальные" обучающие данные попадает доля атак
   (реалистично, когда в сети уже есть незамеченный злоумышленник).
"""
import numpy as np
import pandas as pd

# Признаки, на которые атакующий влияет со своей стороны соединения
CONTROLLABLE = ["sbytes", "spkts", "dur", "smean", "sinpkt", "sjit"]
# "Low-and-slow": растягивая атаку во времени, атакующий занижает счётчики соединений
# за последние 100 записей (ct_*), т.е. контекст, в котором видна массовость атаки
LOW_AND_SLOW = CONTROLLABLE + ["ct_srv_src", "ct_src_ltm", "ct_src_dport_ltm", "ct_dst_ltm",
                               "ct_dst_src_ltm", "ct_srv_dst", "ct_dst_sport_ltm"]


def _recompute_derived(df):
    dur = df["dur"].clip(lower=1e-6)
    df["smean"] = (df["sbytes"] / df["spkts"].clip(lower=1)).round()
    df["sload"] = df["sbytes"] * 8 / dur
    df["rate"] = (df["spkts"] + df["dpkts"] - 1).clip(lower=0) / dur
    return df


def mimicry(attacks, normal, eps):
    """Сдвигает контролируемые признаки атак к медиане нормы того же сервиса.
    eps=0 — исходная атака, eps=1 — признаки полностью "как у нормы".
    Сдвиг идёт в лог-пространстве (мультипликативно), как изменялся бы реальный трафик."""
    adv = attacks.copy()
    med_all = normal[CONTROLLABLE].median()
    med_srv = normal.groupby("service")[CONTROLLABLE].median()
    target = med_srv.reindex(adv["service"]).fillna(med_all).set_index(adv.index)
    for c in CONTROLLABLE:
        a = np.log1p(adv[c].astype(float))
        b = np.log1p(target[c].astype(float))
        adv[c] = np.expm1((1 - eps) * a + eps * b)
    adv["spkts"] = adv["spkts"].round().clip(lower=1)
    adv["sbytes"] = adv["sbytes"].round().clip(lower=0)
    return _recompute_derived(adv)


def blackbox_evasion(attacks, normal, score_fn, features=CONTROLLABLE, k_donors=10,
                     eps_grid=(0.5, 0.75, 1.0), seed=0):
    """Сильный атакующий (black-box): может многократно "спрашивать" детектор
    (k_donors * len(eps_grid) запросов на запись) и выбирает маскировку с минимальной оценкой.
    Контролируемые признаки (features) берутся у реальной нормальной записи того же сервиса (донора),
    поэтому они согласованы между собой. Возвращает минимальную достигнутую оценку."""
    rng = np.random.default_rng(seed)
    by_srv = {s: g[features].values for s, g in normal.groupby("service")}
    all_norm = normal[features].values
    best = score_fn(attacks)  # атакующий может и не менять запись
    base = attacks[features].astype(float).values
    for _ in range(k_donors):
        donors = np.stack([
            (pool := by_srv.get(s, all_norm))[rng.integers(len(pool))] for s in attacks["service"].values
        ]).astype(float)
        for eps in eps_grid:
            cand = attacks.copy()
            cand[features] = np.expm1((1 - eps) * np.log1p(base) + eps * np.log1p(donors))
            cand["spkts"] = cand["spkts"].round().clip(lower=1)
            cand["sbytes"] = cand["sbytes"].round().clip(lower=0)
            best = np.minimum(best, score_fn(_recompute_derived(cand)))
    return best


def noise(df, level, seed=0):
    """Мультипликативный шум ±level на всех непрерывных признаках."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    num = out.select_dtypes("number").columns.drop(["label"])
    num = [c for c in num if out[c].nunique() > 20]
    out[num] = out[num] * rng.uniform(1 - level, 1 + level, size=(len(out), len(num)))
    return out


def contaminate(normal, attacks, frac, seed=0):
    """Обучающая выборка, в которой frac записей — незамеченные атаки."""
    n_att = int(len(normal) * frac / (1 - frac))
    return pd.concat([normal, attacks.sample(n=n_att, random_state=seed)]).sample(frac=1, random_state=seed)
