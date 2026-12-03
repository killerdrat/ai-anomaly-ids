"""Полный пайплайн проекта: данные → модели → оценка → XAI → устойчивость.
Запуск: python run_all.py  (≈5–10 минут на CPU). Результаты: results/, figures/, models/."""
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from src import adversarial as adv
from src import evaluate as ev
from src import xai
from src.data import Preprocessor, prepare
from src.models import AutoencoderDetector, IForestDetector, PCADetector, threshold_from_normal

ROOT = Path(__file__).parent
FIG, RES, MOD = ROOT / "figures", ROOT / "results", ROOT / "models"
for d in (FIG, RES, MOD):
    d.mkdir(exist_ok=True)
FPR_TARGET = 0.05
SUMMARY = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- 1. Данные и EDA
log("1. Данные")
D = prepare(drop_ttl=True)
train_df, test_df = D["train_df"], D["test_df"]
SUMMARY["data"] = {
    "train_rows": len(train_df), "test_rows": len(test_df),
    "train_normal_unique_used": int(len(D["X_train"])),
    "features_after_encoding": len(D["features"]),
    "train_duplicates": int(train_df.duplicated().sum()),
    "test_duplicates": int(test_df.duplicated().sum()),
    "train_classes": train_df.attack_cat.value_counts().to_dict(),
    "test_classes": test_df.attack_cat.value_counts().to_dict(),
}

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, (name, df) in zip(ax, [("training-set", train_df), ("testing-set", test_df)]):
    vc = df.attack_cat.value_counts().sort_values()
    a.barh(vc.index, vc.values, color=["#2a7ab9" if i == "Normal" else "#d9622b" for i in vc.index])
    a.set(title=f"{name}: {len(df):,} записей".replace(",", " "), xlabel="Количество", xscale="log")
fig.savefig(FIG / "01_class_distribution.png")
plt.close(fig)

fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
for a, col in zip(axes.flat, ["sbytes", "dbytes", "dur", "spkts", "smean", "sttl"]):
    for lab, c, n in [(0, "#2a7ab9", "Норма"), (1, "#d9622b", "Атака")]:
        v = np.log1p(train_df.loc[train_df.label == lab, col])
        a.hist(v, bins=60, alpha=0.55, density=True, color=c, label=n)
    a.set(title=f"log1p({col})")
axes[0, 0].legend()
fig.suptitle("Распределение ключевых признаков: норма vs атаки (training-set)")
fig.tight_layout()
fig.savefig(FIG / "02_feature_distributions.png")
plt.close(fig)

num = train_df.select_dtypes("number").drop(columns=["label"])
corr = num.corrwith(train_df.label).abs().sort_values(ascending=False).head(15)
SUMMARY["data"]["top_label_correlations"] = corr.round(3).to_dict()
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.barh(corr.index[::-1], corr.values[::-1],
        color=["#c0392b" if c in ("sttl", "dttl", "ct_state_ttl") else "#2a7ab9" for c in corr.index[::-1]])
ax.set(title="|корреляция| признака с меткой атаки (красным — артефакт TTL)", xlabel="|r|")
fig.savefig(FIG / "03_label_correlation.png")
plt.close(fig)

# ---------------------------------------------------------------- 2. Подбор гиперпараметров (на val)
log("2. Подбор гиперпараметров по ROC-AUC на валидации (test не трогаем)")
grid = {
    "Isolation Forest": [dict(n_estimators=300, max_samples=s, max_features=f)
                         for s in (256, 1024, 4096) for f in (0.5, 1.0)],
    "Autoencoder": [dict(hidden=h, alpha=a) for h in [(32, 12, 32), (48, 16, 48), (24, 8, 24)]
                    for a in (1e-4, 1e-3)],
    "PCA (baseline)": [dict(variance=v) for v in (0.8, 0.9, 0.95, 0.99)],
}
cls = {"Isolation Forest": IForestDetector, "Autoencoder": AutoencoderDetector,
       "PCA (baseline)": PCADetector}
tuning, best_params = [], {}
for name, params in grid.items():
    best = (-1, None)
    for p in params:
        auc = roc_auc_score(D["y_val"], cls[name](**p).fit(D["X_train"]).score(D["X_val"]))
        tuning.append({"model": name, **{k: str(v) for k, v in p.items()}, "val_roc_auc": round(auc, 4)})
        best = max(best, (auc, p), key=lambda t: t[0])
    best_params[name] = best[1]
    log(f"   {name}: {best[1]}  val AUC={best[0]:.4f}")
pd.DataFrame(tuning).to_csv(RES / "tuning.csv", index=False)
SUMMARY["best_params"] = {k: {a: str(b) for a, b in v.items()} for k, v in best_params.items()}

# ---------------------------------------------------------------- 3. Обучение и оценка на test
log("3. Финальные модели и оценка на testing-set")
models, test_scores, rows, cat_tables = {}, {}, [], {}
for name in ["PCA (baseline)", "Isolation Forest", "Autoencoder"]:
    m = cls[name](**best_params[name])
    t0 = time.time()
    m.fit(D["X_train"])
    fit_t = time.time() - t0
    thr = threshold_from_normal(m.score(D["X_val_norm"]), FPR_TARGET)
    t0 = time.time()
    s = m.score(D["X_test"])
    lat = (time.time() - t0) / len(s) * 1e6
    met = ev.metrics(D["y_test"], s, thr)
    met.update(model=name, fit_sec=round(fit_t, 1), us_per_flow=round(lat, 1))
    rows.append(met)
    models[name], test_scores[name] = m, s
    cat_tables[name] = ev.recall_by_category(D["cat_test"], s, thr)
    ev.plot_confusion(met, name, FIG / f"05_cm_{name.split()[0].lower()}.png")
    ev.plot_score_hist(s, D["y_test"], name, thr, FIG / f"06_scores_{name.split()[0].lower()}.png")
    joblib.dump({"model": m, "threshold": thr}, MOD / f"{name.split()[0].lower()}.joblib")
joblib.dump(D["pre"], MOD / "preprocessor.joblib")

res = pd.DataFrame(rows).set_index("model")
res.round(4).to_csv(RES / "test_metrics.csv")
SUMMARY["test_metrics"] = res.round(4).to_dict(orient="index")
log("\n" + res[["roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1", "fpr"]].round(3).to_string())
ev.plot_roc_pr(test_scores, D["y_test"], FIG / "04_roc_pr.png")
ev.plot_category_recall(cat_tables, FIG / "07_detection_by_category.png")
pd.concat(cat_tables, axis=1).round(3).to_csv(RES / "detection_by_category.csv")
SUMMARY["detection_by_category"] = {k: v["detection_rate"].round(3).to_dict() for k, v in cat_tables.items()}

# Разные бюджеты ложных тревог — компромисс для SOC
budget = []
for name, m in models.items():
    sv = m.score(D["X_val_norm"])
    for f in (0.01, 0.02, 0.05, 0.10):
        met = ev.metrics(D["y_test"], test_scores[name], threshold_from_normal(sv, f))
        budget.append({"model": name, "target_fpr": f, "test_fpr": met["fpr"], "recall": met["recall"],
                       "precision": met["precision"], "f1": met["f1"]})
pd.DataFrame(budget).round(4).to_csv(RES / "fpr_budget.csv", index=False)
SUMMARY["fpr_budget"] = pd.DataFrame(budget).round(4).to_dict(orient="records")

# Ablation: с признаками TTL (артефакт датасета)
log("   Ablation с TTL-признаками")
D_ttl = prepare(drop_ttl=False)
abl = {}
for name in ["Isolation Forest", "Autoencoder"]:
    m = cls[name](**best_params[name]).fit(D_ttl["X_train"])
    thr = threshold_from_normal(m.score(D_ttl["X_val_norm"]), FPR_TARGET)
    abl[name] = {k: round(v, 4) for k, v in ev.metrics(D_ttl["y_test"], m.score(D_ttl["X_test"]), thr).items()
                 if k in ("roc_auc", "pr_auc", "precision", "recall", "f1", "fpr")}
SUMMARY["ablation_with_ttl"] = abl
del D_ttl

# ---------------------------------------------------------------- 4. Анализ ошибок
log("4. Анализ ошибок")
ae, s_ae = models["Autoencoder"], test_scores["Autoencoder"]
thr_ae = SUMMARY["test_metrics"]["Autoencoder"]["threshold"]
pred = s_ae >= thr_ae
fn_mask, fp_mask = (D["y_test"] == 1) & ~pred, (D["y_test"] == 0) & pred
err = {
    "false_negatives_by_category": pd.Series(D["cat_test"][fn_mask]).value_counts().to_dict(),
    "false_positives_by_service": test_df.loc[fp_mask, "service"].value_counts().head(6).to_dict(),
    "false_positives_by_proto": test_df.loc[fp_mask, "proto"].value_counts().head(6).to_dict(),
    "missed_median_sbytes": float(test_df.loc[fn_mask, "sbytes"].median()),
    "detected_median_sbytes": float(test_df.loc[(D["y_test"] == 1) & pred, "sbytes"].median()),
    "normal_median_sbytes": float(test_df.loc[D["y_test"] == 0, "sbytes"].median()),
}
# Сколько пропущенных атак — точные копии нормальных записей по признакам (неразличимы в принципе)
feat_cols = [c for c in test_df.columns if c not in ("attack_cat", "label")]
normal_keys = set(map(tuple, train_df.loc[train_df.label == 0, feat_cols].astype(str).values))
missed = test_df.loc[fn_mask, feat_cols].astype(str).values
err["missed_identical_to_some_normal"] = int(sum(tuple(r) in normal_keys for r in missed))
# Дубликаты: метрики на дедуплицированном test
dd = ~test_df.duplicated().values
err["dedup_test_metrics_autoencoder"] = {k: round(v, 4) for k, v in
                                         ev.metrics(D["y_test"][dd], s_ae[dd], thr_ae).items()
                                         if k in ("roc_auc", "precision", "recall", "f1", "fpr")}
SUMMARY["error_analysis"] = err

# Сдвиг распределения нормы между training и testing set
SUMMARY["normal_shift"] = {
    "val_normal_fpr_target": FPR_TARGET,
    "test_normal_fpr": {n: round(SUMMARY["test_metrics"][n]["fpr"], 4) for n in models},
}

# ---------------------------------------------------------------- 5. Объяснимость
log("5. SHAP")
rng = np.random.default_rng(0)
idx = np.concatenate([rng.choice(np.where(D["y_test"] == 0)[0], 300, replace=False),
                      rng.choice(np.where(D["y_test"] == 1)[0], 300, replace=False)])
Xe = D["X_test"][idx]
feats = D["features"]
sv_if = xai.shap_iforest(models["Isolation Forest"], D["X_train"], Xe)
xai.plot_shap(sv_if, Xe, feats, "SHAP: Isolation Forest", FIG / "08_shap_iforest.png")
log("   KernelSHAP для автоэнкодера (несколько минут)")
idx_k = np.concatenate([idx[:100], idx[300:400]])
sv_ae = xai.shap_autoencoder(ae, D["X_train"], D["X_test"][idx_k])
xai.plot_shap(sv_ae, D["X_test"][idx_k], feats, "SHAP: Autoencoder", FIG / "09_shap_autoencoder.png")
heat = xai.category_error_heatmap(ae, D["X_test"], D["cat_test"], feats, FIG / "10_ae_error_heatmap.png")
imp = pd.DataFrame({"iforest_shap": xai.global_importance(sv_if, feats),
                    "autoencoder_shap": xai.global_importance(sv_ae, feats)})
imp.sort_values("autoencoder_shap", ascending=False).round(5).to_csv(RES / "feature_importance.csv")
SUMMARY["top_features"] = {
    "iforest": xai.global_importance(sv_if, feats).head(10).round(4).to_dict(),
    "autoencoder": xai.global_importance(sv_ae, feats).head(10).round(4).to_dict(),
}
# Примеры локальных объяснений
examples = []
for cat in ["DoS", "Exploits", "Reconnaissance", "Fuzzers", "Generic"]:
    cand = np.where((D["cat_test"] == cat) & pred & dd)[0]
    if len(cand):
        i = int(np.random.default_rng(7).choice(cand))
        examples.append({"category": cat, "score": round(float(s_ae[i]), 3),
                         "top_features": [(f, round(v, 2), round(sh, 3))
                                          for f, v, sh in xai.explain_alert(ae, D["X_test"][i], feats)]})
SUMMARY["alert_explanations"] = examples

# ---------------------------------------------------------------- 6. Устойчивость
log("6. Adversarial: мимикрия, шум, загрязнение")
pre = D["pre"]
normal_tr = D["train_normal_df"]
att = test_df[test_df.label == 1].sample(8000, random_state=1)
evasion = []
for eps in np.linspace(0, 1, 6):
    Xa = pre.transform(adv.mimicry(att, normal_tr, eps))
    for name, m in models.items():
        thr = SUMMARY["test_metrics"][name]["threshold"]
        evasion.append({"model": name, "eps": round(eps, 2), "detection_rate": float((m.score(Xa) >= thr).mean())})
ev_df = pd.DataFrame(evasion)
ev_df.to_csv(RES / "adversarial_evasion.csv", index=False)
SUMMARY["adversarial_evasion"] = ev_df.pivot(index="eps", columns="model", values="detection_rate").round(3).to_dict()

# Сильный black-box атакующий: подбирает маскировку, опрашивая детектор
log("   black-box evasion")
att_bb = att[~att.duplicated()].sample(2000, random_state=3)
blackbox = {}
for name, m in models.items():
    thr = SUMMARY["test_metrics"][name]["threshold"]
    before = m.score(pre.transform(att_bb)) >= thr
    blackbox[name] = {"detected_before": round(float(before.mean()), 3)}
    for level, feats_ctrl in [("shaping", adv.CONTROLLABLE), ("low_and_slow", adv.LOW_AND_SLOW)]:
        best = adv.blackbox_evasion(att_bb, normal_tr, lambda df, m=m: m.score(pre.transform(df)),
                                    features=feats_ctrl)
        after = best >= thr
        blackbox[name][f"detected_after_{level}"] = round(float(after.mean()), 3)
        blackbox[name][f"evaded_share_{level}"] = round(float((before & ~after).sum() / max(before.sum(), 1)), 3)
        blackbox[name][f"by_category_{level}"] = (pd.Series(after, index=att_bb.attack_cat.values)
                                                  .groupby(level=0).mean().round(3).to_dict())
SUMMARY["blackbox_evasion"] = blackbox
log(f"   {blackbox}")

# Какие категории лучше всего маскируются (eps=1)
Xa1 = pre.transform(adv.mimicry(att, normal_tr, 1.0))
by_cat = pd.DataFrame({"cat": att.attack_cat.values,
                       "before": models["Autoencoder"].score(pre.transform(att)) >= thr_ae,
                       "after": models["Autoencoder"].score(Xa1) >= thr_ae}).groupby("cat").mean()
SUMMARY["evasion_by_category_autoencoder"] = by_cat.round(3).to_dict()

noise_rows = []
sub = test_df.sample(20000, random_state=2)
for lvl in (0.0, 0.05, 0.1, 0.2, 0.3):
    Xn = pre.transform(adv.noise(sub, lvl))
    for name, m in models.items():
        sc = m.score(Xn)
        met = ev.metrics(sub.label.values, sc, SUMMARY["test_metrics"][name]["threshold"])
        noise_rows.append({"model": name, "noise": lvl, "roc_auc": met["roc_auc"], "f1": met["f1"], "fpr": met["fpr"]})
SUMMARY["noise"] = pd.DataFrame(noise_rows).round(4).to_dict(orient="records")

cont_rows = []
attacks_tr = train_df[train_df.label == 1]
for frac in (0.0, 0.01, 0.05, 0.10, 0.20, 0.30):
    tr = adv.contaminate(normal_tr, attacks_tr, frac)
    p = Preprocessor(drop_ttl=True).fit(tr)
    Xt = p.transform(test_df)
    for name in ["Isolation Forest", "Autoencoder"]:
        sc = cls[name](**best_params[name]).fit(p.transform(tr)).score(Xt)
        cont_rows.append({"model": name, "contamination": frac, "roc_auc": roc_auc_score(D["y_test"], sc)})
    log(f"   contamination {frac:.0%} done")
cont = pd.DataFrame(cont_rows)
SUMMARY["contamination"] = cont.round(4).to_dict(orient="records")

fig, ax = plt.subplots(1, 4, figsize=(19, 4.2))
names = list(models)
bx = np.arange(len(names))
w = 0.27
ax[3].bar(bx - w, [blackbox[n]["detected_before"] for n in names], w, label="без атаки", color="#8c8c8c")
ax[3].bar(bx, [blackbox[n]["detected_after_shaping"] for n in names], w, label="подгонка пакетов", color="#5b9bd5")
ax[3].bar(bx + w, [blackbox[n]["detected_after_low_and_slow"] for n in names], w, label="+ low-and-slow",
          color="#c0392b")
ax[3].legend(fontsize=8)
ax[3].set_xticks(bx, [n.replace(" (baseline)", "") for n in names])
ax[3].set(title="Black-box evasion (30 запросов к модели)", ylabel="Доля обнаруженных атак", ylim=(0, 1))
for name in models:
    c = ev.COLORS[name]
    e = ev_df[ev_df.model == name]
    ax[0].plot(e.eps, e.detection_rate, "o-", color=c, label=name)
    n = pd.DataFrame(noise_rows)
    n = n[n.model == name]
    ax[1].plot(n.noise * 100, n.roc_auc, "o-", color=c, label=name)
    k = cont[cont.model == name]
    if len(k):
        ax[2].plot(k.contamination * 100, k.roc_auc, "o-", color=c, label=name)
ax[0].set(title="Наивная мимикрия (медиана нормы)", xlabel="Сила маскировки ε (0 — исходная атака)",
          ylabel="Доля обнаруженных атак", ylim=(0, 1))
ax[1].set(title="Шум измерений", xlabel="Шум, ±%", ylabel="ROC-AUC")
ax[2].set(title="Загрязнение обучающих данных атаками", xlabel="Доля атак в «нормальном» обучении, %",
          ylabel="ROC-AUC")
for a in ax:
    a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "11_robustness.png")
plt.close(fig)

# ---------------------------------------------------------------- 7. Оценка нагрузки на SOC
flows_per_day = 1_000_000
SUMMARY["soc_load"] = {
    n: {"false_alerts_per_day_per_1M_flows_at_test_fpr": int(SUMMARY["test_metrics"][n]["fpr"] * flows_per_day),
        "us_per_flow": SUMMARY["test_metrics"][n]["us_per_flow"]} for n in models}

with open(RES / "summary.json", "w", encoding="utf-8") as f:
    json.dump(SUMMARY, f, ensure_ascii=False, indent=2, default=float)
log("Готово: results/summary.json, figures/*.png, models/*.joblib")
