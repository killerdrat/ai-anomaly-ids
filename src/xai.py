"""Объяснимость: SHAP для Isolation Forest и автоэнкодера, вклад признаков в ошибку реконструкции."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


def shap_iforest(model, X_bg, X_explain):
    explainer = shap.TreeExplainer(model.model_, data=None)
    # score_samples инвертирован: минус, чтобы положительный вклад = "аномальнее"
    return -explainer.shap_values(X_explain)


def shap_autoencoder(model, X_bg, X_explain, nsamples=300, seed=0):
    rng = np.random.default_rng(seed)
    bg = shap.kmeans(X_bg[rng.choice(len(X_bg), 2000, replace=False)], 20)
    explainer = shap.KernelExplainer(model.score, bg)
    return explainer.shap_values(X_explain, nsamples=nsamples, silent=True)


def plot_shap(values, X, features, title, path, max_display=15):
    plt.figure()
    shap.summary_plot(values, X, feature_names=features, max_display=max_display, show=False,
                      plot_size=(8, 5.5))
    plt.title(title)
    plt.savefig(path, bbox_inches="tight", dpi=120)
    plt.close()


def global_importance(values, features):
    return pd.Series(np.abs(values).mean(axis=0), index=features).sort_values(ascending=False)


def category_error_heatmap(model, X, cats, features, path, top=15):
    """Средняя ошибка реконструкции автоэнкодера по признакам для каждой категории трафика:
    показывает, ЧЕМ каждая атака отличается от нормы."""
    err = pd.DataFrame(model.feature_errors(X), columns=features)
    err["cat"] = cats
    table = err.groupby("cat").mean()
    cols = table.drop(index="Normal").max().sort_values(ascending=False).index[:top]
    table = np.log10(table[cols] + 1e-3)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    im = ax.imshow(table.values, aspect="auto", cmap="magma")
    ax.grid(False)
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(table)), table.index)
    fig.colorbar(im, label="log10 средней ошибки реконструкции")
    ax.set_title("Автоэнкодер: какие признаки «не похожи на норму» у каждой категории")
    fig.savefig(path, bbox_inches="tight", dpi=120)
    plt.close(fig)
    return table


def explain_alert(model, x_row, features, top=5):
    """Локальное объяснение одного алерта для аналитика SOC (по ошибке реконструкции)."""
    e = model.feature_errors(x_row.reshape(1, -1))[0]
    share = e / e.sum()
    idx = np.argsort(-e)[:top]
    return [(features[i], float(x_row[i]), float(share[i])) for i in idx]
