"""Собирает notebooks/project.ipynb (пошаговый разбор проекта) из кода src/.
Тяжёлые эксперименты (подбор, SHAP, adversarial) берутся из results/ после run_all.py."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip()))


md("""
# Обнаружение аномалий в сетевом трафике без меток атак (UNSW-NB15)

Курс «Основы ИИ в кибербезопасности», тема 6.
Цепочка: **датасет → предобработка → модель → обнаружение → оценка → визуализация → отчёт**.

Постановка: детектор обучается **только на нормальном трафике** и должен находить любые отклонения,
включая атаки, которых он никогда не видел. Метки атак используются только для оценки качества.
""")
code("""
import sys, json
sys.path.insert(0, '..')
import numpy as np, pandas as pd
from IPython.display import Image, display
from src.data import load_raw, clean, prepare, LEAKY_TTL
from src.models import PCADetector, IForestDetector, AutoencoderDetector, threshold_from_normal
from src import evaluate as ev
pd.set_option('display.precision', 3)
S = json.load(open('../results/summary.json', encoding='utf-8'))
""")
md("## 1. Данные и EDA")
code("""
train_raw, test_raw = load_raw()
print('training-set:', train_raw.shape, ' testing-set:', test_raw.shape)
train_raw.head()
""")
code("""
pd.DataFrame({'training-set': train_raw.attack_cat.value_counts(),
              'testing-set': test_raw.attack_cat.value_counts()})
""")
code("""
print('Пропусков:', train_raw.isna().sum().sum())
print('Дубликатов (без id) в training-set:', train_raw.drop(columns='id').duplicated().sum())
print('Дубликатов среди атак:', train_raw[train_raw.label==1].drop(columns='id').duplicated().sum())
""")
code("for f in ['01_class_distribution', '02_feature_distributions', '03_label_correlation']: display(Image(f'../figures/{f}.png'))")
md("""
**Вывод EDA.** Классы несбалансированы (Worms — 130 записей), около 39% строк — дубликаты (в основном атаки Generic/Exploits).
Признаки `sttl`, `dttl`, `ct_state_ttl` почти идеально разделяют классы — это артефакт стенда
(атакующие машины имели TTL 254), а не свойство атак. В основной модели они исключены.
""")
md("## 2. Предобработка")
code("""
D = prepare(drop_ttl=True)
print('Обучение (только норма, без дубликатов):', D['X_train'].shape)
print('Валидация:', D['X_val'].shape, ' Тест:', D['X_test'].shape)
print('Признаков после кодирования:', len(D['features']))
""")
md("""
Шаги: удаление `id` и TTL-признаков → `log1p` для объёмных признаков → one-hot для `proto/service/state`
(редкие протоколы → `other`) → `StandardScaler`, обученный **только на нормальном трафике** (без утечки из теста).
""")
md("## 3. Модели: baseline (PCA) vs Isolation Forest vs Автоэнкодер")
code("pd.read_csv('../results/tuning.csv').sort_values('val_roc_auc', ascending=False).groupby('model').head(3)")
code("""
models = {'PCA (baseline)': PCADetector(**{'variance': 0.95}),
          'Isolation Forest': IForestDetector(n_estimators=300, max_samples=4096, max_features=0.5),
          'Autoencoder': AutoencoderDetector(hidden=(48, 16, 48), alpha=1e-3)}
rows = []
for name, m in models.items():
    m.fit(D['X_train'])
    thr = threshold_from_normal(m.score(D['X_val_norm']), 0.05)   # порог без меток атак
    rows.append({'model': name, **ev.metrics(D['y_test'], m.score(D['X_test']), thr)})
pd.DataFrame(rows).set_index('model')[['roc_auc','pr_auc','accuracy','precision','recall','f1','fpr']]
""")
code("for f in ['04_roc_pr', '05_cm_autoencoder', '06_scores_autoencoder', '07_detection_by_category']: display(Image(f'../figures/{f}.png'))")
md("## 4. Компромисс «ложные тревоги ↔ обнаружение»")
code("pd.DataFrame(S['fpr_budget']).pivot(index='target_fpr', columns='model', values=['test_fpr','recall'])")
md("## 5. Анализ ошибок")
code("S['error_analysis']")
code("pd.DataFrame(S['ablation_with_ttl']).T")
md("## 6. Объяснимость (SHAP)")
code("for f in ['08_shap_iforest', '09_shap_autoencoder', '10_ae_error_heatmap']: display(Image(f'../figures/{f}.png'))")
code("pd.DataFrame(S['alert_explanations'])")
md("## 7. Устойчивость: adversarial-симуляция")
code("display(Image('../figures/11_robustness.png'))")
code("pd.DataFrame({k: {a: b for a, b in v.items() if not a.startswith('by_category')} for k, v in S['blackbox_evasion'].items()}).T")
code("pd.DataFrame(S['contamination']).pivot(index='contamination', columns='model', values='roc_auc')")
md("## 8. Применимость в SOC — см. report/report.md")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, Path(__file__).parent / "project.ipynb")
print("ok")
