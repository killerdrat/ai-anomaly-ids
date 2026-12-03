"""Презентация на 10 минут (12 слайдов) → report/presentation.pptx"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Cm, Pt

HERE = Path(__file__).parent
FIG = HERE.parent / "figures"
NAVY, ORANGE, GREY = RGBColor(0x1F, 0x3A, 0x5F), RGBColor(0xD9, 0x62, 0x2B), RGBColor(0x55, 0x55, 0x55)

prs = Presentation()
prs.slide_width, prs.slide_height = Cm(33.867), Cm(19.05)
BLANK = prs.slide_layouts[6]


def slide(title, notes=""):
    s = prs.slides.add_slide(BLANK)
    tb = s.shapes.add_textbox(Cm(1.5), Cm(0.8), Cm(31), Cm(2)).text_frame
    tb.text = title
    tb.paragraphs[0].runs[0].font.size = Pt(30)
    tb.paragraphs[0].runs[0].font.bold = True
    tb.paragraphs[0].runs[0].font.color.rgb = NAVY
    bar = s.shapes.add_shape(1, Cm(1.5), Cm(2.8), Cm(3), Cm(0.15))
    bar.fill.solid(); bar.fill.fore_color.rgb = ORANGE; bar.line.fill.background()
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def bullets(s, items, x=1.5, y=3.5, w=31, size=20):
    tf = s.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(14)).text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        sub = it.startswith("  ")
        p.text = ("– " if sub else "• ") + it.strip()
        p.level = 1 if sub else 0
        p.space_after = Pt(8)
        for r in p.runs:
            r.font.size = Pt(size - 3 if sub else size)
            r.font.color.rgb = GREY if sub else RGBColor(0x22, 0x22, 0x22)


def img(s, name, x, y, w=None, h=None):
    s.shapes.add_picture(str(FIG / name), Cm(x), Cm(y),
                         width=Cm(w) if w else None, height=Cm(h) if h else None)


def table(s, rows, x, y, w, size=16, highlight=None):
    t = s.shapes.add_table(len(rows), len(rows[0]), Cm(x), Cm(y), Cm(w), Cm(1.1 * len(rows))).table
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.text = str(v)
            for p in c.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(size)
                    r.font.bold = i == 0 or i == highlight


# 1
s = prs.slides.add_slide(BLANK)
tf = s.shapes.add_textbox(Cm(2), Cm(5.5), Cm(30), Cm(6)).text_frame
tf.word_wrap = True
tf.text = "Обнаружение аномалий в сетевом трафике без меток атак"
tf.paragraphs[0].runs[0].font.size = Pt(40); tf.paragraphs[0].runs[0].font.bold = True
tf.paragraphs[0].runs[0].font.color.rgb = NAVY
for t, sz in [("PCA vs Isolation Forest vs Автоэнкодер на UNSW-NB15", 24),
              ("Основы ИИ в кибербезопасности · Тема 6 · Suleimenov Adilet, SIS-2406NS", 18)]:
    p = tf.add_paragraph(); p.text = t; p.runs[0].font.size = Pt(sz); p.runs[0].font.color.rgb = GREY
s.notes_slide.notes_text_frame.text = "Представиться. Тема 6: детектор, который учится только на нормальном трафике."

# 2
s = slide("Проблема", "Сигнатуры ловят известное. Нам нужно ловить отклонения. Обучаем без меток атак — как в реальной сети.")
bullets(s, ["Сигнатурные IDS (Snort, Suricata) видят только известные атаки",
            "Размеченных атак в реальной сети почти нет, а «чистый» период трафика есть",
            "Идея: модель изучает норму → всё непохожее = подозрительно",
            "Вопросы:",
            "  Какой подход лучше: PCA, Isolation Forest или автоэнкодер?",
            "  Что модель ловит и пропускает — и почему?",
            "  Можно ли её обмануть? Можно ли применить в SOC?"])

# 3
s = slide("Данные: UNSW-NB15", "Подчеркнуть два артефакта: TTL и дубликаты — это показывает зрелость анализа.")
bullets(s, ["257 тыс. соединений, 42 признака потока, 9 типов атак",
            "Обучение — только 41 512 нормальных соединений",
            "Найдены артефакты датасета:",
            "  sttl: у атак 254, у нормы 31 → утечка, признаки TTL удалены",
            "  32–39% дубликатов (в основном атаки) → завышают метрики",
            "Предобработка: log1p, one-hot, StandardScaler только на норме"], w=14.5, size=18)
img(s, "03_label_correlation.png", 16.5, 3.3, w=16)

# 4
s = slide("Три подхода", "Порог выбираем без меток: 95-й перцентиль оценок нормы = бюджет 5% ложных тревог.")
table(s, [["Модель", "Идея", "Оценка аномальности"],
          ["PCA (baseline)", "Норма ≈ линейное подпространство", "Ошибка восстановления"],
          ["Isolation Forest", "Аномалии легко изолировать", "Глубина изоляции"],
          ["Автоэнкодер 57→48→16→48→57", "Сеть учится восстанавливать норму", "Ошибка реконструкции"]],
      1.5, 3.8, 31, size=18)
bullets(s, ["Гиперпараметры — по валидации, тест не трогаем",
            "Порог без меток: квантиль оценок на нормальном трафике (бюджет ложных тревог SOC)"], y=9.5)

# 5
s = slide("Результаты", "Автоэнкодер лучше по всем метрикам. Особенно важно при низком FPR.")
table(s, [["Модель", "ROC-AUC", "Precision", "Recall", "F1", "FPR"],
          ["PCA (baseline)", "0.827", "0.880", "0.652", "0.749", "10.9%"],
          ["Isolation Forest", "0.836", "0.864", "0.627", "0.726", "12.1%"],
          ["Автоэнкодер", "0.890", "0.895", "0.750", "0.816", "10.8%"]], 1.5, 3.6, 15, size=15, highlight=3)
img(s, "04_roc_pr.png", 17, 3.3, w=16)
bullets(s, ["Автоэнкодер моделирует связи признаков — атаки отличаются сочетанием, а не одним признаком",
            "На дедуплицированном тесте: AUC 0.81, F1 0.62 — честная нижняя граница"], y=9.5, w=15, size=16)

# 6
s = slide("Что ловим и что пропускаем", "Shellcode/Recon похожи на норму по метаданным: нужна полезная нагрузка, а не потоки.")
img(s, "07_detection_by_category.png", 1.2, 3.3, h=14.5)
bullets(s, ["Generic, Backdoor, Analysis: 92–98%",
            "DoS 84%, Exploits 70%",
            "Recon 18%, Shellcode 2% — по метаданным выглядят как обычные сессии",
            "Ложные тревоги: 71% — соединения без распознанного сервиса"], x=19.5, w=13, size=17)

# 7
s = slide("Объяснимость: SHAP", "Модель смотрит на осмысленные вещи — это индикаторы MITRE ATT&CK.")
img(s, "09_shap_autoencoder.png", 1.2, 3.3, h=14.5)
bullets(s, ["state_INT / REQ — соединения без ответа → сканирование, флуд",
            "ct_src_dport_ltm — массовость соединений → T1046, T1110, T1498",
            "proto_other — редкий протокол → C2, туннели",
            "IF частично опирается на случайные TCP seq (шум)"], x=18.5, w=14.5, size=17)

# 8
s = slide("Объяснение для аналитика", "Каждый алерт = гипотеза, которую можно проверить.")
img(s, "10_ae_error_heatmap.png", 1.2, 3.3, w=19)
bullets(s, ["Алерт: udp/dns, 114 байт, оценка 0.32 (порог 0.019)",
            "Почему: service_dns 21%, service_none 17%, djit 9%",
            "→ проверить хост на DNS-туннелирование / амплификацию",
            "Строки Shellcode/Worms ≈ Normal → объясняет пропуски"], x=21, w=12, size=16)

# 9
s = slide("Устойчивость: пытаемся обмануть детектор", "Всё — преобразования записей, без воздействия на реальные системы.")
img(s, "11_robustness.png", 0.8, 3.3, w=32.2)
bullets(s, ["Наивная маскировка ↑ обнаружение (74→96%): признаки начинают противоречить друг другу",
            "Black-box low-and-slow: PCA 54→20%, автоэнкодер 67→63% — устойчив",
            "Но загрязнение обучения 1% атак: AUC автоэнкодера 0.90→0.78 (IF устойчивее)"], y=11.3, size=17)

# 10
s = slide("Применимость в SOC", "Главная мысль: дополнительный слой, а не самостоятельный генератор алертов.")
bullets(s, ["FPR 10.8% × 1 млн соединений/сутки ≈ 108 000 ложных алертов → как одиночный детектор НЕ применим",
            "Применим как дополнительный слой:",
            "  оценка риска для приоритизации событий в SIEM",
            "  агрегация по хостам: алерт на хост, а не на соединение",
            "  threat hunting: топ аномалий дня с объяснениями",
            "Быстро: 1.2 мкс на соединение (CPU)",
            "Перед внедрением: обучение на своей сети, перекалибровка порога, очистка обучающих данных, DPI для Shellcode/Exploits"])

# 11
s = slide("Ограничения и вывод")
bullets(s, ["Синтетический датасет 2015 года, только признаки потоков",
            "Порог «уплывает» между выборками: 5% → 10.8% FPR",
            "Гиперпараметры подбирались с размеченной валидацией",
            "Вывод: автоэнкодер — лучший (AUC 0.89, F1 0.82), устойчив к обходу, объясним",
            "  но чувствителен к загрязнению данных → в «грязной» сети лучше Isolation Forest",
            "SOC: полезен как сигнал риска и инструмент охоты, не как самостоятельный алертинг"])

# 12
s = slide("Демо", "Запустить: python demo.py --n 30. Показать вердикт, оценку и «почему».")
bullets(s, ["python demo.py — поток соединений из testing-set через детектор",
            "Для каждого: оценка, уровень риска, топ-3 признака-причины, истинная метка",
            "Код, отчёт и графики: github.com/killerdrat/ai-anomaly-ids"], size=22)

prs.save(HERE / "presentation.pptx")
print("presentation.pptx saved")
