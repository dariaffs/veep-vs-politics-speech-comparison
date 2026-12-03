import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from preprocess import word_counts, get_person_names, STOPWORDS, HESITATIONS, PROFANITY, HEDGING

os.makedirs("figures", exist_ok=True)

veep = pd.read_csv("data/processed/veep.csv")
debates = pd.read_csv("data/processed/debates.csv")
hearings = pd.read_csv("data/processed/hearings.csv")
real = pd.concat([debates, hearings], ignore_index=True)

# Собираем все тексты и извлекаем имена людей через spaCy,
# чтобы они не попадали в анализ как значимые слова
all_texts = pd.concat([veep["text"], real["text"]]).dropna().tolist()
person_names = get_person_names(all_texts)
EXCLUDE = STOPWORDS | HESITATIONS | person_names


# Вычисляет стилистические признаки корпуса в процентах
def stylistic(df):
    t = df["text"].dropna()
    return {
        "Средняя длина слова": t.str.split().str.len().mean(),
        "Вопросы": t.str.contains(r"\?").mean() * 100,
        "Восклицания": t.str.contains(r"!").mean() * 100,
        "1-е лицо": t.str.contains(r"\bI\b|\bwe\b", case=False).mean() * 100,
        "Обсценная лексика": t.str.contains(PROFANITY, case=False).mean() * 100,
        "Хеджинг": t.str.contains(HEDGING, case=False).mean() * 100,
    }


# Считаем стилистику для каждого корпуса и строим сравнительный барчарт
veep_stats = stylistic(veep)
real_stats = stylistic(real)

features = list(veep_stats.keys())
x = np.arange(len(features))
w = 0.3

fig, ax = plt.subplots(figsize=(11, 5))
ax.bar(x, list(veep_stats.values()), w, label="Veep", color="steelblue")
ax.bar(x + w, list(real_stats.values()), w, label="Реальные политики", color="coral")
ax.set_xticks(x + w / 2)
ax.set_xticklabels(features, rotation=20, ha="right")
ax.legend()
ax.set_title("Стилистические признаки, %")
plt.tight_layout()
plt.savefig("figures/stylistic_features.png", dpi=150)
plt.close()


# Считаем частоту слов в каждом корпусе
veep_counts = word_counts(veep)
real_counts = word_counts(real)
veep_total = sum(veep_counts.values())
real_total = sum(real_counts.values())

# Общий словарь без стоп-слов, хезитаций и имён
vocab = (set(veep_counts) | set(real_counts)) - EXCLUDE

# Вычисляем лог-шансы для каждого слова:
# положительное значение — слово характерно для Veep,
# отрицательное — для реальных политиков
alpha = 0.5
scores = {}
for word in vocab:
    p_veep = (veep_counts[word] + alpha) / (veep_total + alpha * len(vocab))
    p_real = (real_counts[word] + alpha) / (real_total + alpha * len(vocab))
    scores[word] = np.log2(p_veep / p_real)

# Топ-20 наиболее характерных слов для каждого класса
ranked = sorted(scores.items(), key=lambda x: x[1])
top_real = ranked[:20]
top_veep = ranked[-20:][::-1]

# Строим барчарт характерной лексики
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 7))

veep_words = [w for w, _ in top_veep]
veep_vals = [abs(v) for _, v in top_veep]
ax1.barh(veep_words[::-1], veep_vals[::-1], color="steelblue")
ax1.set_title("Характерные слова Veep")
ax1.set_xlabel("лог-шансы (абс.)")

real_words = [w for w, _ in top_real]
real_vals = [abs(v) for _, v in top_real]
ax2.barh(real_words[::-1], real_vals[::-1], color="coral")
ax2.set_title("Характерные слова политиков")
ax2.set_xlabel("лог-шансы (абс.)")

plt.suptitle("Характерная лексика: лог-шансы", fontsize=13)
plt.tight_layout()
plt.savefig("figures/distinctive_words.png", dpi=150)
plt.close()


# Частотные словари без исключённых слов — для облаков и топ-15
veep_freq = {w: c for w, c in veep_counts.items() if w not in EXCLUDE}
real_freq = {w: c for w, c in real_counts.items() if w not in EXCLUDE}

top15_veep = sorted(veep_freq.items(), key=lambda x: x[1], reverse=True)[:15]
top15_real = sorted(real_freq.items(), key=lambda x: x[1], reverse=True)[:15]

# Строим сетку 2×2: облака слов (вверху) и топ-15 (внизу)
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

wc_veep = WordCloud(width=700, height=400, background_color="white",
                    colormap="Blues", max_words=80).generate_from_frequencies(veep_freq)
axes[0, 0].imshow(wc_veep, interpolation="bilinear")
axes[0, 0].axis("off")
axes[0, 0].set_title("Veep", fontsize=14)

wc_real = WordCloud(width=700, height=400, background_color="white",
                    colormap="Oranges", max_words=80).generate_from_frequencies(real_freq)
axes[0, 1].imshow(wc_real, interpolation="bilinear")
axes[0, 1].axis("off")
axes[0, 1].set_title("Реальные политики", fontsize=14)

veep_top_words = [w for w, _ in top15_veep]
veep_top_counts = [c for _, c in top15_veep]
axes[1, 0].barh(veep_top_words[::-1], veep_top_counts[::-1], color="steelblue")
axes[1, 0].set_title("Топ-15 слов Veep")

real_top_words = [w for w, _ in top15_real]
real_top_counts = [c for _, c in top15_real]
axes[1, 1].barh(real_top_words[::-1], real_top_counts[::-1], color="coral")
axes[1, 1].set_title("Топ-15 слов политиков")

plt.suptitle("Частотный анализ", fontsize=15)
plt.tight_layout()
plt.savefig("figures/wordclouds.png", dpi=150)
plt.close()
