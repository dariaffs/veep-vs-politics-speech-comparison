import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, precision_score, recall_score, f1_score
from sklearn.pipeline import Pipeline
from preprocess import STOPWORDS, HESITATIONS, get_person_names

os.makedirs("figures", exist_ok=True)

# Загружаем данные и расставляем метки: Veep = 1, реальные политики = 0
veep = pd.read_csv("data/processed/veep.csv")
debates = pd.read_csv("data/processed/debates.csv")
hearings = pd.read_csv("data/processed/hearings.csv")

veep["label"] = 1
veep = veep.rename(columns={"episode": "group"})
debates["label"] = 0
hearings["label"] = 0

df = pd.concat([veep, debates, hearings], ignore_index=True)
df = df.dropna(subset=["text"])

X = df["text"].values
y = df["label"].values
groups = df["group"].values  # нужен для GroupKFold — чтобы одна серия/дебаты не попала в train и test одновременно

# Извлекаем имена людей, чтобы они не влияли на классификацию
person_names = get_person_names(df["text"].tolist())
stop_words = list(STOPWORDS | HESITATIONS | person_names)

# Pipeline: сначала TF-IDF превращает текст в числа, затем логистическая регрессия классифицирует
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True, stop_words=stop_words, token_pattern=r"(?u)\b[a-z]{3,}\b")),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
])

# GroupKFold делит данные на 5 фолдов так, чтобы одна серия/дебаты целиком была либо в train, либо в test
gkf = GroupKFold(n_splits=5)
y_pred = cross_val_predict(pipeline, X, y, groups=groups, cv=gkf)

print("LogisticRegression")
print(f"Accuracy: {accuracy_score(y, y_pred):.3f}")
print(f"Precision: {precision_score(y, y_pred, average='macro'):.3f}")
print(f"Recall: {recall_score(y, y_pred, average='macro'):.3f}")
print(f"F1: {f1_score(y, y_pred, average='macro'):.3f}")
print()

# Матрица ошибок
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay.from_predictions(y, y_pred, display_labels=["Реальные политики", "Veep"], ax=ax)
plt.tight_layout()
plt.savefig("figures/confusion_matrix.png", dpi=150)
plt.close()

# Обучаем модель на всех данных, чтобы посмотреть на веса признаков
pipeline.fit(X, y)
feature_names = pipeline.named_steps["tfidf"].get_feature_names_out()
coefs = pipeline.named_steps["clf"].coef_[0]

# Топ-20 слов с наибольшим весом в каждую сторону
top_veep_idx = coefs.argsort()[-20:][::-1]
top_real_idx = coefs.argsort()[:20]

# Барчарт коэффициентов: какие слова модель считает маркерами каждого класса
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 7))

ax1.barh([feature_names[i] for i in top_veep_idx][::-1],
         [coefs[i] for i in top_veep_idx][::-1], color="steelblue")
ax1.set_title("Слова, указывающие на Veep")

ax2.barh([feature_names[i] for i in top_real_idx][::-1],
         [abs(coefs[i]) for i in top_real_idx][::-1], color="coral")
ax2.set_title("Слова, указывающие на реальных политиков")

plt.suptitle("Коэффициенты логистической регрессии", fontsize=13)
plt.tight_layout()
plt.savefig("figures/coefficients.png", dpi=150)
plt.close()
