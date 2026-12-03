import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline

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
groups = df["group"].values

# Обучаем ту же модель, что и в classifier.py, чтобы получить предсказания
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
])

gkf = GroupKFold(n_splits=5)
y_pred = cross_val_predict(pipeline, X, y, groups=groups, cv=gkf)

# Отбираем только те реплики, где предсказание не совпало с реальным классом
errors = df.copy()
errors["predicted"] = y_pred
errors = errors[y != y_pred]

# 15 реплик Veep, которые модель приняла за речь реального политика
veep_as_real = errors[errors["label"] == 1].sample(15, random_state=42)
# 15 реплик реального политика, которые модель приняла за Veep
real_as_veep = errors[errors["label"] == 0].sample(15, random_state=42)

print("VEEP AS REAL")
for text in veep_as_real["text"].values:
    print(" -", text)

print()

print("REAL AS VEEP")
for text in real_as_veep["text"].values:
    print(" -", text)
