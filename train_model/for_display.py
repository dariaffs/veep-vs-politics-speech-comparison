#!pip install transformers datasets evaluate accelerate -q

from huggingface_hub import login
login()

import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer

#from google.colab import drive
#drive.mount('/content/drive')

# Загружаем три корпуса и расставляем метки: Veep = 1, реальные политики = 0
veep = pd.read_csv('/content/drive/MyDrive/veep-project/veep.csv')
debates = pd.read_csv('/content/drive/MyDrive/veep-project/debates.csv')
hearings = pd.read_csv('/content/drive/MyDrive/veep-project/hearings.csv')

veep['label'] = 1
debates['label'] = 0
hearings['label'] = 0

df = pd.concat([veep, debates, hearings], ignore_index=True)
df = df.dropna(subset=['text'])[['text', 'label']]

# Преобразуем в формат HuggingFace Dataset и делим на train/test
dataset = Dataset.from_pandas(df)
dataset = dataset.train_test_split(test_size=0.2, seed=42)

# Загружаем токенизатор модели POLITICS и токенизируем все тексты
MODEL_NAME = 'launch/POLITICS'
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize(batch):
    return tokenizer(batch['text'], truncation=True, max_length=256, padding='max_length')

dataset = dataset.map(tokenize, batched=True)

# Задаём метки классов и загружаем модель для классификации
id2label = {0: 'Реальные политики', 1: 'Veep'}
label2id = {'Реальные политики': 0, 'Veep': 1}

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=2, id2label=id2label, label2id=label2id
)

# Вычисляет метрики качества после каждой эпохи обучения
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return {
        'accuracy': accuracy_score(labels, predictions),
        'precision': precision_score(labels, predictions, average='macro'),
        'recall': recall_score(labels, predictions, average='macro'),
        'f1_macro': f1_score(labels, predictions, average='macro'),
    }

# Параметры обучения: 3 эпохи, fp16 для ускорения на GPU
training_args = TrainingArguments(
    output_dir='roberta-POLITICS-veep',
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    fp16=True,
    learning_rate=2e-5,
    logging_steps=10,
    eval_strategy='epoch',
    save_strategy='epoch',
    load_best_model_at_end=True,
)

# Создаём Trainer и запускаем обучение
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset['train'],
    eval_dataset=dataset['test'],
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
)

trainer.train()

results = trainer.evaluate()
print('POLITICS (RoBERTa, дообученный)')
print(f"Accuracy:  {results['eval_accuracy']:.3f}")
print(f"Precision: {results['eval_precision']:.3f}")
print(f"Recall:    {results['eval_recall']:.3f}")
print(f"F1 macro:  {results['eval_f1_macro']:.3f}")

trainer.push_to_hub()
