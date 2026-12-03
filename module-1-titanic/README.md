# 🚢 Module 1 — Titanic: EDA и бинарная классификация

**Автор:** Новиков Евгений Владимирович, группа АСОиУбз-23-1  
**Дисциплина:** Машинное обучение и искусственный интеллект  
**Дата обучения:** 2026-12-03  
**Ноутбук:** [`notebook.ipynb`](./notebook.ipynb) (14 разделов, все ячейки выполнены)

## 📊 Результаты

| Модель | Accuracy | Precision | Recall | F1 | ROC-AUC | Время, с |
|--------|----------|-----------|--------|-----|---------|----------|
| Logistic Regression | 0.8212 | 0.7937 | 0.7246 | 0.7576 | 0.8482 | 0.005 |
| Decision Tree | 0.7877 | 0.7818 | 0.6232 | 0.6935 | 0.8194 | 0.001 |
| **Random Forest** | **0.8268** | **0.8393** | 0.6812 | 0.7520 | **0.8547** | 0.145 |

**Скриншот метрик для сдачи:** [`examples/metrics_snapshot.png`](./examples/metrics_snapshot.png)

- **Лучшая модель:** Random Forest (ROC-AUC = **0.8547**); Logistic Regression практически не отстаёт (0.8482) и выигрывает в интерпретируемости.
- **Тестовая выборка:** 179 объектов (20 % train, `stratify=y`, `random_state=42`).
- **Признаки:** 11 после Feature Engineering и кодирования.
- **Дисбаланс классов:** 61.62 % / 38.38 % — поэтому основная метрика ROC-AUC, а не Accuracy.

## 🚀 Быстрый старт (инференс без переобучения)

```python
import json
import joblib
import requests
from io import BytesIO

BASE_URL = "https://raw.githubusercontent.com/MrLordWrench/ml-course-novikov/main/module-1-titanic"

# Загружаем модель и все трансформеры по raw-ссылкам
model  = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/lr_model.pkl").content))
scaler = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/scaler.pkl").content))
le_sex = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/le_sex.pkl").content))
le_title = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/le_title.pkl").content))
features = requests.get(f"{BASE_URL}/models/feature_cols.json").json()

print("Модель и", len(features), "признаков загружены")
```

Полная функция предсказания — в разделе 9 ноутбука (ячейка `predict_passenger`).

## 📁 Структура

```
module-1-titanic/
├── README.md
├── notebook.ipynb              # отчёт: 14 разделов, 26 кодовых ячеек
├── data/
│   ├── train.csv               # 891 × 12
│   ├── test.csv                # 418 × 11
│   └── titanic_info.md         # описание датасета
├── models/
│   ├── lr_model.pkl            # Logistic Regression
│   ├── dt_model.pkl            # Decision Tree
│   ├── rf_model.pkl            # Random Forest
│   ├── scaler.pkl              # StandardScaler (обучен на train)
│   ├── le_sex.pkl              # LabelEncoder для Sex
│   ├── le_title.pkl            # LabelEncoder для Title
│   ├── feature_cols.json       # порядок 11 признаков
│   ├── metrics.json            # метрики всех моделей
│   └── model_meta.json         # автор, seed, описание пайплайна
├── examples/
│   ├── missing_values.png
│   ├── eda_plots.png           # сетка из 6 графиков
│   ├── fare_pclass.png
│   ├── confusion_matrices.png
│   ├── roc_curves.png
│   ├── lr_coefficients.png
│   └── feature_importance.png
└── requirements.txt
```

## 🔍 Ключевые находки EDA

- **Пол** — самый сильный предиктор: женщины выживали в 74.2 % случаев, мужчины — в 18.9 %.
- **Класс билета:** 1-й — 63.0 %, 2-й — 47.3 %, 3-й — 24.2 % выживших.
- **Порт посадки:** Шербур (C) — 55.4 %, Куинстаун (Q) — 39.0 %, Саутгемптон (S) — 33.7 %.
- **`Fare`** сильно скошена (skew ≈ 4.79), поэтому используется `log1p(Fare)`.
- **`Cabin`** заполнен лишь на 22.9 % — столбец удалён, но добавлен бинарный `HasCabin`.

## ⚙️ Воспроизведение

```bash
cd module-1-titanic
pip install -r requirements.txt
jupyter notebook notebook.ipynb   # Kernel → Restart & Run All
```

Ноутбук идемпотентен: повторный запуск перезаписывает `models/` и `examples/` теми же результатами (`random_state=42`).

## ⚠️ Ограничения

- Выборка мала (891 объект), доверительный интервал ROC-AUC ≈ ±0.05; разрыв между RF и LR статистически незначим.
- `predict_passenger()` не валидирует входные данные (типы, диапазоны) — для продакшена нужна отдельная валидация.
- Признаки `Ticket` и `Cabin` в модель не вошли; их потенциал описан в разделе «Выводы».
