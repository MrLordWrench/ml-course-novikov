# 🎓 ML Course — Портфолио проектов

**Студент:** Новиков Евгений Владимирович  
**Группа:** АСОиУбз-23-1  
**Дисциплина:** Машинное обучение и искусственный интеллект  
**Учебный год:** 2025/2026  
**GitHub:** [MrLordWrench](https://github.com/MrLordWrench)  
**Email:** novikovev2002@mail.ru

Единый репозиторий курса: три модуля, каждый — полный ML-проект с отчётом на 14 разделов, обученными моделями, метриками и графиками.

## 📚 Модули курса

| # | Модуль | Тема | Задача | Статус | Ссылка |
|---|--------|------|--------|--------|--------|
| 1 | `module-1-titanic` | Введение в Data Science и EDA | Бинарная классификация (Titanic) | ✅ Готово | [Открыть](./module-1-titanic/) |
| 2 | `module-2-house-prices` | Предобработка данных и регрессия | Регрессия (House Prices) | ✅ Готово | [Открыть](./module-2-house-prices/) |
| 3 | `module-3-churn` | Ансамблевые методы | Классификация (Customer Churn) | ✅ Готово | [Открыть](./module-3-churn/) |
| 4 | `module-4-features` | Инженерия признаков | — | ⏳ Ожидается | — |
| 5 | `module-5-timeseries` | Временные ряды | — | ⏳ Ожидается | — |
| 6 | `module-6-neural` | Нейросетевые архитектуры | — | ⏳ Ожидается | — |
| 7 | `module-7-mlops` | MLOps и деплой | — | ⏳ Ожидается | — |

## 📊 Сводная таблица результатов

| Модуль | Датасет | Лучшая модель | Основная метрика | Дата сдачи |
|--------|---------|---------------|------------------|------------|
| 1 | Titanic (891 × 12) | Random Forest | **ROC-AUC = 0.8547** | 2026-12-03 |
| 2 | House Prices (1460 × 81) | Lasso (α = 0.003) | **R² = 0.9038** (log), **R² = 0.9354** ($), RMSE = $17 518 | 2026-12-03 |
| 3 | Telco Customer Churn (7043 × 21) | LightGBM + Optuna | **ROC-AUC = 0.8457** (CV 0.8486), Recall = 0.8048 | 2026-12-03 |

Подробные таблицы по всем моделям — в README каждого модуля и в `models/metrics.json`. Скриншоты метрик для сдачи: [Модуль 1](./module-1-titanic/examples/metrics_snapshot.png), [Модуль 2](./module-2-house-prices/examples/metrics_snapshot.png), [Модуль 3](./module-3-churn/examples/metrics_snapshot.png).

## 🧩 Что внутри каждого модуля

### 🚢 Модуль 1 — Titanic: EDA и бинарная классификация
- EDA: 13 графиков, анализ пропусков, корреляций, дисбаланса классов (61.6 / 38.4).
- Feature Engineering: `Family_Size`, `Is_Alone`, `Fare_Log`, `Title`, `HasCabin`.
- Модели: Logistic Regression (AUC 0.848), Decision Tree (0.819), Random Forest (0.855).
- Сохранены 3 модели, scaler, 2 кодировщика, `feature_cols.json`, `metrics.json`.
- Функция `predict_passenger()` + 5 демонстрационных профилей.

### 🏠 Модуль 2 — House Prices: предобработка и регрессия
- 19 столбцов с пропусками, 31 выброс, логарифмирование `SalePrice` (skew 1.88 → ≈ 0).
- 15 новых признаков: `TotalSF`, `TotalBath`, `TotalPorch`, `HouseAge`, `OverallQual_TotalSF` и др.
- 224 признака после ordinal + one-hot; Lasso отобрал 95 значимых.
- Модели: Linear Regression, Ridge, Lasso, ElasticNet + бонусные Random Forest и Gradient Boosting.
- Лучшая: **Lasso, R² = 0.9038 (log)**, RMSE = $17 518.
- `predict_price()` + 5 примеров домов; Kaggle `submission.csv`.

### 📉 Модуль 3 — Customer Churn: ансамблевые методы
- 7043 клиента, 21 столбец, отток 26.54 %; `TotalCharges` очищен от 11 пустых строк.
- 6 новых признаков, 25 итоговых; `LabelEncoder` для 15 категорий.
- Модели: Random Forest, XGBoost, LightGBM, CatBoost + **нейросеть MLP (64–32, ReLU, Adam, early stopping)**.
- Optuna: 30 испытаний, 5-fold StratifiedKFold; tuned LightGBM ROC-AUC **0.8457**.
- SHAP: summary, bar, waterfall и dependence; бизнес-инсайты по контракту и услугам.
- MLP ROC-AUC 0.8405 — уровень ансамблей, что подтверждает качество признаков.

## 🛠 Технологии

`Python 3.12` · `pandas` · `NumPy` · `scikit-learn` · `matplotlib` · `seaborn` · `joblib` · `XGBoost` · `LightGBM` · `CatBoost` · `Optuna` · `SHAP` · `Jupyter Notebook`

## 📁 Структура репозитория

```
ml-course-novikov/
├── README.md                       # этот файл
├── .gitignore                      # __pycache__, .ipynb_checkpoints, venv и т.д.
├── module-1-titanic/
│   ├── README.md
│   ├── notebook.ipynb              # 14 разделов, 26 кодовых ячеек
│   ├── data/                       # train.csv, test.csv, titanic_info.md
│   ├── models/                     # 3 модели + scaler + энкодеры + json
│   ├── examples/                   # 7 графиков
│   └── requirements.txt
├── module-2-house-prices/
│   ├── README.md
│   ├── notebook.ipynb              # 14 разделов
│   ├── data/                       # train.csv, test.csv, house_prices_info.md
│   ├── models/                     # 4 модели + best + scaler + json
│   ├── examples/                   # 9 графиков
│   ├── submission.csv              # прогноз для Kaggle
│   └── requirements.txt
└── module-3-churn/
    ├── README.md
    ├── notebook.ipynb              # 14 разделов
    ├── data/                       # telco_churn.csv, churn_info.md
    ├── models/                     # 5 моделей + tuned + энкодеры + json
    ├── examples/                   # 9 графиков, включая SHAP
    └── requirements.txt
```

## 🚀 Как запустить

```bash
git clone https://github.com/MrLordWrench/ml-course-novikov.git
cd ml-course-novikov

# для любого модуля:
cd module-1-titanic          # или module-2-house-prices, module-3-churn
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

Все ноутбуки идемпотентны (`random_state=42`), запускаются сверху вниз и перезаписывают `models/` и `examples/` теми же результатами. Для модуля 3 на macOS нужна библиотека OpenMP: `brew install libomp`.

### Инференс без переобучения

```python
import json, joblib, requests
from io import BytesIO

BASE = "https://raw.githubusercontent.com/MrLordWrench/ml-course-novikov/main"

# Модуль 1: предсказание выживания
model = joblib.load(BytesIO(requests.get(f"{BASE}/module-1-titanic/models/lr_model.pkl").content))
features = requests.get(f"{BASE}/module-1-titanic/models/feature_cols.json").json()

# Модуль 2: предсказание цены дома
lasso = joblib.load(BytesIO(requests.get(f"{BASE}/module-2-house-prices/models/best_model.pkl").content))

# Модуль 3: предсказание оттока
churn = joblib.load(BytesIO(requests.get(f"{BASE}/module-3-churn/models/best_model.pkl").content))
```

## ✅ Чек-лист по информационному письму

- [x] Один публичный репозиторий `ml-course-{фамилия}` → `ml-course-novikov`.
- [x] Все три модуля в отдельных папках `module-N-...`.
- [x] В каждом модуле: `README.md`, `notebook.ipynb`, `data/`, `models/`, `examples/`, `requirements.txt`.
- [x] В каждом ноутбуке 14 разделов в заданном порядке, все ячейки выполнены без ошибок.
- [x] Минимум 5 графиков с заголовками и подписями осей в каждом модуле (фактически 9–13).
- [x] Комментарии в коде (не менее 1 на 2–3 строки).
- [x] Модели сохранены через `joblib` в `.pkl` внутри папки модуля.
- [x] `feature_cols.json` и `metrics.json` сохранены для каждого модуля.
- [x] Загрузка модели по raw-ссылке GitHub проверена в ноутбуках.
- [x] Корневой `README.md` со сводной таблицей модулей и результатов.
- [x] `.gitignore` исключает `__pycache__`, `.ipynb_checkpoints`, виртуальные окружения.
- [x] Осмысленные коммиты с указанием модуля.
- [x] Дополнительно: Random Forest, GridSearchCV, Optuna, SHAP, MLP-нейросеть, Kaggle submission.

## 📬 Контакты

**Новиков Евгений Владимирович**  
Email: novikovev2002@mail.ru  
GitHub: [MrLordWrench](https://github.com/MrLordWrench)
