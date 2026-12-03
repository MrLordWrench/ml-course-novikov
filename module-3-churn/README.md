# Модуль 3. Ансамблевые методы: прогнозирование оттока клиентов

**Дисциплина:** Машинное обучение и искусственный интеллект  
**Модуль 3:** Ансамблевые методы (Random Forest, XGBoost, LightGBM, CatBoost)  
**Датасет:** Telco Customer Churn — 7043 клиента, 21 столбец  
**Задача:** бинарная классификация (ушёл / остался), положительный класс — `Churn = Yes`

**Выполнил:** Новиков Евгений Владимирович  
**Группа:** АСОиУбз-23-1  
**GitHub:** [MrLordWrench](https://github.com/MrLordWrench)  
**Email:** novikovev2002@mail.ru  
**Репозиторий:** https://github.com/MrLordWrench/ml-course-novikov  
**Путь к модулю:** `module-3-churn/`  
**Дата сдачи:** 2026-12-03

---

## О чём модуль

Полный цикл ML-проекта на табличных данных: EDA, очистка `TotalCharges`, feature engineering, обучение четырёх ансамблей и нейросети MLP, сравнение по пяти метрикам, подбор гиперпараметров LightGBM через Optuna (30 испытаний, 5-fold StratifiedKFold), интерпретация через SHAP, сохранение артефактов и загрузка модели по raw-ссылке GitHub.

**Ключевые решения:**

- Основная метрика — **ROC-AUC**: классы несбалансированы (26.54 % оттока), Accuracy обманчива.
- Дополнительно контролируются **F1** и **Recall**: пропустить уходящего клиента дороже, чем лишний раз предложить удержание.
- Итоговых признаков — **25**: 19 исходных + 6 производных (`TenureYears`, `AvgMonthlyCharge`, `IsNewClient`, `NumServices`, `HasSecurity`, `HasTechSupport`).
- Категории кодируются `LabelEncoder` (15 энкодеров), для MLP применяется `StandardScaler`.
- Лучшая модель — **tuned LightGBM** с `class_weight='balanced'`.

---

## Результаты на отложенной выборке

Тест: 1409 клиентов (20 %), из них 374 ушли. `random_state=42`, стратифицированное разбиение.

| Модель | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.7963 | 0.6505 | 0.5027 | 0.5671 | 0.8350 |
| XGBoost | 0.7977 | 0.6498 | 0.5160 | 0.5753 | 0.8408 |
| LightGBM | 0.8006 | 0.6566 | 0.5214 | 0.5812 | 0.8425 |
| CatBoost | 0.7970 | 0.6447 | 0.5241 | 0.5782 | 0.8374 |
| MLP (нейросеть) | 0.7935 | 0.6388 | 0.5107 | 0.5676 | 0.8405 |
| **LightGBM tuned** | 0.7402 | 0.5067 | 0.8048 | 0.6219 | **0.8457** |

- **Лучшая модель:** tuned LightGBM, **ROC-AUC = 0.8457** на тесте и **0.8486** на 5-fold CV.
- **Прирост от Optuna:** 0.8457 против 0.8425 у baseline LightGBM (+0.0032).
- **MLP:** ROC-AUC **0.8405** — уровень лучших ансамблей, но не выше бустинга. Честный вывод: на 25 табличных признаках нейросеть конкурентоспособна, однако ансамбли дают лучшее качество при меньшей настройке.
- `class_weight='balanced'` поднимает Recall до **0.8048** (находим 80 % уходящих), платя за это Precision 0.5067 и Accuracy 0.7402. Для кампании удержания это выгодный обмен.

**Скриншот метрик для сдачи:** [`examples/metrics_snapshot.png`](./examples/metrics_snapshot.png)

**Бизнес-инсайты:** помесячный контракт — 42.7 % оттока, годовой — 11.3 %, двухлетний — 2.8 %; Fiber optic — 41.9 %, DSL — 19.0 %, без интернета — 7.4 %. SHAP подтверждает: `Contract`, `tenure`, `OnlineSecurity`, `TechSupport`, `MonthlyCharges` — главные драйверы риска.

---

## Структура модуля

```text
module-3-churn/
├── notebook.ipynb              # 14 разделов, все ячейки выполнены
├── README.md                   # этот файл
├── requirements.txt            # зафиксированные версии библиотек
├── data/
│   ├── telco_churn.csv         # исходные данные (Kaggle)
│   └── churn_info.md           # паспорт данных: типы, пропуски, доли оттока
├── models/
│   ├── rf_model.pkl            # Random Forest
│   ├── xgb_model.pkl           # XGBoost
│   ├── lgbm_model.pkl          # LightGBM baseline
│   ├── cat_model.pkl           # CatBoost
│   ├── mlp_model.pkl           # MLPClassifier
│   ├── best_model.pkl          # tuned LightGBM (лучшая модель)
│   ├── scaler.pkl              # StandardScaler для MLP
│   ├── label_encoders.pkl      # dict из 15 LabelEncoder
│   ├── feature_cols.json       # порядок 25 признаков
│   ├── metrics.json            # метрики, best_params, ROC-AUC
│   └── model_meta.json         # паспорт модели и версии окружения
└── examples/
    ├── eda_plots.png           # 6 EDA-графиков
    ├── confusion_matrix.png    # матрица ошибок LightGBM
    ├── roc_curves.png          # ROC-кривые пяти моделей
    ├── feature_importance.png  # важность признаков RF и LightGBM
    ├── optuna_history.png      # история оптимизации
    ├── shap_summary.png        # SHAP beeswarm
    ├── shap_bar.png            # SHAP bar
    ├── shap_waterfall.png      # разбор клиента с максимальным риском
    └── shap_dependence.png     # зависимость вклада от tenure
```

---

## Быстрый старт: инференс по raw-ссылке

Артефакты доступны по адресам вида:

```text
https://raw.githubusercontent.com/MrLordWrench/ml-course-novikov/main/module-3-churn/models/best_model.pkl
https://raw.githubusercontent.com/MrLordWrench/ml-course-novikov/main/module-3-churn/models/feature_cols.json
https://raw.githubusercontent.com/MrLordWrench/ml-course-novikov/main/module-3-churn/models/label_encoders.pkl
https://raw.githubusercontent.com/MrLordWrench/ml-course-novikov/main/module-3-churn/models/scaler.pkl
```

```python
import json
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
import requests

BASE = ("https://raw.githubusercontent.com/MrLordWrench/"
        "ml-course-novikov/main/module-3-churn/models")

# 1. Загружаем артефакты (таймаут обязателен)
model = joblib.load(BytesIO(
    requests.get(f"{BASE}/best_model.pkl", timeout=20).content))
features = json.loads(
    requests.get(f"{BASE}/feature_cols.json", timeout=20).content)
encoders = joblib.load(BytesIO(
    requests.get(f"{BASE}/label_encoders.pkl", timeout=20).content))

# 2. Готовим клиента: те же 6 производных признаков и те же энкодеры,
#    что в разделе 12 ноутбука (prepare_clients).
client = pd.DataFrame([{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No",
    "Dependents": "No", "tenure": 1, "PhoneService": "Yes",
    "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "Yes", "StreamingMovies": "Yes",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.45, "TotalCharges": 95.45,
}])

client["TenureYears"] = client["tenure"] / 12
client["AvgMonthlyCharge"] = np.where(
    client["tenure"] > 0,
    client["TotalCharges"] / client["tenure"],
    client["MonthlyCharges"])
client["IsNewClient"] = (client["tenure"] <= 6).astype(int)
services = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
client["NumServices"] = (client[services] == "Yes").sum(axis=1).astype(int)
client["HasSecurity"] = (client["OnlineSecurity"] == "Yes").astype(int)
client["HasTechSupport"] = (client["TechSupport"] == "Yes").astype(int)

for col, encoder in encoders.items():
    client[col] = encoder.transform(client[col].astype(str))

proba = model.predict_proba(client[features].astype(float))[:, 1]
print(f"Вероятность оттока: {proba[0]:.3f}, класс: {int(proba[0] >= 0.5)}")
# Ожидаемый вывод для этого профиля: вероятность ≈ 0.931, класс 1
```

> **Проверено:** раздел 12 ноутбука скачивает `best_model.pkl`, `feature_cols.json`, `label_encoders.pkl` и `scaler.pkl` по raw-ссылкам GitHub (HTTP 200) и получает те же прогнозы, что и локальная модель. Если сеть недоступна, предусмотрен graceful fallback на файлы из `models/`.

---

## Воспроизводимость

```bash
cd module-3-churn
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebook.ipynb \
  --ExecutePreprocessor.timeout=2400
```

На Apple Silicon для LightGBM/XGBoost/CatBoost может потребоваться `libomp`:

```bash
brew install libomp
export DYLD_LIBRARY_PATH=/opt/homebrew/opt/libomp/lib
```

Все случайные процессы зафиксированы (`RANDOM_STATE=42`, `TPESampler(seed=42)`, `deterministic=True` для LightGBM), поэтому повторный запуск даёт те же метрики. Ноутбук идемпотентен: артефакты перезаписываются, исходные данные не изменяются.

---

## Что можно улучшить

1. Подобрать порог классификации под стоимость False Negative / False Positive.
2. Проверить модели на RepeatedStratifiedKFold (5×3) и статистическую значимость различий.
3. Использовать нативные категориальные признаки CatBoost/LightGBM вместо Label Encoding.
4. Добавить бизнес-признаки: обращения в поддержку, средний чек за 3 месяца, смены тарифа.
5. Откалибровать вероятности (`CalibratedClassifierCV`) для расчёта ожидаемой прибыли кампании.
6. Собрать стеккинг RF + XGBoost + CatBoost + MLP на OOF-предсказаниях.
7. Настроить мониторинг дрейфа (PSI/KS) и A/B-тест кампании удержания.
