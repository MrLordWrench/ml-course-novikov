# Модуль 2 — Регрессия на датасете House Prices

**Студент:** Новиков Евгений Владимирович  
**Группа:** АСОиУбз-23-1  
**Дисциплина:** Машинное обучение и искусственный интеллект  
**Модуль:** 2 — предобработка данных и регрессия  
**Дата сдачи:** 2026-12-03

**Репозиторий курса:** [github.com/MrLordWrench/ml-course-novikov](https://github.com/MrLordWrench/ml-course-novikov)  
**Ноутбук:** [notebook.ipynb](./notebook.ipynb)  
**Путь к модулю:** `module-2-house-prices/`

## О проекте

Полный цикл ML-проекта для задачи регрессии на датасете
[Kaggle House Prices — Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques):
EDA, обработка 19 столбцов с пропусками, удаление выбросов, 15 новых признаков,
порядковое и one-hot кодирование, обучение 6 моделей, оценка, интерпретация,
сохранение артефактов и инференс.

- **Задача:** регрессия, целевая переменная `SalePrice` (доллары).
- **Данные:** 1460 строк × 81 столбец в `train.csv`, 1459 × 80 в `test.csv`; 79 признаков
  (36 числовых + 43 категориальных).
- **Признаков после кодирования:** **224** (после удаления 2 константных столбцов).
- **Lasso отобрал:** **95** значимых признаков, **129** отброшено.
- **Train/validation:** 1143 / 286 объектов (80/20, `random_state=42`), обучение на `log1p(SalePrice)`.

## Результаты

Лучшая модель — **Lasso** (`alpha = 0.003`): **R² = 0.9038** в лог-шкале и
**R² = 0.9354** в долларах, **RMSE = 17 518 $**, **MAE = 12 207 $**.

| Модель | R² (log) | R² ($) | RMSE (log) | MAE (log) | RMSE ($) | MAE ($) | Время, с |
|---|---|---|---|---|---|---|---|
| Linear Regression | 0.8999 | 0.9296 | 0.1189 | 0.0776 | 18 292 | 12 549 | 0.01 |
| Ridge (alpha = 200) | 0.8961 | 0.9329 | 0.1212 | 0.0790 | 17 855 | 12 661 | 0.05 |
| **Lasso (alpha = 0.003)** | **0.9038** | **0.9354** | **0.1166** | **0.0756** | **17 518** | **12 207** | 1.75 |
| ElasticNet (alpha = 0.003, l1_ratio = 0.95) | 0.9037 | 0.9354 | 0.1167 | 0.0757 | 17 518 | 12 220 | 7.15 |
| Random Forest (300 деревьев) | 0.8805 | 0.9019 | 0.1300 | 0.0883 | 21 592 | 14 881 | 3.10 |
| Gradient Boosting (300 деревьев) | 0.8907 | 0.9198 | 0.1243 | 0.0809 | 19 522 | 13 432 | 1.32 |

Все метрики — на отложенной выборке из 286 объектов, которые модель не видела.
Целевой порог **R² ≥ 0.90** достигнут и в лог-шкале, и в долларах.

## Быстрый старт: загрузка модели из репозитория

После публикации репозитория модель можно использовать без ноутбука и обучающих данных:

```python
from io import BytesIO
import json
import joblib
import numpy as np
import pandas as pd
import requests

BASE = "https://raw.githubusercontent.com/MrLordWrench/ml-course-novikov/main/module-2-house-prices"

model = joblib.load(BytesIO(requests.get(f"{BASE}/models/best_model.pkl", timeout=10).content))
scaler = joblib.load(BytesIO(requests.get(f"{BASE}/models/scaler.pkl", timeout=10).content))
feature_cols = json.loads(requests.get(f"{BASE}/models/feature_cols.json", timeout=10).content)
baseline = json.loads(requests.get(f"{BASE}/models/baseline_house.json", timeout=10).content)

DERIVED = ["TotalSF", "TotalBath", "TotalPorch", "HouseAge", "RemodAge",
           "HasPool", "HasGarage", "Has2ndFloor", "HasFireplace",
           "OverallQual_TotalSF", "Qual_GrLivArea", "TotalSF_log",
           "LotArea_log", "AvgRoomSF", "BathPerRoom"]

def predict_price(house, model, scaler, feature_cols):
    """Цена дома в долларах; отсутствующие признаки заполняются нулями."""
    d = dict(house)
    d["TotalSF"] = d.get("TotalBsmtSF", 0) + d.get("1stFlrSF", 0) + d.get("2ndFlrSF", 0)
    d["TotalBath"] = (d.get("FullBath", 0) + 0.5 * d.get("HalfBath", 0)
                      + d.get("BsmtFullBath", 0) + 0.5 * d.get("BsmtHalfBath", 0))
    d["TotalPorch"] = sum(d.get(c, 0) for c in ["WoodDeckSF", "OpenPorchSF",
                                                 "EnclosedPorch", "3SsnPorch", "ScreenPorch"])
    d["HouseAge"] = d.get("YrSold", 2010) - d.get("YearBuilt", 2000)
    d["RemodAge"] = d.get("YrSold", 2010) - d.get("YearRemodAdd", 2000)
    d["HasPool"] = int(d.get("PoolArea", 0) > 0)
    d["HasGarage"] = int(d.get("GarageArea", 0) > 0)
    d["Has2ndFloor"] = int(d.get("2ndFlrSF", 0) > 0)
    d["HasFireplace"] = int(d.get("Fireplaces", 0) > 0)
    d["OverallQual_TotalSF"] = d.get("OverallQual", 5) * d["TotalSF"]
    d["Qual_GrLivArea"] = d.get("OverallQual", 5) * d.get("GrLivArea", 1500)
    d["TotalSF_log"] = np.log1p(d["TotalSF"])
    d["LotArea_log"] = np.log1p(d.get("LotArea", 8000))
    d["AvgRoomSF"] = d.get("GrLivArea", 1500) / max(d.get("TotRmsAbvGrd", 7), 1)
    d["BathPerRoom"] = d["TotalBath"] / max(d.get("TotRmsAbvGrd", 7), 1)
    row = pd.DataFrame([{c: d.get(c, 0) for c in feature_cols}],
                       columns=feature_cols).astype(float)
    return float(np.expm1(model.predict(scaler.transform(row))[0]))

# baseline_house.json — медианный дом: удобный шаблон, который можно править
house = {**baseline, "OverallQual": 6, "GrLivArea": 1500, "TotalBsmtSF": 800,
         "1stFlrSF": 1100, "2ndFlrSF": 400, "GarageCars": 2, "GarageArea": 440,
         "YearBuilt": 1990, "YearRemodAdd": 2005, "FullBath": 2, "HalfBath": 1,
         "Fireplaces": 1, "TotRmsAbvGrd": 7, "LotArea": 9000, "YrSold": 2010}
for column in DERIVED:          # производные пересчитает сама функция
    house.pop(column, None)

print(f"Оценка стоимости: {predict_price(house, model, scaler, feature_cols):,.0f} $")
# Оценка стоимости: 164,233 $
```

> **Важно:** репозиторий пока не опубликован, поэтому в разделе 11 ноутбука
> срабатывает graceful fallback на локальные файлы из `models/`. После публикации
> те же raw-ссылки начнут отдавать артефакты, и код заработает без изменений.

## Структура модуля

```
module-2-house-prices/
├── README.md                  ← этот файл
├── notebook.ipynb             ← отчёт: 14 разделов, все ячейки выполнены
├── requirements.txt           ← точные версии зависимостей
├── submission.csv             ← бонус: 1459 прогнозов для Kaggle
├── data/
│   ├── train.csv              ← 1460 × 81
│   ├── test.csv               ← 1459 × 80
│   └── house_prices_info.md   ← описание датасета и статистики
├── models/
│   ├── best_model.pkl         ← Lasso (лучшая модель)
│   ├── lr_model.pkl
│   ├── ridge_model.pkl
│   ├── lasso_model.pkl
│   ├── enet_model.pkl
│   ├── scaler.pkl             ← StandardScaler, обучен на train
│   ├── feature_cols.json      ← 224 признака в порядке обучения
│   ├── baseline_house.json    ← медианный дом: шаблон для инференса
│   ├── metrics.json           ← метрики, alpha/l1_ratio, отобранные признаки
│   └── model_meta.json        ← автор, дата, версии библиотек
└── examples/
    ├── eda_plots.png          ← пропуски, целевая до/после log1p, боксплот
    ├── missing_values.png
    ├── target_distribution.png
    ├── correlation_heatmap.png
    ├── grlivarea_quality_price.png
    ├── predictions_scatter.png ← прогноз vs факт лучшей модели
    ├── residuals.png          ← остатки лучшей модели
    ├── ridge_coefficients.png
    └── lasso_coefficients.png
```

## Воспроизведение

```bash
cd module-2-house-prices
../.venv312/bin/pip install -r requirements.txt
export MPLCONFIGDIR="$PWD/../.mplcache" \
       IPYTHONDIR="$PWD/../.ipython" \
       JUPYTER_CONFIG_DIR="$PWD/../.jupyter/config" \
       JUPYTER_DATA_DIR="$PWD/../.jupyter/data" \
       JUPYTER_RUNTIME_DIR="$PWD/../.jupyter/runtime" \
       DYLD_LIBRARY_PATH=/opt/homebrew/opt/libomp/lib
../.venv312/bin/jupyter nbconvert --to notebook --execute --inplace notebook.ipynb \
  --ExecutePreprocessor.timeout=1800
```

Ноутбук идемпотентен: повторный запуск перезаписывает `models/*`, `examples/*.png`,
`submission.csv` и `data/house_prices_info.md`.

## Ключевые решения

1. **Пропуски по смыслу.** 15 категориальных столбцов получили `"None"` (нет подвала/гаража/бассейна),
   9 числовых — `0`; `LotFrontage` — медиана по `Neighborhood`, `GarageYrBlt` — год постройки.
   Статистики заполнения считались только на train.
2. **log1p(SalePrice).** Асимметрия снижается с 1.88 до 0.12, остатки стабилизируются,
   дорогие дома перестают доминировать в MSE.
3. **Выбросы.** 31 строка удалена: 31 по правилу 1.5·IQR и 2 по `GrLivArea > 4000 & SalePrice < 300k`
   (эти два объекта уже входили в IQR-хвост).
4. **224 признака** после one-hot (`drop_first=True`) и удаления константных столбцов.
5. **Lasso побеждает** за счёт отбора признаков: 95 ненулевых коэффициентов против 224 у Ridge,
   что снижает переобучение на коррелирующих дублях (`TotalSF`, `GrLivArea`, `TotalSF_log`).
6. **Интерпретация:** рост `TotalSF_log` на 1 SD даёт ≈ +7.5 % к цене, `OverallQual` — ≈ +4.5 %,
   `HouseAge` — ≈ −2.8 %, `LotArea_log` — ≈ +4.1 %.

## Ограничения

- Hold-out всего 286 объектов, поэтому метрики имеют заметный доверительный интервал.
- Random Forest и Gradient Boosting недообучены из-за малого объёма данных (1460 строк).
- Модель линейна по логарифму цены: сложные нелинейные взаимодействия улавливаются только
  через явно сконструированные признаки.
- `submission.csv` — бонус; прогнозы ограничены наблюдённым диапазоном цен train
  (34 900–755 000 $), чтобы линейная экстраполяция не давала нереалистичных значений.
