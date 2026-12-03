# Паспорт данных: Telco Customer Churn

**Источник:** Kaggle, Telco Customer Churn — https://www.kaggle.com/datasets/blastchar/telco-customer-churn  
**Файл:** `data/telco_churn.csv`  
**Модуль:** 3, ансамблевые методы  
**Автор отчёта:** Новиков Евгений Владимирович, группа АСОиУбз-23-1  
**Дата:** 2026-12-03

**1. Размер и структура**

- Строк: **7043**, столбцов: **21**.
- `customerID` — уникальный идентификатор (пропусков и дублей нет).
- Признаков: **19** (3 числовых + 16 категориальных), плюс идентификатор и целевая переменная.
- Числовые: `tenure`, `MonthlyCharges`, `TotalCharges`.
- Категориальные: `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`.

**2. Целевая переменная `Churn`**

| Класс | Количество | Доля |
|---|---:|---:|
| No (остался) | 5174 | 73.46% |
| Yes (ушёл) | 1869 | 26.54% |

Дисбаланс умеренный (примерно 3:1), поэтому основная метрика — ROC-AUC, а Accuracy интерпретируется с осторожностью.

**3. Пропуски и качество**

- Явных `NaN` в исходном файле нет.
- В `TotalCharges` **11** пустых строк (пробелы) — они появляются у клиентов с `tenure = 0`. После `pd.to_numeric(..., errors="coerce")` они превращаются в `NaN` и заполняются медианой.
- Дублей по `customerID` нет: 0.

**4. Доли оттока по сегментам**

| Contract | Доля оттока |
|---|---:|
| Month-to-month | 42.71% |
| One year | 11.27% |
| Two year | 2.83% |

| InternetService | Доля оттока |
|---|---:|
| DSL | 18.96% |
| Fiber optic | 41.89% |
| No | 7.40% |

**5. Типы столбцов**

| Столбец | dtype | Уникальных | Пропусков |
|---|---|---:|---:|
| `customerID` | `str` | 7043 | 0 |
| `gender` | `str` | 2 | 0 |
| `SeniorCitizen` | `int64` | 2 | 0 |
| `Partner` | `str` | 2 | 0 |
| `Dependents` | `str` | 2 | 0 |
| `tenure` | `int64` | 73 | 0 |
| `PhoneService` | `str` | 2 | 0 |
| `MultipleLines` | `str` | 3 | 0 |
| `InternetService` | `str` | 3 | 0 |
| `OnlineSecurity` | `str` | 3 | 0 |
| `OnlineBackup` | `str` | 3 | 0 |
| `DeviceProtection` | `str` | 3 | 0 |
| `TechSupport` | `str` | 3 | 0 |
| `StreamingTV` | `str` | 3 | 0 |
| `StreamingMovies` | `str` | 3 | 0 |
| `Contract` | `str` | 3 | 0 |
| `PaperlessBilling` | `str` | 2 | 0 |
| `PaymentMethod` | `str` | 4 | 0 |
| `MonthlyCharges` | `float64` | 1585 | 0 |
| `TotalCharges` | `str` | 6531 | 0 |
| `Churn` | `str` | 2 | 0 |
