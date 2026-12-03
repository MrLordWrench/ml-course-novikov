# House Prices — описание датасета

**Источник:** [Kaggle — House Prices: Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)  
**Файлы:** `data/train.csv`, `data/test.csv`  
**Предметная область:** оценка стоимости жилья (Ames, Айова, США), 2006–2010 гг.

## Размеры

| Выборка | Строк | Столбцов | Целевая переменная |
|---|---|---|---|
| train | 1460 | 81 | `SalePrice` (есть) |
| test | 1459 | 80 | `SalePrice` (нет) |

## Типы признаков

- Всего столбцов в train: **81** = `Id` + **79 признаков** + `SalePrice`.
- Числовых столбцов: **38** (включая `Id` и `SalePrice`).
- Категориальных столбцов (`object`): **43**.
- Среди 79 признаков: **36 числовых** и **43 категориальных**.

## Целевая переменная `SalePrice`

| Показатель | Значение |
|---|---|
| Среднее | 180,921.20 $ |
| Медиана | 163,000.00 $ |
| Стандартное отклонение | 79,442.50 $ |
| Минимум | 34,900 $ |
| Максимум | 755,000 $ |
| Асимметрия (skew) | 1.8829 |
| Эксцесс (kurtosis) | 6.5363 |

Распределение скошено вправо (skew ≈ 1.88), поэтому модели обучаются
на `log1p(SalePrice)`, а прогноз возвращается через `expm1`.

## Пропуски в train (19 столбцов, 7829 значений)

| Столбец | Пропусков | Доля |
|---|---|---|
| `PoolQC` | 1453 | 99.5 % |
| `MiscFeature` | 1406 | 96.3 % |
| `Alley` | 1369 | 93.8 % |
| `Fence` | 1179 | 80.8 % |
| `MasVnrType` | 872 | 59.7 % |
| `FireplaceQu` | 690 | 47.3 % |
| `LotFrontage` | 259 | 17.7 % |
| `GarageType` | 81 | 5.5 % |
| `GarageYrBlt` | 81 | 5.5 % |
| `GarageFinish` | 81 | 5.5 % |
| `GarageQual` | 81 | 5.5 % |
| `GarageCond` | 81 | 5.5 % |
| `BsmtFinType2` | 38 | 2.6 % |
| `BsmtExposure` | 38 | 2.6 % |
| `BsmtFinType1` | 37 | 2.5 % |
| `BsmtCond` | 37 | 2.5 % |
| `BsmtQual` | 37 | 2.5 % |
| `MasVnrArea` | 8 | 0.5 % |
| `Electrical` | 1 | 0.1 % |

Большинство пропусков — смысловое отсутствие объекта (нет подвала, гаража, бассейна),
а не потеря данных. Стратегии заполнения описаны в разделе 5 ноутбука.

## Баланс классов

Не применим: `SalePrice` — непрерывная величина, классов в задаче нет.

## Ключевые признаки

`OverallQual`, `GrLivArea`, `TotalBsmtSF`, `1stFlrSF`, `2ndFlrSF`, `Neighborhood`,
`YearBuilt`, `YearRemodAdd`, `GarageCars`, `GarageArea`, `FullBath`, `TotRmsAbvGrd`,
`Fireplaces`, `PoolArea`, `SaleType`, `SaleCondition`.

## Ссылки

- Kaggle: https://www.kaggle.com/c/house-prices-advanced-regression-techniques
- Описание признаков: `data/data_description.txt` (официальный файл Kaggle)
