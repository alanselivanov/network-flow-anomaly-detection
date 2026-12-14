# Пилот Isolation Forest с глобальным порогом

Пилот использует готовые Parquet исправленного CSE-CIC-IDS2018. В нём проверяется путь от подготовки выборок до сохранённой модели, порога и метрик на `dev`. Выборка `test` зарезервирована для итогового эксперимента.

## Как повторить прогон

Команды выполняются в PowerShell из корня проекта. Создание `.venv` требуется только при первом запуске.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r pilot/requirements.txt
.\.venv\Scripts\python.exe pilot_isolation_forest.py --output pilot/repeat
```

Команда использует существующие файлы из `data/prepared/2018_corrected`. Если этой папки ещё нет, сначала необходимо выполнить подготовку из [основной инструкции](../README.md).

Можно сверить контрольные суммы метрик и предсказаний повторного прогона.

```powershell
Get-FileHash pilot/results/metrics.json, pilot/repeat/metrics.json
Get-FileHash pilot/results/predictions.csv, pilot/repeat/predictions.csv
```

## Что делает код

1. Берёт 50 000 нормальных потоков из `train`, 50 000 нормальных потоков из `calibration` и 100 000 размеченных нормальных потоков и атак из `dev`. Строки отбираются по хешу имени исходного CSV, номера строки и seed 42. На `dev` отбор идёт совместно для обоих классов, без балансировки.
2. Обучает Isolation Forest с 200 деревьями и 256 наблюдениями на дерево. Использует восемь числовых признаков из `audit/flow_schema.json`.
3. Вычисляет оценку аномальности как `-score_samples`. Выбирает один порог по нормальной калибровочной выборке с бюджетом 1% алертов. Алерт срабатывает при строгом превышении порога.
4. Считает FPR, Recall, Precision, F1, ROC-AUC и Average Precision (AP) на `dev`. AP суммирует Precision по приростам Recall и используется здесь для оценки качества ранжирования на PR-кривой. Отдельно сохраняются обнаружения и пропуски по типам атак.

[Документация Isolation Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html#sklearn.ensemble.IsolationForest.score_samples) · [Определение Average Precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)

## Где посмотреть результат

| Файл | Содержание |
|---|---|
| `results/metrics.json` | Состав и контрольные суммы подвыборок, настройки модели, порог, матрица ошибок и метрики. |
| `results/predictions.csv` | Оценка и алерт для каждой строки `dev`, исходная метка, имя CSV и номер строки. |
| `results/model.joblib` | Обученная модель, порядок признаков и порог. Скрипт заново загружает модель и сверяет оценки. |

Оригинальный прогон сохранён в `pilot/results`. Результаты относятся к одной выборке `dev` и одному seed.

## Результат прогона

Глобальный порог — **0,705163**. На калибровке сработало 500 алертов на 50 000 нормальных потоков, то есть ровно 1%. На `dev` получились 74 657 верно пропущенных нормальных потоков, 652 ложные тревоги, 24 691 пропуск атаки и 0 обнаружений.

| Метрика на dev | Значение |
|---|---:|
| FPR | 0,87% |
| Recall | 0% |
| Precision | 0% |
| F1 | 0 |
| ROC-AUC | 0,6892 |
| Average Precision | 0,3144 |

Все атаки в подвыборке `dev` относятся к DoS Hulk. Максимальный score этого класса составил 0,486089, ниже порога 0,705163. Метрики описывают пилот на одном дне `dev`.
