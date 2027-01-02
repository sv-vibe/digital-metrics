# Документация digital-metrics

[English](./README.md) · **Русский** · [Latviešu](./README.lv.md)

Полная документация к [`digital-metrics`](../README.ru.md).

## Руководства

| Документ | Содержание |
|---|---|
| [Начало работы](getting-started.ru.md) | Установка и extras, схема входных DataFrame, валидация, быстрый старт |
| [Калибровка порогов уверенности](calibration.ru.md) | Калибровка на валидации, пороги по классам и единый глобальный порог |
| [Стратегии сопоставления рамок](matching.ru.md) | `ultralytics` / `greedy` / `iou_prior` / `hungarian` и когда какую выбирать |
| [Предобработка предсказаний](preprocessing.ru.md) | Фильтрация по уверенности и кастомный NMS перед подсчётом метрик |
| [Транслитерированные метки модели](transliteration.ru.md) | Восстановление кириллических меток эталона по транслиту модели |
| [Воспроизведение метрик YOLO](yolo-parity.ru.md) | Контракты backend: сопоставление, AP и точные счётчики |
| [Внешние бэкенды метрик](backends.ru.md) | Бэкенды `ultralytics` / `torchmetrics` и `Evaluation(backend=...)` |
| [Инференс YOLO](inference.ru.md) | Генерация предсказаний из весов через `predict_to_dataframe` |
| [Результаты](outputs.ru.md) | Поля `Metrics`, дашборды Excel, графики CI, аудит ошибок |
| [Трекинг экспериментов (ClearML)](tracking.ru.md) | Зеркалирование прогона в задачу ClearML |
| [Справочник по API](api-reference.ru.md) | Конструктор `Evaluation`, группирующие конфиги, атрибуты после вызова |

## Справочные материалы

| Документ | Содержание |
|---|---|
| [Определения метрик](metrics-definitions.ru.md) | IoU / TP / FP / FN, mAP, методы интегрирования AP, отличия от YOLO |
| [Почему P/R/F1 расходится с mAP](why_prf1_differs.ru.md) | Рабочая точка против огибающей COCO, с графиком и пояснением |
| [Changelog](../CHANGELOG.md) | История релизов |

[Архитектурные решения](adr/README.md) и [план сопровождения и проверки](plans/current-state.md).

[Общая оценка и сравнение моделей](shared-evaluation.ru.md)
