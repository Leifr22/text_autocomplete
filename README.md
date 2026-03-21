# Нейросеть для автодополнения текстов

## Описание
Проект решает задачу автодополнения текстов для мобильного соцсетевого приложения. Сравниваются два подхода:
- **LSTM-модель** (~5.4M параметров) — лёгкая рекуррентная сеть, обученная с нуля на датасете твитов
- **DistilGPT-2** (~82M параметров) — предобученный трансформер из HuggingFace

Модели оцениваются метриками ROUGE-1 и ROUGE-2 на задаче: по первым 3/4 текста предсказать оставшуюся 1/4.

## Результаты

| Метрика | LSTM | distilgpt2 |
|---------|------|------------|
| ROUGE-1 | **0.187** | 0.080 |
| ROUGE-2 | **0.028** | 0.012 |
| Параметры | ~5.4M | ~82M |

**Рекомендация:** для мобильного приложения лучше подходит LSTM — она в 15 раз легче и показывает более высокий ROUGE на целевых данных.

## Структура проекта
```
text-autocomplete/
├── data/                            # Датасеты (не в удаленном репозитории)
│   ├── tweets.txt                   # Исходный датасет (не в удаленном репозитории)
│   ├── dataset_processed.csv        # Очищенный датасет
│   ├── train.csv                    # Тренировочная выборка
│   ├── val.csv                      # Валидационная выборка
│   └── test.csv                     # Тестовая выборка
│
├── src/                             # Исходный код
│   ├── data_utils.py                # Загрузка, очистка данных, словарь
│   ├── next_token_dataset.py        # torch.Dataset и DataLoader
│   ├── lstm_model.py                # LSTM-модель
│   ├── eval_lstm.py                 # Замеряем ROUGE для LSTM
│   ├── lstm_train.py                # Тренируем LSTM
│   └── eval_transformer_pipeline.py # Оценка distilgpt2
│
├── configs/
│   └── config.yaml                  # Гиперпараметры проекта
│
├── models/                          # Веса обученных моделей (не в удаленном репозитории)
│
├── solution.ipynb                   # Ноутбук с решением и выводами + график
├── requirements.txt                 # Зависимости
└── README.md
```

## Данные
Датасет **sentiment140** — 1.6M коротких текстов (твитов) на английском языке.

Скачать: [ссылка из задания]. Положить в `data/tweets.txt`.

## Запуск

### Установка зависимостей
```bash
pip install -r requirements.txt
```

### Запуск через ноутбук
```bash
jupyter notebook solution.ipynb
```
Запускайте ячейки по порядку. Все этапы (загрузка данных, обучение LSTM, оценка distilgpt2, сравнение) выполняются последовательно.

### Запуск отдельных скриптов
```bash
# Этап 1 — подготовка данных
python src/next_token_dataset.py

# Этап 2 — тест модели
python src/lstm_model.py

# Этап 3 — обучение LSTM
python src/lstm_train.py

# Этап 4 — оценка distilgpt2
python src/eval_transformer_pipeline.py
```
В .py файлах используйте свою локальную директорию(там где расположен репозиторий)
## Архитектура LSTM-модели
- Embedding (128) → LSTM (128, 2 слоя) → Dropout (0.2) → Linear (vocab_size)
- Обучение: CrossEntropyLoss, Adam (lr=1e-3), gradient clipping (max_norm=5.0)
- Генерация: авторегрессивная (greedy decoding)

## Технологии
- PyTorch — модель и обучение
- HuggingFace Transformers — distilgpt2
- evaluate — метрики ROUGE
- pandas, scikit-learn — обработка данных
