"""
eval_transformer_pipeline.py — запуск и замер качества предобученного трансформера distilgpt2.
"""

import sys
import time
import torch
import evaluate
import pandas as pd
from transformers import pipeline, set_seed
from data_utils import prepare_data

def evaluate_transformer(
    df,
    model_name="distilgpt2",
    max_samples=500,
    do_sample=True,
    top_k=50,
    temperature=1.0,
):
    set_seed(42)

    print(f"Загрузка модели {model_name}...")
    generator = pipeline(
        "text-generation",
        model=model_name,
        device=0 if torch.cuda.is_available() else -1,
    )
    print("Модель загружена!")

    rouge = evaluate.load("rouge")

    predictions = []
    references = []
    examples = []

    texts = df["text"].tolist()[:max_samples]


    print(f"\nПервые 5 текстов из выборки:")
    for j in range(min(5, len(texts))):
        print(f"  [{j}] '{texts[j]}' (слов: {len(texts[j].split())})")

    print(f"\nГенерация автодополнений для {len(texts)} текстов...")
    start_time = time.time()

    skipped = 0
    errors = 0
    empty_gen = 0
    processed = 0

    for i, text in enumerate(texts):
        words = text.split()

        if len(words) < 4:
            skipped += 1
            continue


        split_point = len(words) * 3 // 4
        if split_point < 1:
            split_point = 1
        num_to_generate = len(words) - split_point
        if num_to_generate < 1:
            skipped += 1
            continue

        prefix_text = " ".join(words[:split_point])
        reference_text = " ".join(words[split_point:])


        max_new_tokens = max(num_to_generate * 2, 5)

        try:
            result = generator(
                prefix_text,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                top_k=top_k,
                temperature=temperature,
                num_return_sequences=1,
                pad_token_id=generator.tokenizer.eos_token_id,
            )
            full_text = result[0]["generated_text"]


            if processed < 5:
                print(f"\n  [DEBUG {processed}]")
                print(f"    prefix:     '{prefix_text}'")
                print(f"    full_text:  '{full_text}'")
                print(f"    reference:  '{reference_text}'")


            if full_text.startswith(prefix_text):
                generated_text = full_text[len(prefix_text):].strip()
            else:
                gen_words = full_text.split()
                prefix_words = prefix_text.split()
                if len(gen_words) > len(prefix_words):
                    generated_text = " ".join(gen_words[len(prefix_words):])
                else:
                    generated_text = ""


            generated_words = generated_text.split()[:num_to_generate]
            generated_text = " ".join(generated_words)

            if processed < 5:
                print(f"    generated:  '{generated_text}'")

            processed += 1

        except Exception as e:
            errors += 1
            if errors <= 3:
                print(f"  Ошибка на примере {i}: {e}")
            continue

        if not generated_text.strip():
            empty_gen += 1
            continue

        if reference_text.strip():
            predictions.append(generated_text)
            references.append(reference_text)


        if len(examples) < 10:
            examples.append((prefix_text, generated_text, reference_text))

        # Прогресс
        if (i + 1) % 100 == 0:
            elapsed = time.time() - start_time
            print(f"  Обработано {i + 1}/{len(texts)}, "
                  f"валидных: {len(predictions)}, "
                  f"пустых: {empty_gen} ({elapsed:.0f}s)")

    elapsed = time.time() - start_time
    print(f"\nГенерация завершена за {elapsed:.0f}s")
    print(f"  Всего текстов: {len(texts)}")
    print(f"  Обработано генератором: {processed}")
    print(f"  Пропущено (короткие): {skipped}")
    print(f"  Ошибок: {errors}")
    print(f"  Пустых генераций: {empty_gen}")
    print(f"  Валидных пар: {len(predictions)}")


    if predictions and references:
        scores = rouge.compute(
            predictions=predictions,
            references=references,
            rouge_types=["rouge1", "rouge2"],
        )
        metrics = {
            "rouge1": scores["rouge1"],
            "rouge2": scores["rouge2"],
        }
    else:
        metrics = {"rouge1": 0.0, "rouge2": 0.0}

    return metrics, examples


def print_examples(examples, n=5):
    print("\n" + "=" * 60)
    print("Примеры автодополнений (distilgpt2):")
    print("=" * 60)
    for i, (prefix, generated, reference) in enumerate(examples[:n]):
        print(f"\n--- Пример {i+1} ---")
        print(f"  Prefix:     {prefix}")
        print(f"  Generated:  {generated}")
        print(f"  Reference:  {reference}")
    print("=" * 60)



sys.path.insert(0, "src")



    # === Данные ===
df_train, df_val, df_test, word2idx = prepare_data(
    raw_path="C:/Users/Пользователь1/text_autocomplete/data/tweets.txt",
    data_dir="C:/Users/Пользователь1/text_autocomplete/data",
    min_freq=2,
    max_vocab_size=20000,
    sample_size=200000,
)


print("\n" + "=" * 60)
print("Оценка distilgpt2 на валидационной выборке")
print("=" * 60)

metrics, examples = evaluate_transformer(
    df_val,
    model_name="distilgpt2",
    max_samples=500,
    do_sample=False,
    top_k=50,
    temperature=1.0,
)

print(f"\n📊 Результаты distilgpt2:")
print(f"  ROUGE-1: {metrics['rouge1']:.4f}")
print(f"  ROUGE-2: {metrics['rouge2']:.4f}")

print_examples(examples, n=5)


print("\n" + "=" * 60)
print("Сравнение моделей:")
print("=" * 60)
print(f"  LSTM       — ROUGE-1: ~0.17,  ROUGE-2: ~0.02")
print(f"  distilgpt2 — ROUGE-1: {metrics['rouge1']:.4f}, ROUGE-2: {metrics['rouge2']:.4f}")
print("=" * 60)