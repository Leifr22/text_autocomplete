import re
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from collections import Counter


def load_sentiment140(raw_path):
    col_names = ['target', 'ids', 'date', 'flag', 'user', 'text']
    with open(raw_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    df = pd.DataFrame({'text': lines})
    return df


def clean_text(text: str) -> str:
    text = text.lower()

    text = re.sub(r"http\S+|www\.\S+", "", text)

    text = re.sub(r"@\w+", "", text)

    text = re.sub(r"#", "", text)

    text = re.sub(r"[^a-z0-9\s.,!?']", "", text)

    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_dataset(df):
    df = df.copy()
    df['text'] = df['text'].apply(clean_text)
    df = df[df['text'].str.split().str.len() >= 3].reset_index(drop=True)
    return df


PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"

SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]


def build_vocab(texts: pd.Series, min_freq: int = 2, max_vocab_size: int = 20000) -> dict:
    counter = Counter()
    for text in texts:
        counter.update(text.split())

    # Отбираем слова по частоте
    most_common = counter.most_common(max_vocab_size)
    filtered = [(w, c) for w, c in most_common if c >= min_freq]

    word2idx = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
    for word, _ in filtered:
        word2idx[word] = len(word2idx)

    return word2idx


def encode_text(text: str, word2idx: dict) -> list:
    unk_id = word2idx[UNK_TOKEN]
    bos_id = word2idx[BOS_TOKEN]
    eos_id = word2idx[EOS_TOKEN]

    tokens = [bos_id]
    for word in text.split():
        tokens.append(word2idx.get(word, unk_id))
    tokens.append(eos_id)
    return tokens


def split_dataset(df: pd.DataFrame, train_size=0.8, val_size=0.1, test_size=0.1, random_state=42):
    """
    Разбивает датафрейм на train, val, test.
    """
    assert abs(train_size + val_size + test_size - 1.0) < 1e-6, "Доли должны давать 1.0"

    df_train, df_temp = train_test_split(df, train_size=train_size, random_state=random_state)
    relative_val = val_size / (val_size + test_size)
    df_val, df_test = train_test_split(df_temp, train_size=relative_val, random_state=random_state)

    return (
        df_train.reset_index(drop=True),
        df_val.reset_index(drop=True),
        df_test.reset_index(drop=True),
    )


def prepare_data(
        raw_path: str,
        data_dir: str = "data",
        min_freq: int = 2,
        max_vocab_size: int = 20000,
        sample_size: int = None,
):
    os.makedirs(data_dir, exist_ok=True)

    print("Загрузка датасета...")
    df = load_sentiment140(raw_path)
    print(f"  Загружено строк: {len(df)}")

    print("Очистка текстов...")
    df = clean_dataset(df)
    print(f"  После очистки: {len(df)}")

    if sample_size and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
        print(f"  Семплировано: {len(df)}")

    df.to_csv(os.path.join(data_dir, "dataset_processed.csv"), index=False)

    print("Разбивка на train/val/test...")
    df_train, df_val, df_test = split_dataset(df)
    print(f"  Train: {len(df_train)}, Val: {len(df_val)}, Test: {len(df_test)}")

    df_train.to_csv(os.path.join(data_dir, "train.csv"), index=False)
    df_val.to_csv(os.path.join(data_dir, "val.csv"), index=False)
    df_test.to_csv(os.path.join(data_dir, "test.csv"), index=False)

    print("Построение словаря...")
    word2idx = build_vocab(df_train["text"], min_freq=min_freq, max_vocab_size=max_vocab_size)
    print(f"  Размер словаря: {len(word2idx)}")

    return df_train, df_val, df_test, word2idx