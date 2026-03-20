import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import sys
from data_utils import (
    load_sentiment140, clean_dataset, build_vocab,
    encode_text, split_dataset, prepare_data
)
class NextTokenDataset(Dataset):
    def __init__(self,texts,word2idx,encode_fn):
        self.samples=[]
        for text in texts:
            token_ids=encode_fn(text,word2idx)
            if len(token_ids)<3:
                continue
            self.samples.append(token_ids)
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        input_ids=torch.tensor(self.samples[idx][:-1], dtype=torch.long)
        target_ids=torch.tensor(self.samples[idx][1:], dtype=torch.long)
        return input_ids, target_ids
def collate_fn(batch,pad_idx=0):
    inputs,targets=zip(*batch)
    inputs_padded=pad_sequence(inputs, batch_first=True, padding_value=pad_idx)
    targets_padded=pad_sequence(targets, batch_first=True, padding_value=pad_idx)
    return inputs_padded, targets_padded
def create_dataloaders(df_train, df_val,df_test,word2idx, encode_fn,batch_size=256, num_workers=2):
    pad_idx=word2idx['<pad>']
    train_ds=NextTokenDataset(df_train['text'], word2idx,encode_fn)
    val_ds= NextTokenDataset(df_val['text'], word2idx, encode_fn)
    test_ds= NextTokenDataset(df_test['text'], word2idx, encode_fn)
    print(f"Dataset sizes — Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
    collate= lambda batch: collate_fn(batch, pad_idx=pad_idx)

    train_loader=DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                            collate_fn=collate, num_workers=num_workers, pin_memory=True)
    val_loader=DataLoader(val_ds, batch_size=batch_size, shuffle=True,
                          collate_fn=collate, num_workers=num_workers, pin_memory=True)
    test_loader=DataLoader(val_ds, batch_size=batch_size, shuffle=True,
                           collate_fn=collate, num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader, test_loader
sys.path.insert(0, "src")
df_train, df_val,df_test, word2idx= prepare_data(
    raw_path='C:/Users/Пользователь1/text_autocomplete/data/tweets.txt',
    data_dir='C:/Users/Пользователь1/text_autocomplete/data/',
    min_freq=2,
    max_vocab_size=20000,
    sample_size=None
)
train_loader,val_loader,test_loader= create_dataloaders(
    df_train,df_val,df_test,
    word2idx=word2idx,
    encode_fn=encode_text,
    batch_size=256,
    num_workers=0
)
inputs, targets = next(iter(train_loader))
print(f"Batch input shape:  {inputs.shape}")   # [batch_size, seq_len]
print(f"Batch target shape: {targets.shape}")   # [batch_size, seq_len]
print(f"\nПример (первый элемент батча):")
print(f"  Input:  {inputs[0][:10].tolist()}")
print(f"  Target: {targets[0][:10].tolist()}")
idx2word = {v: k for k, v in word2idx.items()}
decoded_input = [idx2word.get(i, "?") for i in inputs[0].tolist() if i != 0]
decoded_target = [idx2word.get(i, "?") for i in targets[0].tolist() if i != 0]
print(f"  Input (слова):  {' '.join(decoded_input[:10])}")
print(f"  Target (слова): {' '.join(decoded_target[:10])}")

print("\n✅ Этап 1 завершён! Данные готовы для обучения модели.")

