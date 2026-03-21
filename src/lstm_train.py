import os
import sys
import time
import yaml
import torch
import torch.nn as nn

from eval_lstm import evaluate_rouge, print_examples
from data_utils import prepare_data, encode_text
from next_token_dataset import create_dataloaders
from lstm_model import LSTMTextGenerator
def load_config(config_path="C:/Users/Пользователь1/text_autocomplete/configs/config.yaml"):
    with open(config_path,'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def train_one_epoch(model, train_loader, criterion, optimizer, device):

    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        logits, _ = model(inputs)

        loss = criterion(
            logits.view(-1, logits.size(-1)),
            targets.view(-1),
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        if (batch_idx + 1) % 500 == 0:
            avg = total_loss / num_batches
            print(f"    Batch {batch_idx + 1}/{len(train_loader)}, Loss: {avg:.4f}")

    return total_loss / num_batches


def validate_loss(model, val_loader, criterion, device):

    model.eval()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            logits, _ = model(inputs)
            loss = criterion(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )
            total_loss += loss.item()
            num_batches += 1

    return total_loss / num_batches
def train_model(model, train_loader, val_loader, word2idx, idx2word, device, cfg):
    train_cfg=cfg['training']
    num_epochs=train_cfg['num_epochs']
    lr = train_cfg['lr']
    save_dir = train_cfg["save_dir"]
    rouge_every = train_cfg["rouge_every"]
    rouge_max_samples = train_cfg["rouge_max_samples"]

    os.makedirs(save_dir, exist_ok=True)

    pad_idx=word2idx["<pad>"]
    criterion=nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer=torch.optim.Adam(model.parameters(), lr=lr)
    model=model.to(device)


    history = {
        "train_loss": [],
        "val_loss": [],
        "rouge1": [],
        "rouge2": [],
    }

    best_val_loss = float("inf")

    print(f"Обучение на {device}, эпох: {num_epochs}, lr: {lr}")
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    print("=" * 60)

    for epoch in range(1,num_epochs+1):
        start_time=time.time()
        train_loss=train_one_epoch(model, train_loader, criterion, optimizer, device)

        val_loss= validate_loss(model, val_loader, criterion, device)
        if epoch % rouge_every == 0 or epoch == num_epochs:
            rouge_metrics, examples = evaluate_rouge(
                model, val_loader, idx2word, word2idx, device,
                max_samples=rouge_max_samples,
            )
            rouge1 = rouge_metrics["rouge1"]
            rouge2 = rouge_metrics["rouge2"]
            print_examples(examples, n=3)
        else:
            rouge1 = 0.0
            rouge2 = 0.0

        elapsed = time.time() - start_time

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["rouge1"].append(rouge1)
        history["rouge2"].append(rouge2)

        print(f"\nEpoch {epoch}/{num_epochs} ({elapsed:.0f}s)")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss:   {val_loss:.4f}")
        if rouge1 > 0:
            print(f"  ROUGE-1:    {rouge1:.4f}")
            print(f"  ROUGE-2:    {rouge2:.4f}")
        print("-" * 60)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = os.path.join(save_dir, "lstm_best.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "word2idx": word2idx,
            }, save_path)
            print(f"  Лучшая модель сохранена → {save_path}")

    print("\n" + "=" * 60)
    print(f"Обучение завершено. Лучший val_loss: {best_val_loss:.4f}")
    print("=" * 60)

    return history


sys.path.insert(0, "src")




cfg = load_config("C:/Users/Пользователь1/text_autocomplete/configs/config.yaml")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


data_cfg = cfg["data"]
df_train, df_val, df_test, word2idx = prepare_data(
    raw_path=data_cfg["raw_path"],
    data_dir=data_cfg["data_dir"],
    min_freq=data_cfg["min_freq"],
    max_vocab_size=data_cfg["max_vocab_size"],
    sample_size=data_cfg["sample_size"],
)

idx2word = {v: k for k, v in word2idx.items()}

dl_cfg = cfg["dataloader"]
train_loader, val_loader, test_loader = create_dataloaders(
    df_train, df_val, df_test,
    word2idx=word2idx,
    encode_fn=encode_text,
    batch_size=dl_cfg["batch_size"],
    num_workers=dl_cfg["num_workers"],
)


model_cfg = cfg["model"]
model = LSTMTextGenerator(
    vocab_size=len(word2idx),
    embed_dim=model_cfg["embed_dim"],
    hidden_dim=model_cfg["hidden_dim"],
    num_layers=model_cfg["num_layers"],
    dropout=model_cfg["dropout"],
    pad_idx=word2idx["<pad>"],
)

print(f"Параметров модели: {sum(p.numel() for p in model.parameters()):,}")


history = train_model(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    word2idx=word2idx,
    idx2word=idx2word,
    device=device,
    cfg=cfg,
)

