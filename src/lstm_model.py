import torch
import torch.nn as nn

class LSTMTextGenerator(nn.Module):
    def __init__(
            self,
            vocab_size: int,
            embed_dim: int = 128,
            hidden_dim: int = 128,
            num_layers: int = 2,
            dropout: float = 0.2,
            pad_idx: int = 0,
    ):
        super().__init__()

        self.vocab_size=vocab_size
        self.embed_dim=embed_dim
        self.hidden_dim=hidden_dim
        self.num_layers=num_layers
        self.dropout=nn.Dropout(dropout)
        self.pad_idx=pad_idx

        self.embedding=nn.Embedding(vocab_size,embed_dim, padding_idx=pad_idx)
        self.lstm=nn.LSTM(input_size=embed_dim, hidden_size=hidden_dim,num_layers=num_layers, batch_first=True,
                          dropout=dropout if num_layers>1 else 0.0)
        self.fc=nn.Linear(hidden_dim,vocab_size)
    def forward(self, x, hidden=None):
        emb=self.embedding(x)
        lstm_out, hidden = self.lstm(emb,hidden)
        lstm_out=self.dropout(lstm_out)
        logits=self.fc(lstm_out)
        return logits, hidden

    def init_hidden(self, batch_size, device):

        h_0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        c_0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        return (h_0, c_0)
    def generate(self, input_ids, max_new_tokens=20, eos_idx=None):
        self.eval()
        with torch.no_grad():
            device=input_ids.device
            hidden=self.init_hidden(1, device)
            logits, hidden= self.forward(input_ids,hidden)
            next_token= logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = input_ids.clone()
            for i in range(max_new_tokens):
                generated=torch.cat([generated,next_token],dim=1)
                if eos_idx is not None and next_token.item() == eos_idx:
                    break
                logits, hidden = self.forward(next_token, hidden)
                next_token = logits[:,-1,:].argmax(dim=-1, keepdim=True)
            return generated


vocab_size = 20004
model = LSTMTextGenerator(
    vocab_size=vocab_size,
    embed_dim=128,
    hidden_dim=128,
    num_layers=2,
    dropout=0.2,
)

print(f"Модель создана. Параметров: {sum(p.numel() for p in model.parameters()):,}")

# Тест forward
batch = torch.randint(0, vocab_size, (4, 15))  # batch=4, seq_len=15
logits, hidden = model(batch)
print(f"\nТест forward:")
print(f"  Input:  {batch.shape}")
print(f"  Output: {logits.shape}")  # [4, 15, vocab_size]
print(f"  Hidden: h={hidden[0].shape}, c={hidden[1].shape}")

# Тест generate
prefix = torch.randint(0, vocab_size, (1, 5))  # 1 пример, 5 токенов
generated = model.generate(prefix, max_new_tokens=10, eos_idx=3)
print(f"\nТест generate:")
print(f"  Prefix len: {prefix.shape[1]}")
print(f"  Generated len: {generated.shape[1]}")
print(f"  Generated ids: {generated[0].tolist()}")

print("\n✅ Этап 2 завершён! Модель работает.")
