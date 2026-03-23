"""
Tarefa 3 — O Motor de Otimização (Training Loop)

1. Instancia o Transformer com dimensões viáveis (d_model=128, h=4, N=2)
2. Define CrossEntropyLoss com ignore_index para padding
3. Define o otimizador Adam
4. Loop de treinamento por 20 epochs com Forward, Loss, Backward, Step
"""

import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoTokenizer
from transformer_model import Transformer

# =============================================================================
# Configuração
# =============================================================================
SUBSET_SIZE = 1000
MAX_LEN = 64
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 1e-3

# Hiperparâmetros do modelo (dimensões viáveis para CPU)
D_MODEL = 128
NUM_HEADS = 4
D_FF = 512
N_LAYERS = 2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Dispositivo: {device}")

# =============================================================================
# Carregar e tokenizar dataset (reutiliza lógica da Tarefa 1 e 2)
# =============================================================================
print("\n1. Carregando dataset multi30k...")
dataset = load_dataset("bentrevett/multi30k")
train_subset = dataset["train"].select(range(SUBSET_SIZE))

print("2. Carregando tokenizador...")
tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")
special_tokens = {"additional_special_tokens": ["<START>", "<EOS>"]}
tokenizer.add_special_tokens(special_tokens)

START_TOKEN_ID = tokenizer.convert_tokens_to_ids("<START>")
EOS_TOKEN_ID = tokenizer.convert_tokens_to_ids("<EOS>")
PAD_TOKEN_ID = tokenizer.pad_token_id
VOCAB_SIZE = len(tokenizer)

print(f"   Vocab size: {VOCAB_SIZE}")
print(f"   PAD ID: {PAD_TOKEN_ID}, START ID: {START_TOKEN_ID}, EOS ID: {EOS_TOKEN_ID}")

# Tokenizar todos os pares
print("3. Tokenizando pares de frases...")
src_all = []
tgt_all = []

for example in train_subset:
    src_tokens = tokenizer.encode(example["en"], add_special_tokens=False)[:MAX_LEN]
    tgt_tokens = tokenizer.encode(example["de"], add_special_tokens=False)
    tgt_tokens = [START_TOKEN_ID] + tgt_tokens + [EOS_TOKEN_ID]
    tgt_tokens = tgt_tokens[:MAX_LEN]
    src_all.append(src_tokens)
    tgt_all.append(tgt_tokens)

# Padding
max_src = max(len(s) for s in src_all)
max_tgt = max(len(t) for t in tgt_all)

src_padded = [s + [PAD_TOKEN_ID] * (max_src - len(s)) for s in src_all]
tgt_padded = [t + [PAD_TOKEN_ID] * (max_tgt - len(t)) for t in tgt_all]

src_ids = torch.tensor(src_padded, dtype=torch.long)
tgt_ids = torch.tensor(tgt_padded, dtype=torch.long)

print(f"   src shape: {src_ids.shape}, tgt shape: {tgt_ids.shape}")

# Criar DataLoader
from torch.utils.data import TensorDataset, DataLoader

dataset_tensor = TensorDataset(src_ids, tgt_ids)
dataloader = DataLoader(dataset_tensor, batch_size=BATCH_SIZE, shuffle=True)

print(f"   Batches por época: {len(dataloader)}")

# =============================================================================
# 1. Instanciar o modelo Transformer
# =============================================================================
print(f"\n4. Instanciando Transformer (d_model={D_MODEL}, h={NUM_HEADS}, N={N_LAYERS})...")

model = Transformer(
    src_vocab_size=VOCAB_SIZE,
    tgt_vocab_size=VOCAB_SIZE,
    d_model=D_MODEL,
    num_heads=NUM_HEADS,
    d_ff=D_FF,
    n_layers=N_LAYERS,
    max_len=MAX_LEN + 10,
    pad_idx=PAD_TOKEN_ID
).to(device)

total_params = sum(p.numel() for p in model.parameters())
print(f"   Total de parâmetros: {total_params:,}")

# =============================================================================
# 2. Função de Perda — CrossEntropyLoss (ignore_index para padding)
# =============================================================================
criterion = nn.CrossEntropyLoss(ignore_index=PAD_TOKEN_ID)

# =============================================================================
# 3. Otimizador Adam (mesmo do paper original)
# =============================================================================
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# =============================================================================
# 4. Loop de Treinamento (20 epochs)
# =============================================================================
print(f"\n{'='*60}")
print(f"INÍCIO DO TREINAMENTO — {EPOCHS} epochs")
print(f"{'='*60}\n")

loss_history = []

for epoch in range(1, EPOCHS + 1):
    model.train()
    epoch_loss = 0.0
    num_batches = 0

    for src_batch, tgt_batch in dataloader:
        src_batch = src_batch.to(device)
        tgt_batch = tgt_batch.to(device)

        # Input do decoder: tgt[:-1] (deslocado — sem o último token)
        tgt_input = tgt_batch[:, :-1]
        # Target real: tgt[1:] (deslocado — sem o primeiro token <START>)
        tgt_target = tgt_batch[:, 1:]

        # Forward pass
        logits = model(src_batch, tgt_input)

        # Reshape para CrossEntropyLoss: (batch*seq_len, vocab_size) vs (batch*seq_len,)
        logits_flat = logits.reshape(-1, VOCAB_SIZE)
        target_flat = tgt_target.reshape(-1)

        # Calcular Loss
        loss = criterion(logits_flat, target_flat)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Atualizar pesos (WQ, WK, WV, etc.)
        optimizer.step()

        epoch_loss += loss.item()
        num_batches += 1

    avg_loss = epoch_loss / num_batches
    loss_history.append(avg_loss)

    print(f"Época {epoch:02d}/{EPOCHS} — Loss: {avg_loss:.4f}")

# =============================================================================
# Resultado Final
# =============================================================================
print(f"\n{'='*60}")
print(f"TREINAMENTO CONCLUÍDO")
print(f"{'='*60}")
print(f"Loss inicial (época 1):  {loss_history[0]:.4f}")
print(f"Loss final   (época {EPOCHS}): {loss_history[-1]:.4f}")
print(f"Redução total: {loss_history[0] - loss_history[-1]:.4f}")
print(f"O Loss caiu: {'SIM ✓' if loss_history[-1] < loss_history[0] else 'NÃO'}")

# Salvar modelo para a Tarefa 4
torch.save(model.state_dict(), "transformer_trained.pth")
print(f"\nModelo salvo em 'transformer_trained.pth'")

# Salvar histórico de loss
torch.save({
    "loss_history": loss_history,
    "tokenizer_name": "bert-base-multilingual-cased",
    "vocab_size": VOCAB_SIZE,
    "d_model": D_MODEL,
    "num_heads": NUM_HEADS,
    "d_ff": D_FF,
    "n_layers": N_LAYERS,
    "max_len": MAX_LEN,
    "pad_idx": PAD_TOKEN_ID,
    "start_idx": START_TOKEN_ID,
    "eos_idx": EOS_TOKEN_ID,
}, "training_config.pth")
print("Configuração salva em 'training_config.pth'")
