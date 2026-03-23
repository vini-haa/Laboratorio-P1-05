"""
Tarefa 4 — A Prova de Fogo (Overfitting Test)

Força o modelo a decorar um conjunto ínfimo de dados (8 frases) para provar
que os gradientes estão fluindo corretamente.

1. Treina o modelo em apenas 8 frases por muitas épocas (overfitting intencional)
2. Usa o Loop Auto-regressivo para gerar a tradução de uma frase do treino
3. O modelo deve reproduzir a tradução exata (ou muito próxima), demonstrando
   que a arquitetura assimilou o padrão matricial com sucesso
"""

import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoTokenizer
from transformer_model import Transformer

# =============================================================================
# Configuração
# =============================================================================
OVERFIT_SIZE = 8       # Conjunto ínfimo para forçar memorização
MAX_LEN = 64
EPOCHS = 200           # Muitas épocas para garantir overfitting
LEARNING_RATE = 1e-3

D_MODEL = 128
NUM_HEADS = 4
D_FF = 512
N_LAYERS = 2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Dispositivo: {device}")

# =============================================================================
# Carregar dataset e tokenizador
# =============================================================================
print("\n1. Carregando dataset e tokenizador...")
dataset = load_dataset("bentrevett/multi30k")
overfit_subset = dataset["train"].select(range(OVERFIT_SIZE))

tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")
special_tokens = {"additional_special_tokens": ["<START>", "<EOS>"]}
tokenizer.add_special_tokens(special_tokens)

START_TOKEN_ID = tokenizer.convert_tokens_to_ids("<START>")
EOS_TOKEN_ID = tokenizer.convert_tokens_to_ids("<EOS>")
PAD_TOKEN_ID = tokenizer.pad_token_id
VOCAB_SIZE = len(tokenizer)

# Exibir as frases que o modelo vai memorizar
print(f"\nFrases para memorização ({OVERFIT_SIZE} pares):")
for i, ex in enumerate(overfit_subset):
    print(f"  [{i}] EN: {ex['en']}")
    print(f"       DE: {ex['de']}")

# Tokenizar
src_all = []
tgt_all = []

for example in overfit_subset:
    src_tokens = tokenizer.encode(example["en"], add_special_tokens=False)[:MAX_LEN]
    tgt_tokens = tokenizer.encode(example["de"], add_special_tokens=False)
    tgt_tokens = [START_TOKEN_ID] + tgt_tokens + [EOS_TOKEN_ID]
    tgt_tokens = tgt_tokens[:MAX_LEN]
    src_all.append(src_tokens)
    tgt_all.append(tgt_tokens)

max_src = max(len(s) for s in src_all)
max_tgt = max(len(t) for t in tgt_all)

src_padded = [s + [PAD_TOKEN_ID] * (max_src - len(s)) for s in src_all]
tgt_padded = [t + [PAD_TOKEN_ID] * (max_tgt - len(t)) for t in tgt_all]

src_ids = torch.tensor(src_padded, dtype=torch.long).to(device)
tgt_ids = torch.tensor(tgt_padded, dtype=torch.long).to(device)

print(f"\n   src shape: {src_ids.shape}, tgt shape: {tgt_ids.shape}")

# =============================================================================
# Instanciar modelo, loss e otimizador
# =============================================================================
print(f"\n2. Instanciando Transformer para overfitting...")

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

criterion = nn.CrossEntropyLoss(ignore_index=PAD_TOKEN_ID)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# =============================================================================
# Treinamento de Overfitting (todas as frases em um único batch)
# =============================================================================
print(f"\n{'='*60}")
print(f"OVERFITTING TEST — {EPOCHS} épocas em {OVERFIT_SIZE} frases")
print(f"{'='*60}\n")

tgt_input = tgt_ids[:, :-1]
tgt_target = tgt_ids[:, 1:]

for epoch in range(1, EPOCHS + 1):
    model.train()

    logits = model(src_ids, tgt_input)
    logits_flat = logits.reshape(-1, VOCAB_SIZE)
    target_flat = tgt_target.reshape(-1)

    loss = criterion(logits_flat, target_flat)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 20 == 0 or epoch == 1:
        print(f"Época {epoch:03d}/{EPOCHS} — Loss: {loss.item():.4f}")

print(f"\nLoss final: {loss.item():.6f}")


# =============================================================================
# Loop Auto-Regressivo (Inferência / Geração)
# Baseado na Tarefa 4 do Lab 04 (generate_next_token + loop auto-regressivo)
# =============================================================================
def greedy_decode(model, src, start_token_id, eos_token_id, max_len=50):
    """
    Loop auto-regressivo: gera a tradução token a token.

    A cada passo:
      1. Passa src pelo Encoder
      2. Passa a sequência gerada até agora pelo Decoder
      3. Pega o token com maior probabilidade (argmax) na última posição
      4. Adiciona ao output e repete até gerar <EOS> ou atingir max_len
    """
    model.eval()
    with torch.no_grad():
        src_mask = model.create_src_mask(src)
        encoder_out = model.encode(src, src_mask)

        # Iniciar com token <START>
        generated = torch.tensor([[start_token_id]], dtype=torch.long, device=src.device)

        for _ in range(max_len):
            tgt_mask = model.create_tgt_mask(generated)
            decoder_out = model.decode(generated, encoder_out, tgt_mask, src_mask)
            logits = model.output_projection(decoder_out)

            # Pegar o token com maior probabilidade na última posição
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)

            # Parar se gerou <EOS>
            if next_token.item() == eos_token_id:
                break

    return generated.squeeze(0).tolist()


# =============================================================================
# Prova de Fogo: traduzir frases do conjunto de treino
# =============================================================================
print(f"\n{'='*60}")
print(f"PROVA DE FOGO — Tradução auto-regressiva")
print(f"{'='*60}")

# Testar com as primeiras 3 frases do conjunto de overfitting
for idx in range(min(3, OVERFIT_SIZE)):
    src_sentence = overfit_subset[idx]["en"]
    tgt_expected = overfit_subset[idx]["de"]

    # Pegar a frase fonte tokenizada
    src_input = src_ids[idx].unsqueeze(0)

    # Gerar tradução auto-regressivamente
    generated_ids = greedy_decode(model, src_input, START_TOKEN_ID, EOS_TOKEN_ID, max_len=max_tgt + 10)

    # Decodificar IDs para texto
    # Remover <START> e <EOS> se presentes
    output_ids = []
    for token_id in generated_ids:
        if token_id == START_TOKEN_ID:
            continue
        if token_id == EOS_TOKEN_ID:
            break
        output_ids.append(token_id)

    generated_text = tokenizer.decode(output_ids, skip_special_tokens=True)

    # Exibir resultado
    print(f"\n--- Frase {idx + 1} ---")
    print(f"  Entrada (EN):         {src_sentence}")
    print(f"  Esperado (DE):        {tgt_expected}")
    print(f"  Gerado pelo modelo:   {generated_text}")

    # Verificar se a tradução é exata ou próxima
    if generated_text.strip().lower() == tgt_expected.strip().lower():
        print(f"  Resultado: EXATO!")
    else:
        # Calcular similaridade simples (palavras em comum)
        expected_words = set(tgt_expected.lower().split())
        generated_words = set(generated_text.lower().split())
        if expected_words and generated_words:
            overlap = len(expected_words & generated_words) / len(expected_words) * 100
            print(f"  Similaridade: {overlap:.0f}% das palavras esperadas")

print(f"\n{'='*60}")
print("CONCLUSÃO: Se as traduções são exatas ou muito próximas,")
print("isso prova que os gradientes fluem corretamente e a")
print("arquitetura do Transformer consegue assimilar (memorizar)")
print("padrões matriciais com sucesso.")
print(f"{'='*60}")
