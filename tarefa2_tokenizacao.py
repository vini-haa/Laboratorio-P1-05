"""
Tarefa 2 — Tokenização Básica

1. Importa um tokenizador pré-treinado (bert-base-multilingual-cased)
2. Converte os pares de frases (EN→DE) em listas de inteiros
3. Adiciona tokens especiais <START> e <EOS> nas frases destino (DE)
4. Aplica padding para que todas as frases tenham o mesmo comprimento
"""

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

# =============================================================================
# 1. Carregar dataset (mesmo da Tarefa 1)
# =============================================================================
SUBSET_SIZE = 1000

dataset = load_dataset("bentrevett/multi30k")
train_subset = dataset["train"].select(range(SUBSET_SIZE))

print(f"Dataset carregado: {len(train_subset)} pares de frases")

# =============================================================================
# 2. Importar tokenizador pré-treinado
# =============================================================================
tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")

# Registrar tokens especiais <START> e <EOS>
special_tokens = {"additional_special_tokens": ["<START>", "<EOS>"]}
tokenizer.add_special_tokens(special_tokens)

START_TOKEN_ID = tokenizer.convert_tokens_to_ids("<START>")
EOS_TOKEN_ID = tokenizer.convert_tokens_to_ids("<EOS>")
PAD_TOKEN_ID = tokenizer.pad_token_id

print(f"\nTokenizador: bert-base-multilingual-cased")
print(f"Tamanho do vocabulário (com tokens especiais): {len(tokenizer)}")
print(f"<START> ID: {START_TOKEN_ID}")
print(f"<EOS> ID:   {EOS_TOKEN_ID}")
print(f"[PAD] ID:   {PAD_TOKEN_ID}")


# =============================================================================
# 3. Função de tokenização dos pares de frases
# =============================================================================
def tokenize_pairs(subset, tokenizer, max_len=64):
    """
    Itera pelo subset de frases e converte os pares em listas de inteiros.

    - Frases fonte (EN): tokenizadas normalmente
    - Frases destino (DE): recebem <START> no início e <EOS> no final

    Aplica padding (preenchimento com zeros) para comprimento uniforme.

    Retorna:
        src_ids: tensor (N, max_len) — IDs das frases em inglês
        tgt_ids: tensor (N, max_len) — IDs das frases em alemão com <START> e <EOS>
    """
    src_all = []
    tgt_all = []

    for example in subset:
        # Tokenizar fonte (EN) — sem tokens especiais do BERT
        src_tokens = tokenizer.encode(example["en"], add_special_tokens=False)

        # Tokenizar destino (DE) — adicionar <START> no início e <EOS> no final
        tgt_tokens = tokenizer.encode(example["de"], add_special_tokens=False)
        tgt_tokens = [START_TOKEN_ID] + tgt_tokens + [EOS_TOKEN_ID]

        # Truncar se necessário
        src_tokens = src_tokens[:max_len]
        tgt_tokens = tgt_tokens[:max_len]

        src_all.append(src_tokens)
        tgt_all.append(tgt_tokens)

    # Aplicar padding para que todas as frases tenham o mesmo comprimento
    def pad_sequences(sequences, pad_id, max_length):
        padded = []
        for seq in sequences:
            padded_seq = seq + [pad_id] * (max_length - len(seq))
            padded.append(padded_seq)
        return padded

    # Encontrar comprimento máximo real (limitado por max_len)
    max_src = min(max(len(s) for s in src_all), max_len)
    max_tgt = min(max(len(t) for t in tgt_all), max_len)

    # Truncar novamente ao comprimento máximo encontrado e aplicar padding
    src_all = [s[:max_src] for s in src_all]
    tgt_all = [t[:max_tgt] for t in tgt_all]

    src_padded = pad_sequences(src_all, PAD_TOKEN_ID, max_src)
    tgt_padded = pad_sequences(tgt_all, PAD_TOKEN_ID, max_tgt)

    # Converter para tensores PyTorch
    src_ids = torch.tensor(src_padded, dtype=torch.long)
    tgt_ids = torch.tensor(tgt_padded, dtype=torch.long)

    return src_ids, tgt_ids


# =============================================================================
# 4. Executar tokenização
# =============================================================================
MAX_LEN = 64

src_ids, tgt_ids = tokenize_pairs(train_subset, tokenizer, max_len=MAX_LEN)

print(f"\n=== Resultado da Tokenização ===")
print(f"Shape src_ids (EN): {src_ids.shape}")
print(f"Shape tgt_ids (DE): {tgt_ids.shape}")

# Verificar tokens especiais na frase destino
print(f"\nExemplo — Frase 0:")
print(f"  EN original: {train_subset[0]['en']}")
print(f"  DE original: {train_subset[0]['de']}")
print(f"  EN IDs: {src_ids[0].tolist()}")
print(f"  DE IDs: {tgt_ids[0].tolist()}")
print(f"  DE IDs[0] == <START> ({START_TOKEN_ID}): {tgt_ids[0][0].item() == START_TOKEN_ID}")

# Encontrar posição do <EOS>
eos_positions = (tgt_ids[0] == EOS_TOKEN_ID).nonzero(as_tuple=True)[0]
if len(eos_positions) > 0:
    print(f"  <EOS> encontrado na posição: {eos_positions[0].item()}")

# Verificar padding
pad_count_src = (src_ids[0] == PAD_TOKEN_ID).sum().item()
pad_count_tgt = (tgt_ids[0] == PAD_TOKEN_ID).sum().item()
print(f"  Tokens de padding em src: {pad_count_src}")
print(f"  Tokens de padding em tgt: {pad_count_tgt}")

print(f"\nTokenização concluída com sucesso!")
print(f"  {len(src_ids)} pares tokenizados com padding uniforme.")
