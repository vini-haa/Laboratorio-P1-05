"""
Tarefa 1 — Preparando o Dataset Real (Hugging Face)

Carrega o dataset multi30k (en-de) e seleciona um subconjunto de 1.000 frases
para compor o conjunto de treinamento.
"""

from datasets import load_dataset

# =============================================================================
# 1. Carregar o dataset sugerido (multi30k: inglês-alemão)
# =============================================================================
print("Carregando dataset bentrevett/multi30k...")
dataset = load_dataset("bentrevett/multi30k")

print(f"Splits disponíveis: {list(dataset.keys())}")
print(f"Total de exemplos no split 'train': {len(dataset['train'])}")
print(f"Colunas: {dataset['train'].column_names}")

# Exibir um exemplo
print("\nExemplo de par de frases:")
exemplo = dataset["train"][0]
print(f"  EN: {exemplo['en']}")
print(f"  DE: {exemplo['de']}")

# =============================================================================
# 2. Selecionar subconjunto de 1.000 frases
# =============================================================================
SUBSET_SIZE = 1000

train_subset = dataset["train"].select(range(SUBSET_SIZE))

print(f"\nSubconjunto selecionado: {len(train_subset)} pares de frases")
print("\nPrimeiros 5 pares:")
for i in range(5):
    print(f"  [{i}] EN: {train_subset[i]['en']}")
    print(f"       DE: {train_subset[i]['de']}")
    print()

print(f"Dataset pronto! {SUBSET_SIZE} pares (EN → DE) para treinamento.")
