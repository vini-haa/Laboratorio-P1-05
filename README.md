# Laboratório Técnico 05 — Treinamento Fim-a-Fim do Transformer

Projeto desenvolvido para entrega da atividade do Laboratório 05 da disciplina de Deep Learning, referente à Unidade I do curso no iCEV — Instituto de Ensino Superior.

## Objetivo

Instanciar o modelo Transformer construído nos laboratórios anteriores, conectá-lo a um dataset real do Hugging Face e implementar o loop de treinamento completo (Forward, Loss, Backward, Step), provando que a arquitetura consegue aprender ao forçar a função de perda (Loss) a cair ao longo das épocas.

## Estrutura do Projeto

| Arquivo | Descrição |
|---|---|
| `tarefa1_dataset.py` | Carregamento do dataset multi30k (Hugging Face) e seleção de 1.000 frases |
| `tarefa2_tokenizacao.py` | Tokenização com AutoTokenizer, adição de tokens especiais e padding |
| `transformer_model.py` | Modelo Transformer completo em PyTorch (nn.Module), baseado na arquitetura do Lab 04 |
| `tarefa3_training.py` | Loop de treinamento com Adam e CrossEntropyLoss por 20 épocas |
| `tarefa4_overfitting.py` | Teste de overfitting em 8 frases com geração auto-regressiva |

## Tecnologias Utilizadas

- Python
- PyTorch
- Hugging Face (datasets, transformers)
- NumPy

## Uso de IA Generativa

Foi utilizada IA generativa (Claude — Anthropic) como ferramenta de apoio para esclarecer dúvidas pontuais durante o desenvolvimento, principalmente nas tarefas de manipulação do dataset (Tarefa 1) e tokenização (Tarefa 2). A ferramenta auxiliou no levantamento de dúvidas específicas sobre integração das bibliotecas do Hugging Face e estruturação do pipeline de dados.

## Autor

Atividade desenvolvida como parte do curso de graduação no iCEV — Instituto de Ensino Superior.
