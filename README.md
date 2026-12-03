# Projeto 3 — Classificação de Cenas Aéreas (NWPU-RESISC45)

Projeto desenvolvido em Python para a disciplina de Ciência de Dados (Unidade III — Redes Neurais e Deep Learning) da Universidade de Fortaleza (Unifor). O trabalho utiliza um recorte balanceado de 10 classes do conjunto de dados NWPU-RESISC45 e compara seis experimentos obrigatórios — duas arquiteturas MLP e duas arquiteturas CNN avaliadas em duas resoluções (128×128 e 256×256 pixels).

**Equipe (Grupo A):** Alípio Rollo Júnior, Arthur Victor, José Otávio e Thiago Rabelo Cavalcante.

---

## 1. Objetivo

Investigar como a família de arquitetura (MLP vs. CNN) e a resolução espacial das imagens (128×128 vs. 256×256) afetam o desempenho de classificação de cenas aéreas e em que medida os ganhos justificam o custo computacional.

Experimentos executados (todos iniciados do zero, sem pesos pré-treinados):
- `MLP-A-128` e `MLP-B-128` (entrada RGB 128×128 convertida em vetor)
- `CNN-A-128` e `CNN-B-128` (entrada RGB 128×128)
- `CNN-A-256` e `CNN-B-256` (mesmas arquiteturas CNN com entrada RGB 256×256)

---

## 2. Dataset e Classes Utilizadas

O recorte utiliza exclusivamente 10 classes do conjunto **NWPU-RESISC45** (700 imagens RGB de 256×256 pixels por classe, totalizando **7.000 imagens**), mantidas na ordem fixa abaixo em todo o pipeline:

| ID | Pasta original | Classe |
|---:|---|---|
| 0 | `airport` | Aeroporto |
| 1 | `beach` | Praia |
| 2 | `circular_farmland` | Áreas agrícolas circulares |
| 3 | `dense_residential` | Área residencial densa |
| 4 | `desert` | Deserto |
| 5 | `forest` | Floresta |
| 6 | `harbor` | Porto |
| 7 | `mountain` | Montanha |
| 8 | `river` | Rio |
| 9 | `storage_tank` | Tanques de armazenamento |

### Como obter os dados brutos
As imagens originais não são versionadas no repositório. Para reproduzir o projeto:
1. Baixe o dataset oficial **NWPU-RESISC45** pelo catálogo do TensorFlow Datasets (`https://www.tensorflow.org/datasets/catalog/resisc45`) ou link oficial do OneDrive dos autores.
2. Extraia exclusivamente as 10 pastas listadas acima dentro de `dados/raw/NWPU-RESISC45/`.

---

## 3. Modelos Salvos (Avaliação sem Retreinar)

Como os checkpoints das MLPs ultrapassam o limite de 100 MB por arquivo do GitHub (~151 MB e ~304 MB), todos os seis modelos treinados (`melhor.keras`) e seus respectivos históricos (`historico.csv`) estão hospedados publicamente no Google Drive:

- **Download dos 6 modelos treinados:** [Pasta `modelos/` no Google Drive](https://drive.google.com/drive/folders/1DIpiK05in4fj8utLvwEd_xGrNmhJ50WC?usp=sharing)

Para avaliar os modelos sem treinar novamente, baixe as 6 subpastas e coloque-as dentro da pasta `modelos/` na raiz do projeto, mantendo a estrutura `modelos/<EXPERIMENTO>/melhor.keras`.

---

## 4. Organização do Repositório

```text
projeto3_classificacao_cenas_aereas/
├── config.py
├── gerar_paineis_artigo.py
├── requirements.txt
├── README.md
├── .gitignore
├── dados/
│   ├── raw/NWPU-RESISC45/         # Imagens originais (fora do Git)
│   └── splits/splits.csv          # Partições salvas com caminhos relativos
├── src/
│   ├── preparar_dados.py          # Inventário, hashes SHA-256, duplicatas e splits
│   ├── dataset.py                 # Pipeline tf.data, normalização e data augmentation
│   ├── modelos.py                 # Definição das arquiteturas MLP-A/B e CNN-A/B
│   ├── treinar.py                 # Treinamento, F1MacroCheckpoint e log de custos
│   ├── avaliar.py                 # Avaliação no teste, métricas e matrizes
│   └── utils.py                   # Semente global e hash SHA-256
├── modelos/                       # Checkpoints .keras e historico.csv (via Google Drive)
├── resultados/
│   ├── inventario.csv
│   ├── imagens_invalidas.csv
│   ├── duplicatas.csv
│   ├── contagens_particoes.csv
│   ├── experimentos.csv
│   ├── experimentos_backup.csv
│   ├── metricas_resumo.csv
│   ├── metricas_por_classe.csv
│   ├── previsoes_teste.csv
│   ├── seis_erros_modelo_referencia.csv
│   └── figuras/                   # Exemplos, comparação 128×256, curvas, matrizes e erros
└── docs/
    ├── artigo.pdf
    └── pitch.pdf
```

---

## 5. Preparação dos Dados e Prevenção de Vazamento

- **Integridade:** 7.000 imagens válidas, 0 arquivos inválidos, todas em RGB 256×256.
- **Duplicatas (SHA-256):** Identificados 12 arquivos com hash repetido (6 pares exatos), todos concentrados na classe `airport`, sem sobreposição entre classes.
- **Particionamento:** Caminhos ordenados antes do sorteio; divisão estratificada por classe via `GroupShuffleSplit` (semente `42`) mantendo hashes idênticos na mesma partição:
  - **Treino:** 4.890 imagens (69,86% — 489 por classe)
  - **Validação:** 1.050 imagens (15,00% — 105 por classe)
  - **Teste:** 1.060 imagens (15,14% — 106 por classe)
  *(A diferença de 1 imagem por classe em relação a 490/105/105 decorre do arredondamento interno do `GroupShuffleSplit(train_size=0.70)` sobre 700 amostras.)*
- **Pré-processamento:** Conversão para RGB, redimensionamento a partir do original e normalização para `[0, 1]` (`/255.0`). Embaralhamento e aumento de dados (espelhamento horizontal e brilho aleatório `±0.08`) aplicados **exclusivamente no conjunto de treino**.

---

## 6. Protocolo Experimental e Hardware

- **Otimizador e Perda:** `Adam` (`learning_rate = 0,001`) e `sparse_categorical_crossentropy`.
- **Lote e Parada:** `batch_size = 32`, limite de `40` épocas, parada antecipada com paciência `7` monitorando o **F1 macro de validação** (`F1MacroCheckpoint`).
- **Preservação nas CNNs:** Uso de `GlobalAveragePooling2D` antes da classificação, preservando exatamente a mesma quantidade de parâmetros entre 128×128 e 256×256 (`66.794` na CNN-A e `306.154` na CNN-B).
- **Ambiente e Hardware:** Python 3.11, TensorFlow `2.17.1`, AMD Ryzen 7 5700X (8 cores, 3.40 GHz), 64 GB RAM e Nvidia GeForce RTX 4060 (8 GB). Como o TensorFlow 2.17 no Windows nativo executa em CPU, todos os tempos refletem processamento em CPU (incluindo a validação de F1 macro ao final de cada época).

---

## 7. Resumo dos Resultados (Validação, Teste e Custo)

| Experimento | Parâmetros | Tamanho (MB) | Épocas (Melhor) | F1 Validação | Acurácia Teste | F1 Teste | Tempo Total | Tempo / Época |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|
| `MLP-A-128` | 12.585.738 | 151,05 | 32 (25) | 0,1905 | 0,2670 | 0,1885 | 415,95 s | 13,00 s |
| `MLP-B-128` | 25.302.282 | 303,66 | 8 (1) | 0,3232 | 0,3764 | 0,3299 | 194,32 s | 24,29 s |
| `CNN-A-128` | 66.794 | 0,88 | 17 (10) | 0,7745 | 0,7604 | 0,7585 | 1.269,79 s | 74,69 s |
| `CNN-B-128` | 306.154 | 3,78 | 14 (7) | 0,7745 | 0,7708 | 0,7633 | 1.283,76 s | 91,70 s |
| **`CNN-A-256`** | **66.794** | **0,88** | **33 (26)** | **0,8442** | **0,8387** | **0,8379** | **10.617,42 s** | **321,74 s** |
| `CNN-B-256` | 306.154 | 3,78 | 20 (13) | 0,8197 | 0,8047 | 0,8043 | 8.025,44 s | 401,27 s |

*Nota: Uma execução preliminar da `MLP-A-128` que colapsou na época 1 (`F1 = 0,0182`) foi registrada separadamente em `resultados/experimentos_backup.csv`.*

---

## 8. Como Executar

### 8.1. Ambiente virtual e dependências
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 8.2. Ordem de execução
```powershell
python -m src.preparar_dados
python -m src.treinar
python -m src.avaliar
python gerar_paineis_artigo.py
```
*(Para apenas avaliar os checkpoints já baixados do Google Drive, basta executar `python -m src.avaliar` e `python gerar_paineis_artigo.py`.)*

---

## 9. Referências

- CHENG, Gong; HAN, Junwei; LU, Xiaoqiang. Remote sensing image scene classification: benchmark and state of the art. *Proceedings of the IEEE*, v. 105, n. 10, p. 1865-1883, 2017. DOI: 10.1109/JPROC.2017.2675998.
- TENSORFLOW. *Image classification*. Disponível em: https://www.tensorflow.org/tutorials/images/classification.
- KERAS. *GlobalAveragePooling2D layer*. Disponível em: https://keras.io/api/layers/pooling_layers/global_average_pooling2d/.
- SCIKIT-LEARN. *Model evaluation: classification metrics*. Disponível em: https://scikit-learn.org/stable/modules/model_evaluation.html.