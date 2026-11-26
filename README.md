# Projeto 3 — Classificação de Cenas Aéreas (NWPU-RESISC45)

Projeto desenvolvido em Python para classificação de imagens de sensoriamento remoto utilizando redes neurais artificiais. O trabalho utiliza um recorte de 10 classes do conjunto de dados NWPU-RESISC45 e compara seis experimentos: dois modelos MLP e quatro modelos CNN, considerando as resoluções de 128×128 e 256×256 pixels.

O projeto contempla inventário e inspeção das imagens, identificação de duplicatas, divisão dos dados, treinamento, avaliação, geração de métricas, matrizes de confusão, curvas de aprendizagem e previsões.

## 1. Objetivo

Desenvolver e comparar diferentes arquiteturas de redes neurais para classificação automática de cenas aéreas, analisando o desempenho dos modelos em diferentes resoluções de imagem.

Foram utilizados seis experimentos:

- MLP-A-128
- MLP-B-128
- CNN-A-128
- CNN-B-128
- CNN-A-256
- CNN-B-256

Todos os modelos foram treinados sem utilização de pesos pré-treinados.

## 2. Classes utilizadas

O projeto utiliza 10 classes do conjunto NWPU-RESISC45:

| Identificador | Classe |
|---|---|
| `airport` | Aeroporto |
| `beach` | Praia |
| `circular_farmland` | Áreas agrícolas circulares |
| `dense_residential` | Área residencial densa |
| `desert` | Deserto |
| `forest` | Floresta |
| `harbor` | Porto |
| `mountain` | Montanha |
| `river` | Rio |
| `storage_tank` | Tanques de armazenamento |

Foram utilizadas 7.000 imagens, correspondendo a 700 imagens por classe.

## 3. Tecnologias utilizadas

- Python 3.11
- TensorFlow 2.17.1
- NumPy
- Pandas
- Pillow
- Matplotlib
- Seaborn
- Scikit-learn

O desenvolvimento e a execução foram realizados no Visual Studio Code, em ambiente virtual Python.

## 4. Organização do projeto

```text
projeto3_classificacao_cenas_aereas/
│
├── config.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── dados/
│   ├── raw/
│   │   └── NWPU-RESISC45/
│   │       ├── airport/
│   │       ├── beach/
│   │       ├── circular_farmland/
│   │       ├── dense_residential/
│   │       ├── desert/
│   │       ├── forest/
│   │       ├── harbor/
│   │       ├── mountain/
│   │       ├── river/
│   │       └── storage_tank/
│   │
│   └── splits/
│       └── splits.csv
│
├── src/
│   ├── __init__.py
│   ├── preparar_dados.py
│   ├── dataset.py
│   ├── modelos.py
│   ├── treinar.py
│   ├── avaliar.py
│   └── utils.py
│
├── modelos/
│   ├── MLP-A-128/
│   ├── MLP-B-128/
│   ├── CNN-A-128/
│   ├── CNN-B-128/
│   ├── CNN-A-256/
│   └── CNN-B-256/
│
├── resultados/
│   ├── inventario.csv
│   ├── duplicatas.csv
│   ├── contagens_particoes.csv
│   ├── experimentos.csv
│   ├── metricas_resumo.csv
│   ├── metricas_por_classe.csv
│   ├── previsoes_teste.csv
│   ├── resultados_finais.csv
│   ├── seis_erros_modelo_referencia.csv
│   └── figuras/
│
└── docs/
    └── LEIA-ME-ENTREGAS.md
```

Os arquivos de históricos e modelos treinados ficam dentro das respectivas pastas em `modelos/`. Os gráficos e matrizes de confusão ficam em `resultados/figuras/`.

**Observação sobre os dados:** o conjunto bruto de imagens deve ser obtido separadamente, respeitando as condições de acesso e distribuição do dataset. Para reproduzir os experimentos, organize as dez pastas de classes dentro de `dados/raw/NWPU-RESISC45/`.

## 5. Preparação dos dados

A preparação foi realizada pelo módulo `src.preparar_dados`.

Foram obtidos os seguintes resultados:

| Informação | Quantidade |
|---|---:|
| Imagens válidas | 7.000 |
| Imagens inválidas | 0 |
| Classes | 10 |
| Imagens por classe | 700 |
| Grupos de arquivos com hashes duplicados | 12 |

A divisão dos dados foi realizada de forma estratificada, utilizando a semente aleatória 42.

| Partição | Imagens | Percentual |
|---|---:|---:|
| Treinamento | 4.890 | 69,86% |
| Validação | 1.050 | 15,00% |
| Teste | 1.060 | 15,14% |
| **Total** | **7.000** | **100%** |

A pequena diferença em relação à proporção exata de 70/15/15 decorre do tratamento dos grupos de imagens duplicadas.

### Processamento das imagens

O processamento contempla:

- Conversão das imagens para RGB.
- Redimensionamento para 128×128 ou 256×256 pixels.
- Normalização dos pixels para o intervalo de 0 a 1.
- Embaralhamento dos dados de treinamento.
- Aumento de dados somente na partição de treinamento, utilizando inversão horizontal e alteração aleatória de brilho.
- Verificação de duplicatas por meio de hashes.

A validação e o teste não recebem aumento de dados.

## 6. Configuração dos experimentos

As configurações gerais estão definidas em `config.py`.

| Parâmetro | Valor |
|---|---|
| Semente aleatória | 42 |
| Batch size | 32 |
| Épocas máximas | 40 |
| Taxa de aprendizagem | 0,001 |
| Early stopping | Paciência 7 |
| Otimizador | Conforme implementação dos modelos |
| Métrica de seleção | F1-score macro da validação |

As arquiteturas MLP-A e MLP-B apresentam diferenças estruturais. O mesmo ocorre entre CNN-A e CNN-B.

As arquiteturas CNN utilizam `GlobalAveragePooling2D`. Para cada arquitetura CNN, a estrutura é mantida entre as resoluções de 128×128 e 256×256, alterando-se apenas a resolução de entrada.

Cada experimento utiliza pesos inicializados novamente, sem pré-treinamento.

## 7. Resultados dos experimentos

Os seis modelos foram avaliados utilizando o mesmo conjunto de teste, composto por 1.060 imagens.

### Métricas de teste

| Experimento | Acurácia | F1-score macro |
|---|---:|---:|
| MLP-A-128 | 0,2670 | 0,1885 |
| MLP-B-128 | 0,3764 | 0,3299 |
| CNN-A-128 | 0,7604 | 0,7585 |
| CNN-B-128 | 0,7708 | 0,7633 |
| CNN-A-256 | **0,8387** | **0,8379** |
| CNN-B-256 | 0,8047 | 0,8043 |

### Comparação dos modelos

Os resultados mostram que os modelos CNN apresentaram desempenho superior aos modelos MLP na classificação das cenas aéreas.

Entre os experimentos realizados, o CNN-A-256 apresentou os melhores resultados no conjunto de teste, alcançando aproximadamente 83,87% de acurácia e F1-score macro de 0,8379.

O aumento da resolução de entrada também apresentou resultados positivos para a arquitetura CNN-A, que passou de 0,7585 de F1-score macro em 128×128 para 0,8379 em 256×256.

Os modelos MLP apresentaram desempenho inferior aos modelos convolucionais, indicando que, neste conjunto de dados, a extração espacial de características realizada pelas CNNs foi mais adequada à tarefa de classificação.

### Modelo de referência

O CNN-A-256 foi selecionado como modelo de referência pelo procedimento de seleção baseado no F1-score macro da validação.

Seus resultados no conjunto de teste foram:

- Acurácia: 83,87%.
- F1-score macro: 0,8379.
- Quantidade de parâmetros: 66.794.
- Tamanho do arquivo do modelo: aproximadamente 878 KB.

Os resultados apresentados nesta seção correspondem ao conjunto de teste. A seleção do modelo de referência foi realizada com base na validação.

## 8. Como executar o projeto

### 8.1. Criar o ambiente virtual

Instale Python 3.11 (64 bits) e abra a pasta do projeto no Visual Studio Code.

No terminal PowerShell, execute:

```powershell
py -3.11 -m venv .venv
```

Ative o ambiente:

```powershell
.\.venv\Scripts\Activate.ps1
```

Caso o PowerShell bloqueie a ativação:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 8.2. Instalar as dependências

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 8.3. Preparar os dados

```powershell
python -m src.preparar_dados
```

Esse comando realiza o inventário, a inspeção das imagens, a identificação de duplicatas e a criação das partições.

### 8.4. Treinar os modelos

Para executar os seis experimentos:

```powershell
python -m src.treinar
```

Para executar somente um experimento:

```powershell
python -m src.treinar --somente MLP-A-128
```

Os modelos treinados e os históricos são salvos nas respectivas pastas em `modelos/`.

**Atenção:** o treinamento completo pode levar várias horas, dependendo do hardware utilizado.

### 8.5. Avaliar os modelos

Após o treinamento:

```powershell
python -m src.avaliar
```

O módulo gera as métricas de teste, relatórios por classe, previsões, matrizes de confusão e demais resultados da avaliação.

## 9. Arquivos de resultados

Os principais arquivos gerados pelo projeto são:

| Arquivo | Descrição |
|---|---|
| `inventario.csv` | Inventário das imagens utilizadas. |
| `duplicatas.csv` | Registro de duplicatas identificadas. |
| `contagens_particoes.csv` | Quantidade de imagens em cada partição. |
| `experimentos.csv` | Histórico dos experimentos e seus custos. |
| `metricas_resumo.csv` | Métricas gerais dos modelos. |
| `metricas_por_classe.csv` | Métricas individuais por classe. |
| `previsoes_teste.csv` | Previsões dos seis modelos no teste. |
| `resultados_finais.csv` | Resultados consolidados. |
| `seis_erros_modelo_referencia.csv` | Registro dos erros do modelo de referência. |

A pasta `resultados/figuras/` contém exemplos das classes, curvas de aprendizagem, matrizes de confusão e matrizes normalizadas.

O arquivo `previsoes_teste.csv` contém 1.060 previsões para cada um dos seis modelos, totalizando 6.360 registros.

## 10. Considerações finais

O projeto permitiu comparar arquiteturas MLP e CNN na classificação de cenas aéreas, utilizando duas resoluções de entrada.

Os resultados demonstraram melhor desempenho das arquiteturas convolucionais, especialmente do CNN-A-256, que obteve o maior F1-score macro e a maior acurácia no conjunto de teste.

A comparação também evidencia que a resolução de entrada pode influenciar o desempenho dos modelos, embora implique maior custo computacional.

Os resultados devem ser interpretados considerando o recorte de dez classes utilizado e as configurações específicas dos experimentos.

## 11. Referência do conjunto de dados

CHENG, G. et al. (2017). *Learning Rich Features from Remote Sensing Images by Exploring Orientation- and Spatial-Related Information*. Trabalho relacionado ao conjunto de dados NWPU-RESISC45.

Consulte a publicação original para completar os dados bibliográficos exigidos e utilize as referências efetivamente consultadas no artigo acadêmico.

---

**Projeto 3 — Classificação de Cenas Aéreas**

Desenvolvido em Python utilizando TensorFlow e o conjunto de dados NWPU-RESISC45.