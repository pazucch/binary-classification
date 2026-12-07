# Classificação Binária — Machine Learning

[Read in English](#binary-classification--machine-learning)

## Visão Geral

Projeto acadêmico modular em Python para treinar, comparar e avaliar modelos de classificação binária em três domínios distintos: **finanças**, **saúde** e **comunicação**.

O pipeline cobre pré-processamento sem vazamento de dados, validação cruzada, política de decisão em três faixas (`t1` e `t2`), avaliação no conjunto de teste, explicabilidade com SHAP e testes automatizados.

> O relatório técnico completo em PDF (metodologia, análise dos cortes, resultados e explicabilidade SHAP) está disponível na pasta [`reports/`](reports/).

## Estrutura do Projeto

```text
├── data/            # Bases brutas (raw) e tratadas (processed)
├── models/          # Modelos e resultados serializados (.joblib)
├── notebooks/       # Notebook demonstrativo do pipeline completo
├── outputs/         # Gráficos (.png), métricas (.csv) e predições (.csv)
├── reports/         # Relatório técnico completo em PDF
├── src/             # Código-fonte modular (data, preprocessing, models, evaluation, thresholds, explainability)
├── tests/           # Testes automatizados com pytest
├── train.py         # Etapa 1: pré-processamento, treino e validação
└── evaluate.py      # Etapa 2: avaliação final no teste e análise SHAP
```

## Bases de Dados e Resultados (Teste)

| Domínio | Base de Dados | Melhor Modelo | AUC-ROC | AP | Cortes (`t1` / `t2`) |
| --- | --- | --- | :---: | :---: | :---: |
| Finanças | Credit Card Default | Random Forest | 0.7737 | 0.5555 | 0.15 / 0.70 |
| Saúde | Pima Indians Diabetes | Random Forest | 0.8226 | 0.7083 | 0.15 / 0.70 |
| Comunicação | SMS Spam Collection | Regressão Logística | 0.9881 | 0.9600 | 0.10 / 0.90 |

## Estratégia de Limiares de Decisão

Os modelos utilizam dois pontos de corte calibrados exclusivamente na validação (preservando o conjunto de teste):

- **Negativo automático:** probabilidade `< t1`
- **Análise manual:** `t1 <=` probabilidade `< t2`
- **Positivo automático:** probabilidade `>= t2`

## Como Executar

1. Clone o repositório e instale as dependências:
   ```bash
   pip install -r requirements.txt
   ```
2. Execute o treinamento e a validação (Etapa 1):
   ```bash
   python train.py
   ```
3. *(Opcional)* Ajuste os limiares `t1` e `t2` em `src/config.py` com base nos gráficos e tabelas gerados em `outputs/`.
4. Execute a avaliação final no conjunto de teste e o SHAP (Etapa 2):
   ```bash
   python evaluate.py
   ```
5. Para rodar os testes automatizados:
   ```bash
   python -m pytest
   ```

> Também é possível acompanhar todo o fluxo de forma visual em `notebooks/pipeline_completo.ipynb`.

## Tecnologias

Python · Scikit-learn · Pandas · Matplotlib · SHAP · Pytest · Jupyter Notebook

## Fontes das Bases de Dados

- [Default of Credit Card Clients — Kaggle](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset)
- [Pima Indians Diabetes — Kaggle / UCI](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
- [SMS Spam Collection — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

---

# Binary Classification — Machine Learning

[Ler em português](#classificação-binária--machine-learning)

## Overview

Modular academic Python project to train, compare, and evaluate binary classification models across three domains: **finance**, **healthcare**, and **communication**.

The pipeline covers leakage-free preprocessing, cross-validation, a three-zone decision policy (`t1` and `t2`), final test-set evaluation, SHAP explainability, and automated tests.

> The full technical report in PDF (methodology, threshold analysis, results, and SHAP explainability) is available in the [`reports/`](reports/) folder.

## Project Structure

```text
├── data/            # Raw and processed datasets
├── models/          # Serialized models and validation artifacts (.joblib)
├── notebooks/       # End-to-end pipeline showcase notebook
├── outputs/         # Figures (.png), metrics (.csv), and predictions (.csv)
├── reports/         # Full technical report in PDF
├── src/             # Modular source code (data, preprocessing, models, evaluation, thresholds, explainability)
├── tests/           # Automated test suite with pytest
├── train.py         # Stage 1: preprocessing, training, and validation
└── evaluate.py      # Stage 2: final test evaluation and SHAP analysis
```

## Datasets & Results (Test Set)

| Domain | Dataset | Best Model | AUC-ROC | AP | Thresholds (`t1` / `t2`) |
| --- | --- | --- | :---: | :---: | :---: |
| Finance | Credit Card Default | Random Forest | 0.7737 | 0.5555 | 0.15 / 0.70 |
| Healthcare | Pima Indians Diabetes | Random Forest | 0.8226 | 0.7083 | 0.15 / 0.70 |
| Communication | SMS Spam Collection | Logistic Regression | 0.9881 | 0.9600 | 0.10 / 0.90 |

## Decision Threshold Strategy

Predictions are split into three decision zones using thresholds calibrated strictly on the validation set:

- **Automatic negative:** probability `< t1`
- **Manual review:** `t1 <=` probability `< t2`
- **Automatic positive:** probability `>= t2`

## Getting Started

1. Clone the repository and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run training and validation (Stage 1):
   ```bash
   python train.py
   ```
3. *(Optional)* Adjust `t1` and `t2` thresholds in `src/config.py` using the validation artifacts generated in `outputs/`.
4. Run final test evaluation and SHAP analysis (Stage 2):
   ```bash
   python evaluate.py
   ```
5. Run the automated test suite:
   ```bash
   python -m pytest
   ```

> You can also inspect the full workflow visually in `notebooks/pipeline_completo.ipynb`.

## Technologies

Python · Scikit-learn · Pandas · Matplotlib · SHAP · Pytest · Jupyter Notebook

## Dataset Sources

- [Default of Credit Card Clients — Kaggle](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset)
- [Pima Indians Diabetes — Kaggle / UCI](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
- [SMS Spam Collection — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)