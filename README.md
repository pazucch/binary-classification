# Classificação Binária — Machine Learning

[In english](#binary-classification--machine-learning)

## Visão Geral

Este projeto acadêmico tem como objetivo treinar, comparar e avaliar modelos de classificação binária em três diferentes áreas: finanças, saúde e comunicação.

O projeto aborda o pré-processamento de dados, a validação de modelos, a seleção de limiares de decisão, a avaliação de desempenho e a explicabilidade dos modelos.

## Tecnologias

- Python
- Jupyter Notebook
- Google Colab
- SHAP

## Bases de Dados

| Área        | Base de Dados         | Objetivo da Classificação |
| ----------- | --------------------- | ------------------------- |
| Finanças    | Credit Card Default   | Previsão de inadimplência |
| Saúde       | Pima Indians Diabetes | Previsão de diabetes      |
| Comunicação | SMS Spam Collection   | Detecção de spam          |

## Metodologia

1. Carregamento e pré-processamento dos dados.
2. Treinamento e comparação dos modelos.
3. Validação cruzada e análise de desempenho.
4. Seleção dos limiares de decisão.
5. Avaliação final no conjunto de teste.
6. Explicabilidade dos modelos e visualização dos resultados.

## Estratégia de Limiares de Decisão

O projeto implementa uma abordagem de duplo limiar para dividir as previsões em três categorias:

- **Negativo automático:** probabilidade inferior a `t1`.
- **Revisão manual:** probabilidade entre `t1` (inclusive) e `t2` (exclusive).
- **Positivo automático:** probabilidade igual ou superior a `t2`.

Os limiares são selecionados com base nos resultados da validação, preservando o conjunto de teste para a avaliação final.

## Como Executar

1. Baixe ou clone este repositório.
2. Abra o arquivo `binary_classification.ipynb` no Google Colab.
3. Execute as células iniciais para configurar o ambiente.
4. Carregue as bases de dados solicitadas.
5. Execute a etapa de treinamento e validação dos modelos.
6. Revise os limiares de decisão.
7. Execute a avaliação final e exporte os resultados gerados.

## Fontes das Bases de Dados

- [Default of Credit Card Clients — Kaggle](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset)
- [Pima Indians Diabetes — OpenML](https://www.openml.org/search?type=data&sort=runs&id=43483&status=active)
- [SMS Spam Collection — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

## Contexto Acadêmico

Este projeto foi desenvolvido como parte de um trabalho acadêmico envolvendo classificação binária e avaliação de modelos de aprendizado de máquina.

# Binary Classification — Machine Learning

[Em português](#classificação-binária--machine-learning)

## Overview

This academic project focuses on training, comparing, and evaluating binary classification models across three different domains: finance, healthcare, and communication.

The project covers data preprocessing, model validation, decision threshold selection, performance evaluation, and model explainability.

## Technologies

- Python
- Jupyter Notebook
- Google Colab
- SHAP

## Datasets

| Domain        | Dataset               | Classification Task |
| ------------- | --------------------- | ------------------- |
| Finance       | Credit Card Default   | Default prediction  |
| Healthcare    | Pima Indians Diabetes | Diabetes prediction |
| Communication | SMS Spam Collection   | Spam detection      |

## Methodology

1. Data loading and preprocessing.
2. Model training and comparison.
3. Cross-validation and performance analysis.
4. Decision threshold selection.
5. Final evaluation on the test set.
6. Model explainability and result visualization.

## Decision Threshold Strategy

The project implements a dual-threshold approach to divide predictions into three categories:

- **Automatic negative:** Probability below `t1`.
- **Manual review:** Probability between `t1` (inclusive) and `t2` (exclusive).
- **Automatic positive:** Probability equal to or above `t2`.

Thresholds are selected based on validation results, preserving the test set for final evaluation.

## Getting Started

1. Download or clone this repository.
2. Open `binary_classification.ipynb` in Google Colab.
3. Run the initial cells to configure the environment.
4. Upload the required datasets when prompted.
5. Run the model training and validation stage.
6. Review the decision thresholds.
7. Run the final evaluation and export the generated results.

## Dataset Sources

- [Default of Credit Card Clients — Kaggle](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset)
- [Pima Indians Diabetes — OpenML](https://www.openml.org/search?type=data&sort=runs&id=43483&status=active)
- [SMS Spam Collection — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

## Academic Context

This project was developed as part of an academic assignment involving binary classification and machine learning model evaluation.
