import numpy as np
import pandas as pd

from src.config import (
    FINANCE_DATA_PATH,
    HEALTH_DATA_PATH,
    SMS_DATA_PATH,
)


def carregar_financas():
    """Carrega e prepara a base de dados financeira."""

    df = pd.read_csv(FINANCE_DATA_PATH)
    df = df.drop(columns=["ID"])

    alvo = "default.payment.next.month"
    cats = ["SEX", "EDUCATION", "MARRIAGE"]

    return {
        "df": df,
        "target_col": alvo,
        "pos_label": "O cliente ficará inadimplente no próximo mês?",
        "tipo_dados": "tabular",
        "colunas_categoricas": cats,
        "colunas_numericas": [
            c for c in df.columns if c not in cats + [alvo]
        ],
        "metrica_selecao": "average_precision",
        "justificativa_metrica": (
            "~22% de inadimplentes (classe desbalanceada) e o erro "
            "de conceder crédito a quem não paga é caro; a AP avalia "
            "a qualidade do ranking da classe positiva sem ser "
            "inflada pelos muitos negativos."
        ),
    }


COLUNAS_SAUDE = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome",
]

def carregar_saude():
    """Carrega e prepara a base de dados de saúde."""

    df = pd.read_csv(HEALTH_DATA_PATH)

    if "Outcome" not in df.columns:
        df = pd.read_csv(
            HEALTH_DATA_PATH,
            header=None,
            names=COLUNAS_SAUDE,
        )

    colunas_com_zeros_invalidos = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
    ]

    for coluna in colunas_com_zeros_invalidos:
        df[coluna] = df[coluna].replace(0, np.nan)

    alvo = "Outcome"

    return {
        "df": df,
        "target_col": alvo,
        "pos_label": "A paciente tem diabetes?",
        "tipo_dados": "tabular",
        "colunas_categoricas": [],
        "colunas_numericas": [
            c for c in df.columns if c != alvo
        ],
        "metrica_selecao": "roc_auc",
        "justificativa_metrica": (
            "~35% de positivos (desbalanceamento moderado) e base "
            "pequena; a AUC-ROC mede a capacidade de separar "
            "doentes de não doentes em todos os limiares, "
            "de forma estável."
        ),
    }


def carregar_comunicacao():
    """Carrega e prepara a base de mensagens SMS."""

    df = pd.read_csv(
        SMS_DATA_PATH,
        sep="\t",
        names=["label", "message"],
    )

    df = df.drop_duplicates(subset=["message"]).reset_index(drop=True)

    df["label"] = df["label"].map({
        "spam": 1,
        "ham": 0,
    })

    if df["label"].isna().any():
        raise ValueError(
            "Rótulos inválidos encontrados em SMSSpamCollection."
        )

    return {
        "df": df,
        "target_col": "label",
        "pos_label": "A mensagem é spam?",
        "tipo_dados": "texto",
        "colunas_categoricas": [],
        "colunas_numericas": [],
        "metrica_selecao": "average_precision",
        "justificativa_metrica": (
            "~13% de spam (forte desbalanceamento); interessa "
            "ranquear bem os spams mantendo alta precisão, e a AP "
            "resume exatamente a curva Precisão x Recall."
        ),
    }


def obter_dados():
    """Carrega e reúne todas as bases de dados do projeto."""

    return {
        "financas": carregar_financas(),
        "saude": carregar_saude(),
        "comunicacao": carregar_comunicacao(),
    }