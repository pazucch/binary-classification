
from pathlib import Path


# Diretório raiz do projeto
ROOT_DIR = Path(__file__).resolve().parent.parent


# Diretórios de dados
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"


# Arquivos das bases de dados
FINANCE_DATA_PATH = RAW_DATA_DIR / "UCI_Credit_Card.csv"
HEALTH_DATA_PATH = RAW_DATA_DIR / "diabetes.csv"
SMS_DATA_PATH = RAW_DATA_DIR / "SMSSpamCollection"


# Diretório dos modelos treinados
MODELS_DIR = ROOT_DIR / "models"


# Diretórios de resultados
OUTPUTS_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"


# Diretórios de documentação
NOTEBOOKS_DIR = ROOT_DIR / "notebooks"
REPORTS_DIR = ROOT_DIR / "reports"

LIMIAR_DECISAO = 0.5
# Configurações de treinamento
RANDOM_STATE = 42
CV_FOLDS = 5

TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20

CORTES_MANUAIS = {
    "financas": {
        "t1": 0.15,
        "t2": 0.70,
        "justificativa": (
            "A escolha dos cortes considera o custo de conceder "
            "crédito a clientes que poderão se tornar inadimplentes "
            "e o impacto de encaminhar bons pagadores para uma "
            "decisão positiva automática. "
            "Na validação, a redução de t1 de 0,20 para 0,15 "
            "diminuiu a proporção de inadimplentes na faixa "
            "negativa automática de 34,44% para 21,10% dos casos "
            "positivos. Essa redução aumenta o volume encaminhado "
            "para análise manual, que passa a representar "
            "aproximadamente 46,76% da população. "
            "O par proposto prioriza a redução de falsos negativos "
            "em relação à política anterior, sem eliminar a "
            "necessidade de revisão humana."
        ),
    },

    "saude": {
        "t1": 0.20,
        "t2": 0.80,
        "justificativa": (
            "Os cortes foram definidos considerando a importância "
            "de não descartar automaticamente possíveis casos de "
            "diabetes e de limitar os encaminhamentos positivos "
            "indevidos. Na validação, a elevação de t2 de 0,70 "
            "para 0,80 reduziu os falsos positivos de quatro para "
            "um, enquanto a faixa positiva automática passou de "
            "30,52% para 24,68% dos casos. A mudança aumenta a "
            "participação da análise manual. "
            "Como a base utilizada apresenta indícios de possível "
            "vazamento de alvo, esses resultados devem ser "
            "interpretados com cautela, e o modelo não deve ser "
            "considerado uma ferramenta diagnóstica."
        ),
    },

    "comunicacao": {
        "t1": 0.10,
        "t2": 0.75,
        "justificativa": (
            "Os cortes buscam automatizar a classificação da "
            "maior parte das mensagens, reservando uma faixa "
            "intermediária para os casos de maior incerteza. "
            "Na validação, 84,84% das mensagens ficaram na faixa "
            "negativa automática, 4,66% foram encaminhadas para "
            "análise manual e 10,49% ficaram na faixa positiva "
            "automática. Não houve falsos positivos entre as "
            "mensagens classificadas automaticamente como spam, "
            "embora oito mensagens de spam tenham sido "
            "classificadas automaticamente como legítimas. "
            "A política prioriza a redução de bloqueios indevidos "
            "sem eliminar completamente o risco de mensagens "
            "indesejadas passarem pela classificação automática."
        ),
    },
}

# Criação dos diretórios de saída
def create_directories():
    directories = [
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        FIGURES_DIR,
        METRICS_DIR,
        PREDICTIONS_DIR,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)