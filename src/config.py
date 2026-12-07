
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
            "positivos (280 FN). Com t2 = 0,70, a faixa positiva "
            "automática concentra 2,82% da população (36 FP, 0,77% "
            "dos negativos) e a análise manual representa 46,76% "
            "dos casos, priorizando a redução de falsos negativos "
            "sem eliminar a revisão humana."
        ),
    },

    "saude": {
        "t1": 0.15,
        "t2": 0.70,
        "justificativa": (
            "Os cortes priorizam evitar o descarte automático de "
            "possíveis casos de diabetes e limitar encaminhamentos "
            "positivos indevidos. Na validação, t1 = 0,15 manteve "
            "zero falsos negativos na faixa negativa automática "
            "(25,97% da população), enquanto t2 = 0,70 automatizou "
            "12,34% dos casos como positivos com apenas dois falsos "
            "positivos (2,00% dos negativos). Os 61,69% restantes "
            "seguem para análise manual, preservando a segurança "
            "clínica em um problema de triagem."
        ),
    },

    "comunicacao": {
        "t1": 0.10,
        "t2": 0.90,
        "justificativa": (
            "Os cortes buscam automatizar a classificação da "
            "grande maioria das mensagens sem bloquear mensagens "
            "legítimas indevidamente. Na validação (após remoção "
            "de mensagens duplicadas), t1 = 0,10 alocou 85,20% "
            "das mensagens na faixa negativa automática com sete "
            "falsos negativos (5,34% dos spams), enquanto t2 = 0,90 "
            "classificou 6,19% como spam automático com zero falsos "
            "positivos, restando 8,61% para análise manual."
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