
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