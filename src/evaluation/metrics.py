
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    auc,
)

from src.config import LIMIAR_DECISAO


def calcular_metricas(y, prob, limiar=LIMIAR_DECISAO):
    """Calcula as métricas de desempenho da classificação binária."""

    prob = np.asarray(prob)

    pred = (prob >= limiar).astype(int)

    prec_c, rec_c, _ = precision_recall_curve(y, prob)

    return {
        "Limiar de decisão": limiar,
        "Acurácia": accuracy_score(y, pred),
        "Precisão": precision_score(
            y, pred, zero_division=0
        ),
        "Recall": recall_score(
            y, pred, zero_division=0
        ),
        "F1-score": f1_score(
            y, pred, zero_division=0
        ),
        "AUC-ROC": roc_auc_score(y, prob),
        "AP (Average Precision)": average_precision_score(y, prob),
        "AUC-PR (trapezoidal)": auc(rec_c, prec_c),
    }
