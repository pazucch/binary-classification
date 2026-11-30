
import numpy as np

from src.evaluation.metrics import calcular_metricas


def test_metricas_perfeitas():

    y = np.array([0, 0, 1, 1])
    prob = np.array([0.1, 0.2, 0.8, 0.9])

    metricas = calcular_metricas(y, prob)

    assert np.isclose(metricas["Acurácia"], 1.0)
    assert np.isclose(metricas["Precisão"], 1.0)
    assert np.isclose(metricas["Recall"], 1.0)
    assert np.isclose(metricas["F1-score"], 1.0)
    assert np.isclose(metricas["AUC-ROC"], 1.0)


def test_metricas_com_erros():

    y = np.array([0, 0, 1, 1])
    prob = np.array([0.1, 0.8, 0.4, 0.9])

    metricas = calcular_metricas(y, prob)

    assert np.isclose(metricas["Acurácia"], 0.5)
    assert np.isclose(metricas["Precisão"], 0.5)
    assert np.isclose(metricas["Recall"], 0.5)
    assert np.isclose(metricas["F1-score"], 0.5)
    assert np.isclose(metricas["AUC-ROC"], 0.75)


def test_limiar_personalizado():

    y = np.array([0, 0, 1, 1])
    prob = np.array([0.1, 0.3, 0.6, 0.9])

    metricas = calcular_metricas(y, prob, limiar=0.7)

    assert np.isclose(metricas["Acurácia"], 0.75)
    assert np.isclose(metricas["Recall"], 0.5)
