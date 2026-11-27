import numpy as np


NOMES_FAIXAS = [
    "Negativa automática",
    "Análise manual",
    "Positiva automática",
]


def _validar_entrada(y_true, y_prob):
    """Valida os rótulos reais e as probabilidades."""

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)

    if y_true.ndim != 1 or y_prob.ndim != 1:
        raise ValueError(
            "As entradas devem ser unidimensionais."
        )

    if y_true.shape != y_prob.shape:
        raise ValueError(
            "y_true e y_prob precisam ter o mesmo tamanho."
        )

    if y_true.size == 0:
        raise ValueError(
            "As entradas não podem estar vazias."
        )

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError(
            "y_true deve conter apenas 0 e 1."
        )

    if (
        not np.isfinite(y_prob).all()
        or np.any((y_prob < 0) | (y_prob > 1))
    ):
        raise ValueError(
            "y_prob deve conter probabilidades válidas em [0, 1]."
        )

    return y_true.astype(int), y_prob


def _validar_cortes(t1, t2):
    """Valida os limites da estratégia de duplo limiar."""

    if not (0 <= t1 < t2 <= 1):
        raise ValueError(
            "Os cortes precisam satisfazer "
            "0 <= t1 < t2 <= 1."
        )


def definir_faixas(y_prob, t1, t2):
    """Retorna as máscaras booleanas das três faixas."""

    _validar_cortes(t1, t2)

    y_prob = np.asarray(y_prob, dtype=float)

    if (
        y_prob.ndim != 1
        or not np.isfinite(y_prob).all()
        or np.any((y_prob < 0) | (y_prob > 1))
    ):
        raise ValueError("Probabilidades inválidas.")

    neg = y_prob < t1
    pos = y_prob >= t2
    manual = ~neg & ~pos

    return neg, manual, pos
