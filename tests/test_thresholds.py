
import numpy as np
import pytest

from src.thresholds.decision import (
    _validar_cortes,
    definir_faixas,
)


def test_cortes_validos():
    _validar_cortes(0.2, 0.8)


def test_cortes_invertidos():

    with pytest.raises(ValueError):
        _validar_cortes(0.8, 0.2)


def test_cortes_iguais():

    with pytest.raises(ValueError):
        _validar_cortes(0.5, 0.5)


def test_cortes_fora_do_intervalo():

    with pytest.raises(ValueError):
        _validar_cortes(-0.1, 0.8)

    with pytest.raises(ValueError):
        _validar_cortes(0.2, 1.1)


def test_definir_faixas():

    prob = np.array([
        0.0,
        0.1,
        0.2,
        0.5,
        0.8,
        0.9,
        1.0,
    ])

    negativa, manual, positiva = definir_faixas(
        prob, 0.2, 0.8
    )

    assert negativa.sum() == 2
    assert manual.sum() == 2
    assert positiva.sum() == 3

    assert manual[2]
    assert positiva[4]
