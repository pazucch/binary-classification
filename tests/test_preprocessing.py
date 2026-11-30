import numpy as np
import pandas as pd
import pytest

from src.preprocessing.pipeline import montar_preprocessador


def test_preprocessamento_tabular():

    X = pd.DataFrame({
        "idade": [20, 30, np.nan, 40],
        "categoria": ["A", "B", "A", "B"],
    })

    info = {
        "tipo_dados": "tabular",
        "colunas_numericas": ["idade"],
        "colunas_categoricas": ["categoria"],
    }

    preprocessor = montar_preprocessador(info)

    X_transformado = preprocessor.fit_transform(X)

    assert X_transformado.shape == (4, 3)
    assert np.isfinite(X_transformado).all()

    assert np.isclose(
        X_transformado[:, 0].mean(), 0
    )


def test_preprocessamento_textual():

    X = pd.DataFrame({
        "message": [
            "mensagem normal",
            "mensagem urgente",
            "oferta urgente",
            "oferta normal",
        ],
    })

    info = {
        "tipo_dados": "texto",
    }

    preprocessor = montar_preprocessador(info)

    X_transformado = preprocessor.fit_transform(X)

    assert X_transformado.shape[0] == 4
    assert X_transformado.shape[1] > 0


def test_tipo_dados_invalido():

    info = {
        "tipo_dados": "desconhecido",
    }

    with pytest.raises(ValueError):
        montar_preprocessador(info)