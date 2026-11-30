import numpy as np
import pytest

from sklearn.linear_model import LogisticRegression

from src.models.persistence import (
    normalizar_nome,
    salvar_modelo,
    carregar_modelo,
    salvar_resultados,
    carregar_resultados,
)


def test_normalizar_nome():

    assert normalizar_nome("Finanças") == "financas"
    assert normalizar_nome("Saúde") == "saude"
    assert normalizar_nome("Comunicação") == "comunicacao"

    assert normalizar_nome(
        "Random Forest"
    ) == "random_forest"


def test_salvar_e_carregar_modelo(tmp_path):

    X = np.array([[-2], [-1], [1], [2]])
    y = np.array([0, 0, 1, 1])

    modelo = LogisticRegression()
    modelo.fit(X, y)

    arquivo = salvar_modelo(
        modelo,
        nome="Simulacao",
        pasta=tmp_path,
    )

    assert arquivo.is_file()

    modelo_carregado = carregar_modelo(
        nome="Simulacao",
        pasta=tmp_path,
    )

    np.testing.assert_allclose(
        modelo.predict_proba(X),
        modelo_carregado.predict_proba(X),
    )


def test_salvar_e_carregar_resultados(tmp_path):

    resultados = {
        "Saúde": {
            "nome_modelo": "Regressão Logística",
            "params": {"C": 1.0},
            "y_test": np.array([0, 1]),
            "p_val": np.array([0.1, 0.9]),
        },
    }

    arquivos = salvar_resultados(
        resultados,
        pasta=tmp_path,
    )

    assert arquivos["Saúde"].is_file()

    carregados = carregar_resultados(
        pasta=tmp_path,
    )

    assert (
        carregados["Saúde"]["nome_modelo"]
        == "Regressão Logística"
    )

    assert (
        carregados["Saúde"]["params"]
        == {"C": 1.0}
    )

    np.testing.assert_array_equal(
        carregados["Saúde"]["y_test"],
        resultados["Saúde"]["y_test"],
    )

    np.testing.assert_allclose(
        carregados["Saúde"]["p_val"],
        resultados["Saúde"]["p_val"],
    )


def test_modelo_inexistente(tmp_path):

    with pytest.raises(FileNotFoundError):

        carregar_modelo(
            nome="inexistente",
            pasta=tmp_path,
        )