
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from src.preprocessing.pipeline import (
    montar_preprocessador,
)

from src.explainability.shap_analysis import (
    grafico_shap,
)


def test_grafico_shap(tmp_path):

    X_train = pd.DataFrame({
        "feature_1": [-6, -5, -4, 4, 5, 6],
        "feature_2": [1, 2, 1, 2, 1, 2],
    })

    y_train = np.array([0, 0, 0, 1, 1, 1])

    X_test = pd.DataFrame({
        "feature_1": [-3, -2, 2, 3],
        "feature_2": [1, 2, 1, 2],
    })

    info = {
        "tipo_dados": "tabular",
        "colunas_numericas": [
            "feature_1",
            "feature_2",
        ],
        "colunas_categoricas": [],
    }

    modelo = Pipeline([
        (
            "preprocessor",
            montar_preprocessador(info),
        ),
        (
            "classifier",
            LogisticRegression(),
        ),
    ])

    modelo.fit(X_train, y_train)

    arquivo_grafico = tmp_path / "shap.png"
    arquivo_tabela = tmp_path / "shap.csv"

    tabela = grafico_shap(
        modelo=modelo,
        X_fundo=X_train,
        X_explicar=X_test,
        nome_dominio="Simulacao",
        pos_label="Positivo",
        n_amostras=4,
        arquivo=arquivo_grafico,
        arquivo_tabela=arquivo_tabela,
    )

    assert isinstance(tabela, pd.DataFrame)
    assert not tabela.empty

    assert arquivo_grafico.is_file()
    assert arquivo_tabela.is_file()

    assert arquivo_grafico.stat().st_size > 0

    assert not pd.read_csv(
        arquivo_tabela
    ).empty
