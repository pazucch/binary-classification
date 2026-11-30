import numpy as np
import pandas as pd
import pytest

from sklearn.linear_model import LogisticRegression

from src.evaluation import final_evaluation


def test_cortes_ausentes():

    resultados = {
        "Simulacao": {},
    }

    with pytest.raises(ValueError):

        final_evaluation.validar_cortes_manuais(
            resultados,
            cortes={},
        )


def test_avaliacao_final(tmp_path, monkeypatch):

    X_train = pd.DataFrame({
        "feature": [-6, -5, -4, 4, 5, 6],
    })

    X_val = pd.DataFrame({
        "feature": [-3, -2, 2, 3],
    })

    X_test = pd.DataFrame({
        "feature": [-2.5, -1.5, 1.5, 2.5],
    })

    y_train = np.array([0, 0, 0, 1, 1, 1])
    y_val = np.array([0, 0, 1, 1])
    y_test = np.array([0, 0, 1, 1])

    modelo = LogisticRegression()
    modelo.fit(X_train, y_train)

    resultados = {
        "Simulacao": {
            "info": {
                "pos_label": "Positivo",
            },
            "modelo": modelo,
            "nome_modelo": "Regressão Logística",
            "params": modelo.get_params(),
            "X_train": X_train,
            "X_test": X_test,
            "y_val": y_val,
            "y_test": y_test,
            "p_val": modelo.predict_proba(X_val)[:, 1],
        },
    }

    cortes = {
        "Simulacao": {
            "t1": 0.25,
            "t2": 0.75,
            "justificativa": "Teste automatizado.",
        },
    }

    monkeypatch.setattr(
        final_evaluation, "FIGURES_DIR", tmp_path
    )

    monkeypatch.setattr(
        final_evaluation, "METRICS_DIR", tmp_path
    )

    monkeypatch.setattr(
        final_evaluation, "PREDICTIONS_DIR", tmp_path
    )

    tabela = final_evaluation.etapa2_avaliar_teste(
        resultados=resultados,
        cortes=cortes,
        gerar_shap=False,
    )

    assert len(tabela) == 1
    assert np.isclose(tabela["Acurácia"].iloc[0], 1.0)
    assert np.isclose(tabela["AUC-ROC"].iloc[0], 1.0)

    assert (
        tmp_path / "tabela_final_teste.csv"
    ).is_file()

    assert (
        tmp_path / "predicoes_teste_Simulacao.csv"
    ).is_file()

    assert (
        tmp_path / "matriz_teste_Simulacao.png"
    ).is_file()

    assert (
        tmp_path / "curvas_teste_Simulacao.png"
    ).is_file()

    assert (
        tmp_path / "hist_teste_Simulacao.png"
    ).is_file()

    assert (
        tmp_path / "faixas_teste_Simulacao.csv"
    ).is_file()