import numpy as np
import pandas as pd

from src.models import training
from src.models.training import dividir_dados


def test_dividir_dados():

    df = pd.DataFrame({
        "feature": np.arange(100),
        "target": [0, 1] * 50,
    })

    info = {
        "df": df,
        "target_col": "target",
    }

    dados = dividir_dados(info)

    assert len(dados["X_train"]) == 60
    assert len(dados["X_val"]) == 20
    assert len(dados["X_test"]) == 20

    assert "target" not in dados["X_train"].columns

    assert np.isclose(dados["y_train"].mean(), 0.5)
    assert np.isclose(dados["y_val"].mean(), 0.5)
    assert np.isclose(dados["y_test"].mean(), 0.5)


def test_conjuntos_independentes():

    df = pd.DataFrame({
        "feature": np.arange(100),
        "target": [0, 1] * 50,
    })

    info = {
        "df": df,
        "target_col": "target",
    }

    dados = dividir_dados(info)

    treino = set(dados["X_train"].index)
    validacao = set(dados["X_val"].index)
    teste = set(dados["X_test"].index)

    assert treino.isdisjoint(validacao)
    assert treino.isdisjoint(teste)
    assert validacao.isdisjoint(teste)

    assert len(treino | validacao | teste) == 100


def test_treinamento_e_validacao(tmp_path, monkeypatch):

    feature = np.arange(-25, 25)

    df = pd.DataFrame({
        "feature": feature,
        "target": (feature >= 0).astype(int),
    })

    datasets = {
        "Simulacao": {
            "df": df,
            "target_col": "target",
            "tipo_dados": "tabular",
            "colunas_numericas": ["feature"],
            "colunas_categoricas": [],
            "pos_label": "Positivo",
            "metrica_selecao": "roc_auc",
            "justificativa_metrica": "Teste automatizado.",
        },
    }

    monkeypatch.setattr(training, "FIGURES_DIR", tmp_path)
    monkeypatch.setattr(training, "METRICS_DIR", tmp_path)
    monkeypatch.setattr(training, "PREDICTIONS_DIR", tmp_path)

    resultados = training.etapa1_treinar_e_validar(
        datasets=datasets,
        cv_folds=2,
        n_jobs=1,
    )

    resultado = resultados["Simulacao"]

    assert len(resultado["X_train"]) == 30
    assert len(resultado["X_test"]) == 10
    assert len(resultado["p_val"]) == 10

    assert np.all(resultado["p_val"] >= 0)
    assert np.all(resultado["p_val"] <= 1)

    tabela = resultado["tabela_val"]

    melhor = tabela.loc[
        tabela["roc_auc (validação)"].idxmax(),
        "Modelo",
    ]

    assert resultado["nome_modelo"] == melhor

    assert (
        tmp_path / "predicoes_validacao_Simulacao.csv"
    ).is_file()