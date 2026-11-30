import numpy as np
import pandas as pd

import train
import evaluate

from src.models import training
from src.evaluation import final_evaluation

from src.models.persistence import (
    salvar_resultados,
    carregar_resultados,
)


def test_integracao_treinamento_avaliacao(
    tmp_path,
    monkeypatch,
):

    # Dados fictícios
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
            "justificativa_metrica": "Teste de integração.",
        },
    }

    # Diretórios exclusivos do teste
    pasta_modelos = tmp_path / "models"
    figuras = tmp_path / "figures"
    metricas = tmp_path / "metrics"
    predicoes = tmp_path / "predictions"

    for pasta in [figuras, metricas, predicoes]:
        pasta.mkdir()

    # Redirecionamento das exportações
    for modulo in [training, final_evaluation]:

        monkeypatch.setattr(
            modulo, "FIGURES_DIR", figuras
        )

        monkeypatch.setattr(
            modulo, "METRICS_DIR", metricas
        )

        monkeypatch.setattr(
            modulo, "PREDICTIONS_DIR", predicoes
        )

    # Configuração do treinamento
    monkeypatch.setattr(
        train, "obter_dados", lambda: datasets
    )

    monkeypatch.setattr(
        train, "CV_FOLDS", 2
    )

    monkeypatch.setattr(
        train,
        "salvar_resultados",
        lambda resultados: salvar_resultados(
            resultados,
            pasta=pasta_modelos,
        ),
    )

    # Executa o script de treinamento
    train.main(n_jobs=1)

    assert (
        pasta_modelos / "resultados_simulacao.joblib"
    ).is_file()

    # Configuração da avaliação
    monkeypatch.setattr(
        evaluate,
        "carregar_resultados",
        lambda: carregar_resultados(
            pasta=pasta_modelos
        ),
    )

    monkeypatch.setattr(
        evaluate,
        "CORTES_MANUAIS",
        {
            "Simulacao": {
                "t1": 0.25,
                "t2": 0.75,
                "justificativa": "Teste de integração.",
            },
        },
    )

    # Executa o script de avaliação
    tabela = evaluate.main(gerar_shap=False)

    assert len(tabela) == 1

    assert tabela["Domínio"].iloc[0] == "Simulacao"

    assert (
        metricas / "tabela_final_teste.csv"
    ).is_file()

    assert (
        predicoes / "predicoes_teste_Simulacao.csv"
    ).is_file()

    # Verifica as probabilidades exportadas
    csv = pd.read_csv(
        predicoes / "predicoes_teste_Simulacao.csv"
    )

    assert len(csv) == 10

    assert csv["y_prob"].between(0, 1).all()