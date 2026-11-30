from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)

from sklearn.pipeline import Pipeline
from sklearn.model_selection import ParameterGrid

from src.models.estimators import definir_modelos


def test_definir_modelos():

    modelos, grids = definir_modelos()

    assert len(modelos) == 3

    assert isinstance(
        modelos["Regressão Logística"],
        LogisticRegression,
    )

    assert isinstance(
        modelos["Random Forest"],
        RandomForestClassifier,
    )

    assert isinstance(
        modelos["Gradient Boosting"],
        GradientBoostingClassifier,
    )

    assert modelos.keys() == grids.keys()


def test_hiperparametros():

    modelos, grids = definir_modelos()

    for nome, modelo in modelos.items():

        pipeline = Pipeline([
            ("classifier", modelo),
        ])

        parametros = pipeline.get_params()

        for parametro in grids[nome]:

            assert parametro in parametros


def test_quantidade_combinacoes():

    _, grids = definir_modelos()

    assert len(
        ParameterGrid(grids["Regressão Logística"])
    ) == 10

    assert len(
        ParameterGrid(grids["Random Forest"])
    ) == 8

    assert len(
        ParameterGrid(grids["Gradient Boosting"])
    ) == 8