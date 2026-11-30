from src.config import (
    ROOT_DIR,
    MODELS_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    PREDICTIONS_DIR,
    LIMIAR_DECISAO,
    CV_FOLDS,
    CORTES_MANUAIS,
)


def test_diretorios():
    assert MODELS_DIR == ROOT_DIR / "models"
    assert FIGURES_DIR == ROOT_DIR / "outputs" / "figures"
    assert METRICS_DIR == ROOT_DIR / "outputs" / "metrics"
    assert PREDICTIONS_DIR == ROOT_DIR / "outputs" / "predictions"


def test_limiar_decisao():
    assert LIMIAR_DECISAO == 0.5


def test_cv_folds():
    assert CV_FOLDS == 5


def test_cortes_manuais():
    for cortes in CORTES_MANUAIS.values():
        assert 0 <= cortes["t1"] < cortes["t2"] <= 1