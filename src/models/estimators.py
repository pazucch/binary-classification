
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)


def definir_modelos():
    """Define os classificadores e seus hiperparâmetros."""

    modelos = {
        "Regressão Logística": LogisticRegression(
            max_iter=2000,
            random_state=42,
        ),

        "Random Forest": RandomForestClassifier(
            random_state=42,
            n_jobs=-1,
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            random_state=42,
        ),
    }

    grids = {
        "Regressão Logística": {
            "classifier__C": [0.01, 0.1, 1, 10, 100],
            "classifier__class_weight": [None, "balanced"],
        },

        "Random Forest": {
            "classifier__n_estimators": [200],
            "classifier__max_depth": [8, None],
            "classifier__min_samples_leaf": [1, 5],
            "classifier__class_weight": [None, "balanced"],
        },

        "Gradient Boosting": {
            "classifier__n_estimators": [100, 200],
            "classifier__learning_rate": [0.05, 0.1],
            "classifier__max_depth": [2, 3],
        },
    }

    return modelos, grids