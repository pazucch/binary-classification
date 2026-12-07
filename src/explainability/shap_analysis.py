
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)

from sklearn.linear_model import LogisticRegression

from src.config import RANDOM_STATE


def _para_denso(X):
    """Converte matrizes esparsas em arrays densos."""

    return (
        X.toarray()
        if hasattr(X, "toarray")
        else np.asarray(X)
    )


def calcular_valores_shap(clf, Xf, Xs):
    """Calcula os valores SHAP conforme o tipo de modelo."""

    if isinstance(clf, RandomForestClassifier):

        saida = (
            "probabilidade prevista da classe "
            "positiva (Random Forest)"
        )

        explainer = shap.TreeExplainer(clf)

        sv = explainer.shap_values(
            Xs,
            check_additivity=False,
        )

    elif isinstance(clf, GradientBoostingClassifier):

        saida = (
            "log-odds (margem do modelo) da "
            "classe positiva (Gradient Boosting)"
        )

        explainer = shap.TreeExplainer(clf)

        sv = explainer.shap_values(
            Xs,
            check_additivity=False,
        )

    elif isinstance(clf, LogisticRegression):

        saida = (
            "log-odds (margem do modelo) da "
            "classe positiva (Regressão Logística)"
        )

        explainer = shap.LinearExplainer(clf, Xf)

        sv = explainer.shap_values(Xs)

    else:
        raise TypeError(
            f"Modelo não suportado: {type(clf).__name__}"
        )

    # Compatibilidade com diferentes formatos do SHAP
    if isinstance(sv, list):
        sv = sv[1]

    elif isinstance(sv, np.ndarray) and sv.ndim == 3:
        sv = sv[:, :, 1]

    sv = np.asarray(sv)

    if sv.shape != Xs.shape:
        raise ValueError(
            "Dimensões dos valores SHAP incompatíveis "
            "com os dados transformados."
        )

    return sv, saida


def gerar_tabela_importancia(
    sv,
    Xs,
    nomes,
    top_n=10,
):
    """Gera uma tabela de importância e direção dos efeitos."""

    importancia = np.abs(sv).mean(axis=0)

    indices = np.argsort(importancia)[::-1][:top_n]

    linhas = []

    for j in indices:

        coluna = Xs[:, j]

        valores_shap = sv[:, j]

        if (
            np.std(coluna) > 0
            and np.std(valores_shap) > 0
        ):
            corr = np.corrcoef(
                coluna,
                valores_shap,
            )[0, 1]

        else:
            corr = np.nan

        if np.isnan(corr):
            sentido = "sem variação"

        elif corr > 0.1:

            sentido = "valores ALTOS aumentam a saída"

        elif corr < -0.1:

            sentido = "valores ALTOS diminuem a saída"

        else:

            sentido = "efeito não monotônico/fraco"

        linhas.append({
            "Característica": nomes[j],
            "Média |SHAP|": importancia[j],
            "Correlação valor×SHAP": corr,
            "Leitura": sentido,
        })

    return pd.DataFrame(linhas)

def grafico_shap(
    modelo,
    X_fundo,
    X_explicar,
    nome_dominio,
    pos_label,
    n_amostras=200,
    seed=RANDOM_STATE,
    arquivo=None,
    arquivo_tabela=None,
    mostrar=False
):
    """Gera o gráfico SHAP do modelo selecionado."""

    if n_amostras <= 0:
        raise ValueError(
            "n_amostras deve ser maior que zero."
        )

    if len(X_fundo) == 0 or len(X_explicar) == 0:
        raise ValueError(
            "Os conjuntos de dados não podem estar vazios."
        )

    # Recupera os componentes do pipeline treinado
    pre = modelo.named_steps["preprocessor"]
    clf = modelo.named_steps["classifier"]

    # Recupera os nomes das características transformadas
    nomes = np.array([
        n.split("__", 1)[-1]
        for n in pre.get_feature_names_out()
    ])

    # Seleciona as observações que serão explicadas
    rng = np.random.default_rng(seed)

    idx = rng.choice(
        len(X_explicar),
        size=min(n_amostras, len(X_explicar)),
        replace=False,
    )

    # Transforma apenas as observações selecionadas
    Xs = _para_denso(
        pre.transform(X_explicar.iloc[idx])
    )

    # Dados de referência para o explainer linear
    Xf = None

    if isinstance(clf, LogisticRegression):

        Xf = _para_denso(
            pre.transform(X_fundo)
        )

    # Calcula os valores SHAP
    sv, saida = calcular_valores_shap(
        clf,
        Xf,
        Xs,
    )

    print(f"Saída explicada: {saida}")

    print(
        f"Dados explicados: {len(Xs)} "
        f"instâncias sorteadas (seed={seed})."
    )

    print(f"Classe positiva: '{pos_label}'.")

    if isinstance(clf, LogisticRegression):
        print("Dados de referência: conjunto de treino.")
    else:
        print(
            "Referência: distribuição interna "
            "das árvores treinadas."
        )

    # Gera o gráfico beeswarm
    shap.summary_plot(
        sv,
        Xs,
        feature_names=nomes,
        show=False,
        max_display=15,
    )

    fig = plt.gcf()

    plt.title(
        f"SHAP beeswarm — {nome_dominio}: {pos_label}",
        pad=20,
    )

    plt.tight_layout()

    if arquivo:

        arquivo = Path(arquivo)

        arquivo.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig.savefig(
            arquivo,
            dpi=150,
            bbox_inches="tight",
        )

    if mostrar:
        plt.show()
    plt.close(fig)

    # Gera a tabela de interpretação
    tabela = gerar_tabela_importancia(
        sv,
        Xs,
        nomes,
    )

    print(
        "\nPrincipais características "
        "(apoio para interpretação):"
    )

    print(
        tabela.round(4).to_string(index=False)
    )

    if arquivo_tabela:

        arquivo_tabela = Path(arquivo_tabela)

        arquivo_tabela.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        tabela.to_csv(
            arquivo_tabela,
            index=False,
            encoding="utf-8",
        )

    return tabela
