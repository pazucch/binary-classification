
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    auc,
    ConfusionMatrixDisplay,
)

from src.config import LIMIAR_DECISAO


def plot_curvas(y, probs_por_modelo, titulo, arquivo=None, mostrar=False):
    """Gera as curvas ROC e Precision-Recall dos modelos."""

    fig, (a1, a2) = plt.subplots(
        1, 2, figsize=(13, 5)
    )

    for nome, p in probs_por_modelo.items():

        # Curva ROC
        fpr, tpr, _ = roc_curve(y, p)

        a1.plot(
            fpr,
            tpr,
            label=(
                f"{nome} "
                f"(AUC-ROC = {roc_auc_score(y, p):.3f})"
            ),
        )

        # Curva Precision-Recall
        pr, rc, _ = precision_recall_curve(y, p)

        a2.plot(
            rc,
            pr,
            label=(
                f"{nome} "
                f"(AP = {average_precision_score(y, p):.3f}; "
                f"AUC-PR trap. = {auc(rc, pr):.3f})"
            ),
        )

    # Linha de referência da curva ROC
    a1.plot(
        [0, 1], [0, 1],
        "k--",
        label="Aleatório",
    )

    a1.set(
        title=f"Curva ROC — {titulo}",
        xlabel="Taxa de falsos positivos",
        ylabel="Taxa de verdadeiros positivos",
    )

    # Linha de referência da curva Precision-Recall
    a2.axhline(
        np.mean(y),
        color="k",
        ls="--",
        label=f"Prevalência = {np.mean(y):.3f}",
    )

    a2.set(
        title=f"Curva Precision-Recall — {titulo}",
        xlabel="Recall",
        ylabel="Precisão",
    )

    a1.legend(fontsize=8)
    a2.legend(fontsize=8)

    fig.tight_layout()

    if arquivo:
        arquivo = Path(arquivo)
        arquivo.parent.mkdir(parents=True, exist_ok=True)

        fig.savefig(
            arquivo,
            dpi=150,
            bbox_inches="tight",
        )

    if mostrar:
        plt.show()
    plt.close(fig)


def plot_matrizes(
    y,
    probs_por_modelo,
    titulo,
    limiar=LIMIAR_DECISAO,
    arquivo=None,
    mostrar=False
):
    """Gera as matrizes de confusão dos modelos."""

    n = len(probs_por_modelo)

    fig, axs = plt.subplots(
        1, n, figsize=(5 * n, 4.5)
    )

    axs = np.atleast_1d(axs)

    for ax, (nome, p) in zip(
        axs, probs_por_modelo.items()
    ):

        pred = (np.asarray(p) >= limiar).astype(int)

        ConfusionMatrixDisplay.from_predictions(
            y,
            pred,
            display_labels=["Negativo", "Positivo"],
            cmap=plt.cm.Blues,
            ax=ax,
            colorbar=False,
        )

        ax.set_title(
            f"{nome}\n{titulo} (limiar = {limiar})"
        )

    fig.tight_layout()

    if arquivo:
        arquivo = Path(arquivo)
        arquivo.parent.mkdir(parents=True, exist_ok=True)

        fig.savefig(
            arquivo,
            dpi=150,
            bbox_inches="tight",
        )
    if mostrar:
        plt.show()
    plt.close(fig)