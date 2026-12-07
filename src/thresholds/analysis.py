from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.thresholds.decision import (
    NOMES_FAIXAS,
    _validar_entrada,
    _validar_cortes,
    definir_faixas,
)

def resumo_faixas(y_true, y_prob, t1, t2):
    """Calcula a distribuição e os erros de cada faixa."""

    y_true, y_prob = _validar_entrada(y_true, y_prob)
    neg, manual, pos = definir_faixas(y_prob, t1, t2)

    N = len(y_true)
    total_pos = int((y_true == 1).sum())
    total_neg = int((y_true == 0).sum())

    regras = [
        f"prob < {t1 * 100:.2f}%",
        f"{t1 * 100:.2f}% <= prob < {t2 * 100:.2f}%",
        f"prob >= {t2 * 100:.2f}%",
    ]

    linhas = []

    for nome, regra, m in zip(
        NOMES_FAIXAS, regras, (neg, manual, pos)
    ):
        n = int(m.sum())
        p = int((y_true[m] == 1).sum())
        q = n - p

        linhas.append({
            "Faixa": nome,
            "Regra": regra,
            "N": n,
            "% da população (÷ N total)": 100 * n / N,
            "Positivos (n)": p,
            "Negativos (n)": q,
            "% positivos na faixa (÷ N da faixa)": (
                100 * p / n if n else np.nan
            ),
            "% negativos na faixa (÷ N da faixa)": (
                100 * q / n if n else np.nan
            ),
        })

    tabela = pd.DataFrame(linhas)

    fn = int(((y_true == 1) & neg).sum())
    fp = int(((y_true == 0) & pos).sum())

    erros = {
        "N total": N,
        "Total de positivos": total_pos,
        "Total de negativos": total_neg,

        "FN automáticos (n)": fn,

        "FN / total de positivos (%)": (
            100 * fn / total_pos
            if total_pos else np.nan
        ),

        "FN / instâncias da faixa negativa automática (%)": (
            100 * fn / neg.sum()
            if neg.sum() else np.nan
        ),

        "FP automáticos (n)": fp,

        "FP / total de negativos (%)": (
            100 * fp / total_neg
            if total_neg else np.nan
        ),

        "FP / instâncias da faixa positiva automática (%)": (
            100 * fp / pos.sum()
            if pos.sum() else np.nan
        ),
    }

    return tabela, erros


def imprimir_resumo(tabela, erros):
    """Exibe a distribuição das faixas e os erros automáticos."""

    print(tabela.round(2).to_string(index=False))

    print("\nErros das decisões automáticas:")

    print(
        f"FN automáticos: "
        f"{erros['FN automáticos (n)']} de "
        f"{erros['Total de positivos']} positivos"
    )

    print(
        f"FN / total de positivos: "
        f"{erros['FN / total de positivos (%)']:.2f}%"
    )

    print(
        f"FN / faixa negativa automática: "
        f"{erros['FN / instâncias da faixa negativa automática (%)']:.2f}%"
    )

    print(
        f"\nFP automáticos: "
        f"{erros['FP automáticos (n)']} de "
        f"{erros['Total de negativos']} negativos"
    )

    print(
        f"FP / total de negativos: "
        f"{erros['FP / total de negativos (%)']:.2f}%"
    )

    print(
        f"FP / faixa positiva automática: "
        f"{erros['FP / instâncias da faixa positiva automática (%)']:.2f}%"
    )

def analisar_pontos_corte(
    y_true,
    y_prob,
    t1=None,
    t2=None,
    largura_intervalo=10,
    nome_base="",
    nome_classe_positiva="Positivo",
    conjunto="Teste",
    ylim_max=100,
    arquivo_png=None,
    denominador_vermelho="positivos",
    mostrar_rotulos=True,
    mostrar=False
):
    """Analisa a distribuição das probabilidades previstas."""

    y_true, y_prob = _validar_entrada(y_true, y_prob)
    N = len(y_true)

    if not (0 < largura_intervalo <= 100):
        raise ValueError(
            "largura_intervalo deve estar em (0, 100]."
        )

    if (t1 is None) != (t2 is None):
        raise ValueError(
            "Informe ambos os cortes ou nenhum deles."
        )

    if t1 is not None:
        _validar_cortes(t1, t2)

    bins_pct = np.append(
        np.arange(0, 100, largura_intervalo),
        100.0,
    )

    bins = bins_pct / 100

    hist_todas, _ = np.histogram(
        y_prob, bins=bins
    )

    hist_pos, _ = np.histogram(
        y_prob[y_true == 1], bins=bins
    )

    assert hist_todas.sum() == N

    pct_todas = 100 * hist_todas / N
    total_pos = int((y_true == 1).sum())

    if denominador_vermelho == "positivos":

        den_v = total_pos
        txt_v = f"% dos {total_pos} positivos"

    elif denominador_vermelho == "total":

        den_v = N
        txt_v = f"% de {N} (total)"

    else:
        raise ValueError(
            "denominador_vermelho deve ser "
            "'positivos' ou 'total'."
        )

    pct_pos = (
        100 * hist_pos / den_v
        if den_v
        else np.zeros_like(hist_pos, dtype=float)
    )

    centros = (bins_pct[:-1] + bins_pct[1:]) / 2
    larguras = np.diff(bins_pct)
    w = larguras * 0.42

    fig, ax = plt.subplots(figsize=(13, 6.5))

    b_azul = ax.bar(
        centros - w / 2,
        pct_todas,
        width=w,
        color="blue",
        label=f"Todas as instâncias — % de {N} (total)",
    )

    b_verm = ax.bar(
        centros + w / 2,
        pct_pos,
        width=w,
        color="red",
        label=f"Rótulo real positivo: {total_pos} — {txt_v}",
    )

    if mostrar_rotulos:
        rot = 90 if largura_intervalo < 5 else 0

        for barras, vals, cor in (
            (b_azul, pct_todas, "blue"),
            (b_verm, pct_pos, "red"),
        ):
            ax.bar_label(
                barras,
                labels=[
                    f"{v:.1f}%" if v > 0 else ""
                    for v in vals
                ],
                fontsize=7,
                padding=2,
                color=cor,
                rotation=rot,
            )

    tabela = erros = None

    if t1 is not None and t2 is not None:

        tabela, erros = resumo_faixas(
            y_true, y_prob, t1, t2
        )

        c1, c2 = t1 * 100, t2 * 100

        intervalos = [
            (0, c1),
            (c1, c2),
            (c2, 100),
        ]

        cores = [
            "#fde0dd",
            "#fff7bc",
            "#d9f0d3",
        ]

        for (a, b), cor in zip(intervalos, cores):
            ax.axvspan(
                a, b,
                color=cor,
                alpha=0.45,
                zorder=0,
            )

        ax.axvline(
            c1, color="black", ls="--",
            lw=1.5, label=f"t1 = {c1:.2f}%"
        )

        ax.axvline(
            c2, color="black", ls=":",
            lw=1.8, label=f"t2 = {c2:.2f}%"
        )

        for (a, b), (_, linha) in zip(
            intervalos, tabela.iterrows()
        ):
            if b - a <= 0:
                continue

            pct_pos_faixa = linha["% positivos na faixa (÷ N da faixa)"]
            txt_pos = (
                f"{pct_pos_faixa:.1f}% positivos"
                if pd.notna(pct_pos_faixa)
                else "N/A"
            )
            
            ax.text(
                (a + b) / 2,
                ylim_max * 0.97,
                f"{linha['Faixa']}\n"
                f"{linha['% da população (÷ N total)']:.1f}% da pop.\n"
                f"{txt_pos}",
                ha="center",
                va="top",
                fontsize=9,
            )

    ax.set_xlim(0, 100)
    ax.set_ylim(0, ylim_max)

    ax.set_xticks(
        np.arange(0, 101, max(largura_intervalo, 5))
    )

    ax.set_xlabel(
        "Probabilidade estimada da classe positiva (%)"
    )

    ax.set_ylabel(
        f"% do grupo — azul: ÷ total ({conjunto.lower()}); "
        f"vermelho: ÷ "
        f"{'positivos' if denominador_vermelho == 'positivos' else 'total'}"
    )

    ax.set_title(
        f"Distribuição das probabilidades — "
        f"{nome_base} ({conjunto}, N = {N})"
    )

    ax.grid(axis="y", alpha=0.3)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.1),
        ncol=2,
    )

    fig.tight_layout()

    if arquivo_png:

        arquivo_png = Path(arquivo_png)

        arquivo_png.parent.mkdir(
            parents=True, exist_ok=True
        )

        fig.savefig(
            arquivo_png,
            dpi=150,
            bbox_inches="tight",
        )

    if mostrar:
        plt.show()
    plt.close(fig)

    if tabela is not None:

        print(
            f"\n>>> Resumo das faixas — "
            f"{nome_base} — {conjunto} "
            f"(positivo = '{nome_classe_positiva}')"
        )

        imprimir_resumo(tabela, erros)

    return {
        "tabela_faixas": tabela,
        "erros": erros,
        "hist_todas_pct": pct_todas,
        "hist_positivos_pct": pct_pos,
    }


def tabela_candidatos_corte(
    y_true,
    y_prob,
    candidatos_t1=None,
    candidatos_t2=None,
):
    """Gera tabelas de apoio à escolha manual dos cortes."""

    y_true, y_prob = _validar_entrada(y_true, y_prob)

    if candidatos_t1 is None:
        candidatos_t1 = np.round(
            np.arange(0.05, 0.55, 0.05), 2
        )

    if candidatos_t2 is None:
        candidatos_t2 = np.round(
            np.arange(0.50, 0.96, 0.05), 2
        )

    N = len(y_true)

    tp = int((y_true == 1).sum())
    tn = int((y_true == 0).sum())

    l1 = []

    for t in candidatos_t1:

        if not 0 <= t <= 1:
            raise ValueError("Candidato t1 inválido.")

        m = y_prob < t
        fn = int(((y_true == 1) & m).sum())

        l1.append({
            "t1": t,

            "% da população abaixo de t1 (÷ N)": (
                100 * m.sum() / N
            ),

            "FN (positivos abaixo de t1)": fn,

            "FN ÷ total de positivos (%)": (
                100 * fn / tp if tp else np.nan
            ),

            "FN ÷ instâncias abaixo de t1 (%)": (
                100 * fn / m.sum()
                if m.sum() else np.nan
            ),
        })

    l2 = []

    for t in candidatos_t2:

        if not 0 <= t <= 1:
            raise ValueError("Candidato t2 inválido.")

        m = y_prob >= t
        fp = int(((y_true == 0) & m).sum())

        l2.append({
            "t2": t,

            "% da população >= t2 (÷ N)": (
                100 * m.sum() / N
            ),

            "FP (negativos >= t2)": fp,

            "FP ÷ total de negativos (%)": (
                100 * fp / tn if tn else np.nan
            ),

            "FP ÷ instâncias >= t2 (%)": (
                100 * fp / m.sum()
                if m.sum() else np.nan
            ),
        })

    return (
        pd.DataFrame(l1).round(2),
        pd.DataFrame(l2).round(2),
    )

def analisar_pontos_corte_csv(
    caminho_csv,
    t1,
    t2,
    col_rotulo="y_true",
    col_prob="y_prob",
    **kw,
):
    """Analisa os pontos de corte a partir de um CSV."""

    dados = pd.read_csv(caminho_csv)

    return analisar_pontos_corte(
        dados[col_rotulo],
        dados[col_prob],
        t1=t1,
        t2=t2,
        **kw,
    )
