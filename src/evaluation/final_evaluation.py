
import numpy as np
import pandas as pd

from src.config import (
    LIMIAR_DECISAO,
    CORTES_MANUAIS,
    FIGURES_DIR,
    METRICS_DIR,
    PREDICTIONS_DIR,
    create_directories,
)

from src.evaluation.metrics import calcular_metricas

from src.evaluation.plots import (
    plot_curvas,
    plot_matrizes,
)

from src.thresholds.decision import _validar_cortes

from src.thresholds.analysis import (
    resumo_faixas,
    imprimir_resumo,
    analisar_pontos_corte,
)

from src.explainability.shap_analysis import grafico_shap


def validar_cortes_manuais(resultados, cortes):
    """Valida os pontos de corte de todos os domínios."""

    for dominio in resultados:

        c = cortes.get(dominio, {})

        if c.get("t1") is None or c.get("t2") is None:
            raise ValueError(
                f"Defina t1 e t2 manualmente "
                f"para '{dominio}' em CORTES_MANUAIS."
            )

        _validar_cortes(c["t1"], c["t2"])


def avaliar_modelo(
    dominio,
    resultado,
    limiar=LIMIAR_DECISAO,
):
    """Avalia o modelo selecionado no conjunto de teste."""

    info = resultado["info"]
    modelo = resultado["modelo"]
    nome = resultado["nome_modelo"]

    y_test = np.asarray(resultado["y_test"])

    p_test = modelo.predict_proba(
        resultado["X_test"]
    )[:, 1]

    print("\n" + "=" * 90)
    print(f"TESTE FINAL — {dominio} — {nome}")
    print(f"Classe positiva: {info['pos_label']}")
    print(f"Hiperparâmetros: {resultado['params']}")
    print("=" * 90)

    metricas = calcular_metricas(
        y_test,
        p_test,
        limiar,
    )

    print(f"\nMétricas no teste (limiar = {limiar}):")

    for k, v in metricas.items():

        if k != "Limiar de decisão":
            print(f"  {k}: {v:.4f}")

    print(
        "\nObs.: Average Precision e AUC-PR "
        "trapezoidal são métricas diferentes."
    )

    plot_matrizes(
        y_test,
        {nome: p_test},
        "Teste",
        limiar=limiar,
        arquivo=(
            FIGURES_DIR
            / f"matriz_teste_{dominio}.png"
        ),
    )

    plot_curvas(
        y_test,
        {nome: p_test},
        f"Teste — {dominio}",
        arquivo=(
            FIGURES_DIR
            / f"curvas_teste_{dominio}.png"
        ),
    )

    return {
        "metricas": metricas,
        "y_test": y_test,
        "p_test": p_test,
    }


def avaliar_pontos_corte(
    dominio,
    resultado,
    avaliacao,
    cortes,
    largura_intervalo=10,
):
    """Aplica os cortes da validação ao conjunto de teste."""

    info = resultado["info"]
    nome = resultado["nome_modelo"]

    t1 = cortes["t1"]
    t2 = cortes["t2"]

    print("\n" + "-" * 90)

    print(
        f"PONTOS DE CORTE ESCOLHIDOS NA VALIDAÇÃO: "
        f"t1 = {t1 * 100:.2f}% | "
        f"t2 = {t2 * 100:.2f}%"
    )

    print(
        f"Justificativa: "
        f"{cortes.get('justificativa', '')}"
    )

    print("-" * 90)

    # Resultados na validação
    print("\n[Referência] Resultados na VALIDAÇÃO:")

    tabela_val, erros_val = resumo_faixas(
        resultado["y_val"],
        resultado["p_val"],
        t1,
        t2,
    )

    imprimir_resumo(tabela_val, erros_val)

    # Resultados no teste
    print("\n[Resultado final] Resultados no TESTE:")

    analise = analisar_pontos_corte(
        avaliacao["y_test"],
        avaliacao["p_test"],
        t1=t1,
        t2=t2,
        largura_intervalo=largura_intervalo,
        nome_base=f"{dominio} — {nome}",
        nome_classe_positiva=info["pos_label"],
        conjunto="Teste",
        arquivo_png=(
            FIGURES_DIR
            / f"hist_teste_{dominio}.png"
        ),
    )

    tabela_teste = analise["tabela_faixas"]
    erros_teste = analise["erros"]

    # Exportação das tabelas
    tabela_val.to_csv(
        METRICS_DIR
        / f"faixas_validacao_{dominio}.csv",
        index=False,
    )

    tabela_teste.to_csv(
        METRICS_DIR
        / f"faixas_teste_{dominio}.csv",
        index=False,
    )

    pd.DataFrame([erros_val]).to_csv(
        METRICS_DIR
        / f"erros_validacao_{dominio}.csv",
        index=False,
    )

    pd.DataFrame([erros_teste]).to_csv(
        METRICS_DIR
        / f"erros_teste_{dominio}.csv",
        index=False,
    )

    return {
        "tabela_val": tabela_val,
        "erros_val": erros_val,
        "tabela_teste": tabela_teste,
        "erros_teste": erros_teste,
    }


def etapa2_avaliar_teste(
    resultados,
    cortes=CORTES_MANUAIS,
    limiar=LIMIAR_DECISAO,
    largura_intervalo=10,
    gerar_shap=True,
):
    """Executa a avaliação final dos modelos selecionados."""

    validar_cortes_manuais(resultados, cortes)

    create_directories()

    finais = []

    for dominio, resultado in resultados.items():

        info = resultado["info"]
        modelo = resultado["modelo"]
        nome = resultado["nome_modelo"]

        # Métricas tradicionais e gráficos
        avaliacao = avaliar_modelo(
            dominio,
            resultado,
            limiar,
        )

        finais.append({
            "Domínio": dominio,
            "Modelo": nome,
            **avaliacao["metricas"],
        })

        # Explicabilidade
        if gerar_shap:

            print("\nSHAP (melhor modelo):")

            try:

                grafico_shap(
                    modelo=modelo,
                    X_fundo=resultado["X_train"],
                    X_explicar=resultado["X_test"],
                    nome_dominio=dominio,
                    pos_label=info["pos_label"],
                    arquivo=(
                        FIGURES_DIR
                        / f"shap_{dominio}.png"
                    ),
                    arquivo_tabela=(
                        METRICS_DIR
                        / f"shap_{dominio}.csv"
                    ),
                )

            except Exception as e:

                print(
                    f"Não foi possível gerar o SHAP: "
                    f"{type(e).__name__}: {e}"
                )

        # Estratégia de duplo limiar
        avaliar_pontos_corte(
            dominio=dominio,
            resultado=resultado,
            avaliacao=avaliacao,
            cortes=cortes[dominio],
            largura_intervalo=largura_intervalo,
        )

        # Exportação das probabilidades
        pd.DataFrame({
            "y_true": avaliacao["y_test"],
            "y_prob": avaliacao["p_test"],
        }).to_csv(
            PREDICTIONS_DIR
            / f"predicoes_teste_{dominio}.csv",
            index=False,
        )

    # Consolidação dos resultados
    tabela_final = pd.DataFrame(finais)

    tabela_final.to_csv(
        METRICS_DIR / "tabela_final_teste.csv",
        index=False,
    )

    print("\n" + "=" * 90)
    print("RESUMO FINAL — TESTE")
    print("=" * 90)

    print(
        tabela_final.round(4).to_string(index=False)
    )

    return tabela_final