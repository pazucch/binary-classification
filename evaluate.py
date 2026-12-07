from time import perf_counter

import matplotlib
matplotlib.use("Agg")

from src.config import (
    CORTES_MANUAIS,
    LIMIAR_DECISAO,
    create_directories,
)

from src.models.persistence import carregar_resultados

from src.evaluation.final_evaluation import (
    etapa2_avaliar_teste,
)

def main(gerar_shap=True):
    """Executa a avaliação final dos modelos treinados."""

    inicio = perf_counter()

    print("=" * 90)
    print("CLASSIFICAÇÃO BINÁRIA — AVALIAÇÃO FINAL")
    print("=" * 90)

    create_directories()

    print("\nCarregando os modelos treinados...")

    resultados = carregar_resultados()

    print("\nIniciando avaliação no conjunto de teste...")

    tabela_final = etapa2_avaliar_teste(
        resultados=resultados,
        cortes=CORTES_MANUAIS,
        limiar=LIMIAR_DECISAO,
        largura_intervalo=10,
        gerar_shap=gerar_shap,
    )

    duracao = perf_counter() - inicio

    print("\n" + "=" * 90)
    print("AVALIAÇÃO FINAL CONCLUÍDA")
    print("=" * 90)

    print(f"\nDomínios avaliados: {len(tabela_final)}")

    print(f"Tempo total: {duracao / 60:.2f} minutos")

    print(
        "\nConsulte a pasta outputs/ "
        "para visualizar os resultados."
    )

    return tabela_final

if __name__ == "__main__":
    main()