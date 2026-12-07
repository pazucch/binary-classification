from time import perf_counter

import matplotlib
matplotlib.use("Agg")

from src.config import (
    CV_FOLDS,
    LIMIAR_DECISAO,
    create_directories,
)

from src.data.exporter import exportar_csv_das_bases

from src.data.loader import obter_dados

from src.models.training import etapa1_treinar_e_validar

from src.models.persistence import salvar_resultados


def main(n_jobs=-1):
    """Executa o treinamento e a validação dos modelos."""

    inicio = perf_counter()

    print("=" * 90)
    print("CLASSIFICAÇÃO BINÁRIA — TREINAMENTO")
    print("=" * 90)

    create_directories()

    print("\nCarregando os conjuntos de dados...")

    datasets = obter_dados()

    print("Exportando bases tratadas...")
    exportar_csv_das_bases(datasets)

    print("\nIniciando treinamento e validação...")

    resultados = etapa1_treinar_e_validar(
        datasets=datasets,
        cv_folds=CV_FOLDS,
        limiar=LIMIAR_DECISAO,
        largura_intervalo=10,
        n_jobs=n_jobs,
    )

    print("\nSalvando os modelos treinados...")

    arquivos = salvar_resultados(resultados)

    duracao = perf_counter() - inicio

    print("\n" + "=" * 90)
    print("TREINAMENTO CONCLUÍDO")
    print("=" * 90)

    for dominio, arquivo in arquivos.items():

        nome_modelo = resultados[dominio]["nome_modelo"]

        print(f"\nDomínio: {dominio}")
        print(f"Modelo selecionado: {nome_modelo}")
        print(f"Arquivo: {arquivo}")

    print(f"\nTempo total: {duracao / 60:.2f} minutos")

    print(
        "\nAnalise os resultados da validação "
        "antes de executar evaluate.py."
    )
    
if __name__ == "__main__":
    main()