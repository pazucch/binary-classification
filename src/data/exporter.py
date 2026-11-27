from pathlib import Path

from src.config import PROCESSED_DATA_DIR


def exportar_csv_das_bases(datasets, pasta=PROCESSED_DATA_DIR):
    """Exporta as bases tratadas para arquivos CSV."""

    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)

    arquivos_exportados = {}

    for nome, info in datasets.items():
        caminho = pasta / f"base_{nome}.csv"

        info["df"].to_csv(
            caminho,
            index=False,
            encoding="utf-8",
        )

        arquivos_exportados[nome] = caminho

    return arquivos_exportados