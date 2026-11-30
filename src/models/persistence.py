import re
import unicodedata

import joblib

from pathlib import Path

from src.config import MODELS_DIR

def normalizar_nome(nome):
    """Normaliza um nome para utilização em arquivos."""

    nome = unicodedata.normalize("NFKD", nome)

    nome = (
        nome.encode("ascii", "ignore")
        .decode("ascii")
    )

    nome = nome.lower().strip()

    nome = re.sub(r"[^a-z0-9]+", "_", nome)

    nome = nome.strip("_")

    if not nome:
        raise ValueError("Nome de arquivo inválido.")

    return nome

def salvar_modelo(
    modelo,
    nome,
    pasta=MODELS_DIR,
):
    """Salva um modelo treinado em disco."""

    pasta = Path(pasta)

    pasta.mkdir(
        parents=True,
        exist_ok=True,
    )

    arquivo = pasta / f"{normalizar_nome(nome)}.joblib"

    joblib.dump(
        modelo,
        arquivo,
        compress=3,
    )

    return arquivo

def carregar_modelo(
    nome,
    pasta=MODELS_DIR,
):
    """Carrega um modelo previamente salvo."""

    pasta = Path(pasta)

    arquivo = pasta / f"{normalizar_nome(nome)}.joblib"

    if not arquivo.is_file():

        raise FileNotFoundError(
            f"Modelo não encontrado: {arquivo}"
        )

    return joblib.load(arquivo)

def salvar_resultados(
    resultados,
    pasta=MODELS_DIR,
):
    """Salva os resultados do treinamento por domínio."""

    pasta = Path(pasta)

    pasta.mkdir(
        parents=True,
        exist_ok=True,
    )

    arquivos = {}

    nomes_utilizados = set()

    for dominio in resultados:

        nome = normalizar_nome(dominio)

        if nome in nomes_utilizados:
            raise ValueError(
                f"Nome de domínio duplicado: {nome}"
            )

        nomes_utilizados.add(nome)

    for dominio, resultado in resultados.items():

        nome = normalizar_nome(dominio)

        arquivo = pasta / f"resultados_{nome}.joblib"

        conteudo = {
            "dominio": dominio,
            "resultado": resultado,
        }

        joblib.dump(
            conteudo,
            arquivo,
            compress=3,
        )

        arquivos[dominio] = arquivo

        print(f"Resultados salvos: {arquivo.name}")

    return arquivos

def carregar_resultados(
    pasta=MODELS_DIR,
):
    """Recupera os resultados salvos por domínio."""

    pasta = Path(pasta)

    arquivos = sorted(
        pasta.glob("resultados_*.joblib")
    )

    if not arquivos:

        raise FileNotFoundError(
            f"Nenhum resultado encontrado em: {pasta}"
        )

    resultados = {}

    for arquivo in arquivos:

        conteudo = joblib.load(arquivo)

        dominio = conteudo["dominio"]

        if dominio in resultados:

            raise ValueError(
                f"Domínio duplicado: {dominio}"
            )

        resultados[dominio] = conteudo["resultado"]

        print(f"Resultados carregados: {arquivo.name}")

    return resultados