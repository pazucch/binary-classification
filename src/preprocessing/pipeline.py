
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer


def montar_pipeline_numerico():
    """Cria o pipeline de transformação dos dados numéricos."""

    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
    ])


def montar_pipeline_categorico():
    """Cria o pipeline de transformação dos dados categóricos."""

    return Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )),
    ])


def montar_preprocessador_tabular(info):
    """Cria o pré-processador para dados tabulares."""

    transformacoes = [
        (
            "num",
            montar_pipeline_numerico(),
            info["colunas_numericas"],
        )
    ]

    if info["colunas_categoricas"]:
        transformacoes.append(
            (
                "cat",
                montar_pipeline_categorico(),
                info["colunas_categoricas"],
            )
        )

    return ColumnTransformer(transformacoes)


def montar_preprocessador_textual():
    """Cria o pré-processador para dados textuais."""

    return ColumnTransformer([
        (
            "tfidf",
            TfidfVectorizer(
                min_df=2,
                max_features=3000,
            ),
            "message",
        )
    ])


def montar_preprocessador(info):
    """Seleciona o pré-processador adequado ao tipo de dado."""

    tipo_dados = info["tipo_dados"]

    if tipo_dados == "tabular":
        return montar_preprocessador_tabular(info)

    if tipo_dados == "texto":
        return montar_preprocessador_textual()

    raise ValueError(
        f"tipo_dados desconhecido: {tipo_dados}"
    )