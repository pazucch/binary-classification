import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV,
)

from sklearn.pipeline import Pipeline

from src.config import (
    RANDOM_STATE,
    CV_FOLDS,
    TEST_SIZE,
    VALIDATION_SIZE,
    LIMIAR_DECISAO,
    FIGURES_DIR,
    METRICS_DIR,
    PREDICTIONS_DIR,
    create_directories,
)

from src.preprocessing.pipeline import montar_preprocessador
from src.models.estimators import definir_modelos

from src.evaluation.metrics import calcular_metricas

from src.evaluation.plots import (
    plot_curvas,
    plot_matrizes,
)

from src.thresholds.analysis import (
    analisar_pontos_corte,
    tabela_candidatos_corte,
)


def dividir_dados(info):
    """Divide os dados em treino, validação e teste."""

    df = info["df"].copy()

    X = df.drop(columns=[info["target_col"]])
    y = df[info["target_col"]].astype(int)

    if not (
        0 < TEST_SIZE < 1
        and 0 < VALIDATION_SIZE < 1 - TEST_SIZE
    ):
        raise ValueError(
            "Proporções de teste e validação inválidas."
        )

    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    proporcao_validacao = (
        VALIDATION_SIZE / (1 - TEST_SIZE)
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=proporcao_validacao,
        random_state=RANDOM_STATE,
        stratify=y_dev,
    )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
    }


def treinar_modelos(
    info,
    X_train,
    y_train,
    X_val,
    y_val,
    cv_folds=CV_FOLDS,
    limiar=LIMIAR_DECISAO,
    n_jobs=-1,
):
    """Treina e compara os classificadores."""

    modelos, grids = definir_modelos()

    metrica = info["metrica_selecao"]

    cv = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    linhas = []
    probs_val = {}
    grids_ajustados = {}

    for nome, clf in modelos.items():

        print(f"\nTreinando: {nome}")

        pipe = Pipeline([
            (
                "preprocessor",
                montar_preprocessador(info),
            ),
            (
                "classifier",
                clf,
            ),
        ])

        gs = GridSearchCV(
            estimator=pipe,
            param_grid=grids[nome],
            cv=cv,
            scoring=metrica,
            n_jobs=n_jobs,
            refit=True,
        )

        # Ajuste exclusivamente no conjunto de treino
        gs.fit(X_train, y_train)

        p_val = gs.best_estimator_.predict_proba(
            X_val
        )[:, 1]

        probs_val[nome] = p_val
        grids_ajustados[nome] = gs

        m = calcular_metricas(
            y_val,
            p_val,
            limiar,
        )

        score_val = (
            m["AP (Average Precision)"]
            if metrica == "average_precision"
            else m["AUC-ROC"]
        )

        linhas.append({
            "Modelo": nome,

            f"{metrica} (CV)": gs.best_score_,

            f"{metrica} (validação)": score_val,

            **{
                k: v
                for k, v in m.items()
                if k != "Limiar de decisão"
            },

            "Melhores hiperparâmetros": (
                str(gs.best_params_)
            ),
        })

        print(
            f"Melhor score CV: {gs.best_score_:.4f}"
        )

        print(
            f"Score de validação: {score_val:.4f}"
        )

    tabela = pd.DataFrame(linhas)

    coluna_selecao = f"{metrica} (validação)"

    melhor = tabela.loc[
        tabela[coluna_selecao].idxmax(),
        "Modelo",
    ]

    return {
        "tabela": tabela,
        "probs_val": probs_val,
        "melhor": melhor,
        "gs_best": grids_ajustados[melhor],
    }

def gerar_resultados_validacao(
    dominio,
    info,
    y_val,
    resultado,
    limiar=LIMIAR_DECISAO,
    largura_intervalo=10,
):
    """Gera e exporta os resultados da validação."""

    create_directories()

    tabela = resultado["tabela"]
    probs_val = resultado["probs_val"]
    melhor = resultado["melhor"]

    p_best = probs_val[melhor]

    tabela.to_csv(
        METRICS_DIR / f"tabela_validacao_{dominio}.csv",
        index=False,
    )

    plot_curvas(
        y_val,
        probs_val,
        f"Validação — {dominio}",
        arquivo=(
            FIGURES_DIR
            / f"curvas_validacao_{dominio}.png"
        ),
    )

    plot_matrizes(
        y_val,
        probs_val,
        "Validação",
        limiar=limiar,
        arquivo=(
            FIGURES_DIR
            / f"matrizes_validacao_{dominio}.png"
        ),
    )

    print("\n" + "-" * 90)
    print(f"APOIO À ESCOLHA DOS CORTES — {dominio}")
    print("Dados de VALIDAÇÃO")
    print("-" * 90)

    analisar_pontos_corte(
        y_val,
        p_best,
        largura_intervalo=largura_intervalo,
        nome_base=dominio,
        nome_classe_positiva=info["pos_label"],
        conjunto="Validação",
        arquivo_png=(
            FIGURES_DIR
            / f"hist_validacao_{dominio}.png"
        ),
    )

    c1, c2 = tabela_candidatos_corte(
        y_val,
        p_best,
    )

    print("\nCandidatos a t1:")
    print(c1.to_string(index=False))

    print("\nCandidatos a t2:")
    print(c2.to_string(index=False))

    c1.to_csv(
        METRICS_DIR / f"candidatos_t1_{dominio}.csv",
        index=False,
    )

    c2.to_csv(
        METRICS_DIR / f"candidatos_t2_{dominio}.csv",
        index=False,
    )

    pd.DataFrame({
        "y_true": y_val.to_numpy(),
        "y_prob": p_best,
    }).to_csv(
        PREDICTIONS_DIR
        / f"predicoes_validacao_{dominio}.csv",
        index=False,
    )

def etapa1_treinar_e_validar(
    datasets,
    cv_folds=CV_FOLDS,
    limiar=LIMIAR_DECISAO,
    largura_intervalo=10,
    n_jobs=-1,
):
    """Executa o treinamento e a validação dos modelos."""

    resultados = {}

    for dominio, info in datasets.items():

        print("\n" + "=" * 90)

        print(
            f"DOMÍNIO: {dominio} | "
            f"Classe positiva: {info['pos_label']}"
        )

        print("=" * 90)

        y = info["df"][info["target_col"]].astype(int)

        dist = pd.DataFrame({
            "Quantidade": (
                y.value_counts().sort_index()
            ),
            "Percentual (%)": (
                y.value_counts(normalize=True)
                .sort_index()
                .mul(100)
                .round(2)
            ),
        })

        dist = dist.rename(index={
            0: "0 = negativo",
            1: "1 = positivo (classe positiva)",
        })

        print(dist.to_string())

        dados = dividir_dados(info)

        print(
            f"\nTreino: {len(dados['y_train'])} | "
            f"Validação: {len(dados['y_val'])} | "
            f"Teste: {len(dados['y_test'])}"
        )

        print(
            f"Métrica-alvo: "
            f"{info['metrica_selecao']}"
        )

        print(
            f"Justificativa: "
            f"{info['justificativa_metrica']}"
        )

        resultado = treinar_modelos(
            info=info,
            X_train=dados["X_train"],
            y_train=dados["y_train"],
            X_val=dados["X_val"],
            y_val=dados["y_val"],
            cv_folds=cv_folds,
            limiar=limiar,
            n_jobs=n_jobs,
        )

        tabela = resultado["tabela"]
        melhor = resultado["melhor"]
        gs_best = resultado["gs_best"]

        print(
            f"\nTABELA COMPARATIVA — "
            f"VALIDAÇÃO ({dominio})"
        )

        print(
            tabela.drop(
                columns=["Melhores hiperparâmetros"]
            ).round(4).to_string(index=False)
        )

        print(f"\nMelhor modelo: {melhor}")
        print(f"Hiperparâmetros: {gs_best.best_params_}")

        gerar_resultados_validacao(
            dominio=dominio,
            info=info,
            y_val=dados["y_val"],
            resultado=resultado,
            limiar=limiar,
            largura_intervalo=largura_intervalo,
        )

        info_sem_df = {
            k: v for k, v in info.items() if k != "df"
        }

        resultados[dominio] = {
            "info": info_sem_df,

            "modelo": gs_best.best_estimator_,

            "nome_modelo": melhor,

            "params": gs_best.best_params_,

            "X_train": dados["X_train"],

            "X_test": dados["X_test"],

            "y_val": dados["y_val"].to_numpy(),

            "y_test": dados["y_test"].to_numpy(),

            "p_val": resultado["probs_val"][melhor],
            
            "tabela_val": tabela,
        }

    print("\nEtapa 1 concluída.")

    print(
        "Defina t1 e t2 manualmente "
        "a partir dos resultados da validação."
    )

    return resultados