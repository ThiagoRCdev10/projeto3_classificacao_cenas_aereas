
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from config import (
    CLASSES,
    CLASS_NAMES_PT,
    SPLITS_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    FIGURES_DIR,
    BATCH_SIZE,
)

from src.dataset import carregar_particao


EXPERIMENTOS = [
    ("MLP-A-128", 128),
    ("MLP-B-128", 128),
    ("CNN-A-128", 128),
    ("CNN-B-128", 128),
    ("CNN-A-256", 256),
    ("CNN-B-256", 256),
]


def localizar_arquivos(nome):
    """
    Localiza o melhor modelo e o histórico correspondente.

    Aceita os nomes antigos e os novos nomes com data e hora.
    """

    pasta_modelo = MODELS_DIR / nome

    modelos_salvos = list(pasta_modelo.glob("melhor_*.keras"))

    if modelos_salvos:
        # Seleciona o modelo da execução mais recente.
        caminho = max(
            modelos_salvos,
            key=lambda p: p.stat().st_mtime,
        )

        # Recupera o histórico da mesma execução.
        execucao = caminho.stem.replace("melhor_", "")

        historico_path = (
            pasta_modelo / f"historico_{execucao}.csv"
        )

    else:
        # Compatibilidade com os arquivos das execuções antigas.
        caminho = pasta_modelo / "melhor.keras"
        historico_path = pasta_modelo / "historico.csv"

    if not caminho.exists():
        return None, None

    return caminho, historico_path


def plotar_curvas(nome, historico_path):

    if not historico_path.exists():
        print(
            f"[AVISO] Histórico não encontrado para {nome}."
        )
        return

    hist = pd.read_csv(historico_path)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for coluna in ["loss", "val_loss"]:
        if coluna in hist.columns:
            axes[0].plot(hist[coluna], label=coluna)

    for coluna in ["accuracy", "val_accuracy"]:
        if coluna in hist.columns:
            axes[1].plot(hist[coluna], label=coluna)

    axes[0].set_title(f"{nome} — perda")
    axes[1].set_title(f"{nome} — acurácia")

    for ax in axes:
        ax.set_xlabel("Época")
        ax.legend()
        ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / f"curvas_{nome}.png",
        dpi=160,
    )

    plt.close(fig)


def main():

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    splits = SPLITS_DIR / "splits.csv"

    if not splits.exists():
        raise SystemExit(
            "Não encontrei dados/splits/splits.csv."
        )

    # Carrega os dados de teste uma única vez para recuperar
    # os nomes dos arquivos na mesma ordem das previsões.
    test_df = pd.read_csv(splits)

    test_df = (
        test_df[test_df["particao"] == "teste"]
        .reset_index(drop=True)
    )

    resumo = []
    relatorios = []
    previsoes = []

    for nome, resolucao in EXPERIMENTOS:

        caminho, historico_path = localizar_arquivos(nome)

        if caminho is None:
            print(
                f"[PULADO] Modelo não encontrado: {nome}"
            )
            continue

        print(f"\nAvaliando {nome}...")
        print(f"Modelo: {caminho.name}")

        # Carrega a partição de teste sem embaralhamento
        # e sem aumento artificial de dados.
        teste = carregar_particao(
            splits,
            "teste",
            resolucao,
            BATCH_SIZE,
            False,
        )

        # Recupera os rótulos reais.
        y_true = np.concatenate(
            [y.numpy() for _, y in teste]
        )

        # Carrega o melhor modelo salvo.
        modelo = tf.keras.models.load_model(caminho)

        # Realiza as previsões.
        probabilidades = modelo.predict(
            teste,
            verbose=1,
        )

        y_pred = np.argmax(probabilidades, axis=1)

        confianca = np.max(probabilidades, axis=1)

        # Confere se os dados estão alinhados.
        if not (
            len(test_df)
            == len(y_true)
            == len(y_pred)
            == len(confianca)
        ):
            raise RuntimeError(
                f"Quantidade de previsões incompatível em {nome}. "
                f"Arquivos: {len(test_df)}, "
                f"rótulos: {len(y_true)}, "
                f"previsões: {len(y_pred)}."
            )

        # Métricas gerais.
        resumo.append({
            "experimento": nome,
            "acuracia": accuracy_score(y_true, y_pred),
            "f1_macro": f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            ),
            "parametros": modelo.count_params(),
            "tamanho_modelo_bytes": caminho.stat().st_size,
        })

        # Métricas por classe.
        rel = classification_report(
            y_true,
            y_pred,
            labels=list(range(len(CLASSES))),
            target_names=CLASSES,
            output_dict=True,
            zero_division=0,
        )

        for classe in CLASSES:
            relatorios.append({
                "experimento": nome,
                "classe": classe,
                **rel[classe],
            })

        # Matriz de confusão.
        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=list(range(len(CLASSES))),
        )

        fig, ax = plt.subplots(figsize=(11, 9))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=CLASS_NAMES_PT,
            yticklabels=CLASS_NAMES_PT,
            ax=ax,
        )

        ax.set_xlabel("Classe prevista")
        ax.set_ylabel("Classe real")
        ax.set_title(f"Matriz de confusão — {nome}")

        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)

        fig.tight_layout()

        fig.savefig(
            FIGURES_DIR / f"matriz_{nome}.png",
            dpi=160,
        )

        plt.close(fig)

        # Matriz de confusão normalizada.
        cm_norm = (
            cm.astype(float)
            / np.maximum(
                cm.sum(axis=1, keepdims=True),
                1,
            )
        )

        fig, ax = plt.subplots(figsize=(11, 9))

        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            vmin=0,
            vmax=1,
            xticklabels=CLASS_NAMES_PT,
            yticklabels=CLASS_NAMES_PT,
            ax=ax,
        )

        ax.set_xlabel("Classe prevista")
        ax.set_ylabel("Classe real")
        ax.set_title(
            f"Matriz normalizada por classe real — {nome}"
        )

        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)

        fig.tight_layout()

        fig.savefig(
            FIGURES_DIR / f"matriz_normalizada_{nome}.png",
            dpi=160,
        )

        plt.close(fig)

        # Salva as previsões associadas aos arquivos corretos.
        for i, row in test_df.iterrows():

            previsoes.append({
                "experimento": nome,
                "arquivo": row["arquivo"],
                "classe_real": CLASSES[int(y_true[i])],
                "classe_prevista": CLASSES[int(y_pred[i])],
                "confianca": float(confianca[i]),
                "correto": bool(y_true[i] == y_pred[i]),
            })

        # Gera as curvas usando o histórico correspondente.
        plotar_curvas(nome, historico_path)

        print(
            f"Concluído: {nome} | "
            f"Acurácia: {resumo[-1]['acuracia']:.4f} | "
            f"F1 macro: {resumo[-1]['f1_macro']:.4f}"
        )

    if resumo:

        # Salva métricas gerais.
        resumo_df = pd.DataFrame(resumo)

        resumo_df.to_csv(
            RESULTS_DIR / "metricas_resumo.csv",
            index=False,
        )

        # Salva métricas por classe.
        pd.DataFrame(relatorios).to_csv(
            RESULTS_DIR / "metricas_por_classe.csv",
            index=False,
        )

        # Salva previsões do conjunto de teste.
        pred_df = pd.DataFrame(previsoes)

        pred_df.to_csv(
            RESULTS_DIR / "previsoes_teste.csv",
            index=False,
        )

        # Seleciona o modelo de referência pelo maior
        # F1 macro de validação registrado.
        logs_path = RESULTS_DIR / "experimentos.csv"

        if logs_path.exists():

            logs = pd.read_csv(logs_path)

            logs = logs[
                logs["experimento"].isin(
                    resumo_df["experimento"]
                )
            ]

            if not logs.empty:

                # Se houver execuções repetidas, considera
                # o maior F1 de validação de cada experimento.
                melhores_validacao = (
                    logs.groupby("experimento")[
                        "f1_macro_validacao"
                    ].max()
                )

                melhor = melhores_validacao.idxmax()

                # Salva até seis erros do modelo de referência.
                erros = pred_df[
                    (pred_df["experimento"] == melhor)
                    & (~pred_df["correto"])
                ].head(6)

                erros.to_csv(
                    RESULTS_DIR
                    / "seis_erros_modelo_referencia.csv",
                    index=False,
                )

                print(
                    f"\nModelo de referência pela validação: {melhor}"
                )

                print(
                    "Erros de teste salvos em "
                    "seis_erros_modelo_referencia.csv."
                )

        print("\nResumo de teste:")
        print(resumo_df.to_string(index=False))

        print("\nAvaliação concluída.")

    else:

        print(
            "\nNenhum checkpoint encontrado. "
            "Verifique os modelos salvos."
        )


if __name__ == "__main__":
    main()
