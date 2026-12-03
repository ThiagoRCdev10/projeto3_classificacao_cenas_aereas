from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "modelos"
RESULTS_DIR = ROOT / "resultados"
FIGURES_DIR = RESULTS_DIR / "figuras"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

EXPERIMENTOS = [
    "MLP-A-128",
    "MLP-B-128",
    "CNN-A-128",
    "CNN-B-128",
    "CNN-A-256",
    "CNN-B-256",
]

CLASSES = [
    "airport",
    "beach",
    "circular_farmland",
    "dense_residential",
    "desert",
    "forest",
    "harbor",
    "mountain",
    "river",
    "storage_tank",
]

LABELS_PT = [
    "Aeroporto",
    "Praia",
    "Agric. Circ.",
    "Resid. Densa",
    "Deserto",
    "Floresta",
    "Porto",
    "Montanha",
    "Rio",
    "Tanques",
]


def localizar_historico(nome):
    pasta = MODELS_DIR / nome
    candidatos = list(pasta.glob("historico_*.csv"))
    if candidatos:
        return max(candidatos, key=lambda p: p.stat().st_mtime)
    padrao = pasta / "historico.csv"
    return padrao if padrao.exists() else None


def gerar_paineis_curvas(exp_df):
    epocas_melhor = dict(
        zip(exp_df["experimento"], exp_df["epoca_melhor"])
    )

    for metrica, val_metrica, titulo_y, sufixo in [
        ("loss", "val_loss", "Perda (Cross-Entropy)", "perda"),
        ("accuracy", "val_accuracy", "Acurácia", "acuracia"),
    ]:
        fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), dpi=180)
        for ax, nome in zip(axes.flat, EXPERIMENTOS):
            hist_path = localizar_historico(nome)
            if hist_path is None:
                ax.set_title(f"{nome} (sem histórico)")
                ax.axis("off")
                continue

            hist = pd.read_csv(hist_path)
            epocas = (
                hist["epoch"].values + 1
                if "epoch" in hist.columns
                else np.arange(1, len(hist) + 1)
            )
            melhor_ep = int(epocas_melhor.get(nome, 1))

            if metrica in hist.columns:
                ax.plot(epocas, hist[metrica], label="Treino", color="#1F4E79", linewidth=2)
            if val_metrica in hist.columns:
                ax.plot(epocas, hist[val_metrica], label="Validação", color="#0D9488", linewidth=2)

            ax.axvline(
                melhor_ep,
                color="#D97706",
                linestyle="--",
                linewidth=1.6,
                label=f"Checkpoint (ép. {melhor_ep})",
            )
            ax.set_title(nome, fontsize=11.5, fontweight="bold", color="#0F2942")
            ax.set_xlabel("Época", fontsize=9.5)
            ax.set_ylabel(titulo_y, fontsize=9.5)
            ax.grid(alpha=0.25, linestyle="--")
            ax.legend(fontsize=8.5, loc="best")

        fig.suptitle(
            f"Curvas de Aprendizagem — {titulo_y} (com época do melhor checkpoint)",
            fontsize=14,
            fontweight="bold",
            color="#0F2942",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(FIGURES_DIR / f"painel_curvas_{sufixo}.png", dpi=180)
        plt.close(fig)


def calcular_cm(df_exp):
    idx_map = {c: i for i, c in enumerate(CLASSES)}
    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for r, p in zip(df_exp["classe_real"], df_exp["classe_prevista"]):
        cm[idx_map[r], idx_map[p]] += 1
    return cm


def plotar_heatmap(ax, matriz, fmt, vmax, titulo):
    im = ax.imshow(matriz, cmap="Blues", vmin=0, vmax=vmax)
    ax.set_xticks(np.arange(len(LABELS_PT)))
    ax.set_yticks(np.arange(len(LABELS_PT)))
    ax.set_xticklabels(LABELS_PT, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(LABELS_PT, fontsize=8)
    ax.set_xlabel("Classe prevista", fontsize=9)
    ax.set_ylabel("Classe real", fontsize=9)
    ax.set_title(titulo, fontsize=10.5, fontweight="bold", color="#0F2942")

    limiar = vmax * 0.55
    for i in range(matriz.shape[0]):
        for j in range(matriz.shape[1]):
            val = matriz[i, j]
            texto = f"{val:{fmt}}"
            cor = "white" if val > limiar else "#0F2942"
            ax.text(j, i, texto, ha="center", va="center", color=cor, fontsize=7.2)
    return im


def gerar_matrizes_confusao():
    pred_df = pd.read_csv(RESULTS_DIR / "previsoes_teste.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 11.5), dpi=180)
    cnns = ["CNN-A-128", "CNN-B-128", "CNN-A-256", "CNN-B-256"]
    for ax, nome in zip(axes.flat, cnns):
        sub = pred_df[pred_df["experimento"] == nome]
        cm = calcular_cm(sub)
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        plotar_heatmap(ax, cm_norm, ".2f", 1.0, f"{nome} — Normalizada por classe real")

    fig.suptitle(
        "Matrizes de Confusão Normalizadas no Conjunto de Teste (CNNs)",
        fontsize=14,
        fontweight="bold",
        color="#0F2942",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGURES_DIR / "painel_matrizes_cnns.png", dpi=180)
    plt.close(fig)

    sub_ref = pred_df[pred_df["experimento"] == "CNN-A-256"]
    cm_ref = calcular_cm(sub_ref)
    cm_ref_norm = cm_ref.astype(float) / np.maximum(cm_ref.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=180)
    plotar_heatmap(axes[0], cm_ref, "d", cm_ref.max(), "CNN-A-256 — Contagens")
    plotar_heatmap(axes[1], cm_ref_norm, ".2f", 1.0, "CNN-A-256 — Normalizada por classe real")
    fig.suptitle(
        "Matriz de Confusão do Modelo de Referência (CNN-A-256) no Conjunto de Teste",
        fontsize=13.5,
        fontweight="bold",
        color="#0F2942",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGURES_DIR / "matriz_dupla_CNN-A-256.png", dpi=180)
    plt.close(fig)


def gerar_painel_erros():
    erros_df = pd.read_csv(RESULTS_DIR / "seis_erros_modelo_referencia.csv").head(6)

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.5), dpi=180)
    for ax, (_, row) in zip(axes.flat, erros_df.iterrows()):
        caminho = Path(row["arquivo"])
        if not caminho.is_absolute():
            caminho = ROOT / caminho
        with Image.open(caminho) as img:
            ax.imshow(img.convert("RGB"))
        ax.axis("off")
        nome_arq = caminho.name
        ax.set_title(
            f"{nome_arq}\nReal: {row['classe_real']}  |  Prev: {row['classe_prevista']}\nConfiança: {row['confianca'] * 100:.1f}%",
            fontsize=10,
            color="#0F2942",
            fontweight="bold",
        )

    fig.suptitle(
        "Seis Erros de Teste do Modelo de Referência (CNN-A-256)",
        fontsize=14,
        fontweight="bold",
        color="#0F2942",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGURES_DIR / "painel_seis_erros_CNN-A-256.png", dpi=180)
    plt.close(fig)


def main():
    exp_df = pd.read_csv(RESULTS_DIR / "experimentos.csv")
    exp_df = exp_df.drop_duplicates(subset=["experimento"], keep="last")

    gerar_paineis_curvas(exp_df)
    gerar_matrizes_confusao()
    gerar_painel_erros()

    print("Painéis gerados com sucesso em resultados/figuras/:")
    print("- painel_curvas_perda.png")
    print("- painel_curvas_acuracia.png")
    print("- painel_matrizes_cnns.png")
    print("- matriz_dupla_CNN-A-256.png")
    print("- painel_seis_erros_CNN-A-256.png")


if __name__ == "__main__":
    main()