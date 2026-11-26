
import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image, ImageFile
from sklearn.model_selection import GroupShuffleSplit

from config import (
    ROOT,
    DATA_DIR,
    SPLITS_DIR,
    RESULTS_DIR,
    FIGURES_DIR,
    CLASSES,
    IMAGE_EXTENSIONS,
    SEED,
)

from src.utils import sha256_file


ImageFile.LOAD_TRUNCATED_IMAGES = False


def converter_caminho_relativo(caminho):
    """
    Converte caminhos que estão dentro do projeto
    para caminhos relativos à raiz do projeto.

    Caminhos externos ao projeto permanecem absolutos.
    """
    caminho = Path(caminho).resolve()

    try:
        return caminho.relative_to(ROOT).as_posix()
    except ValueError:
        return str(caminho)


def caminhos_relativos(df):
    """
    Cria uma cópia do DataFrame com os caminhos
    das imagens convertidos para caminhos relativos.
    """
    df = df.copy()

    if "arquivo" in df.columns:
        df["arquivo"] = df["arquivo"].apply(
            converter_caminho_relativo
        )

    return df


def listar_arquivos():
    registros = []

    for class_id, class_name in enumerate(CLASSES):

        class_dir = DATA_DIR / class_name

        if not class_dir.exists():
            print(f"[AVISO] Pasta ausente: {class_dir}")
            continue

        for path in sorted(class_dir.rglob("*")):

            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:

                registros.append({
                    "arquivo": str(path.resolve()),
                    "classe": class_name,
                    "label": class_id,
                })

    return registros


def criar_splits(df):
    partes = []

    for class_name in CLASSES:

        grupo = (
            df[df["classe"] == class_name]
            .copy()
            .sort_values("arquivo")
        )

        if grupo.empty:
            continue

        # Hashes iguais ficam juntos.
        # A divisão por classe preserva a estratificação.
        groups = grupo["sha256"].values
        indices = grupo.index.to_numpy()

        try:

            split1 = GroupShuffleSplit(
                n_splits=1,
                train_size=0.70,
                random_state=SEED,
            )

            train_idx, restante_idx = next(
                split1.split(indices, groups=groups)
            )

            restante = grupo.iloc[restante_idx]

            split2 = GroupShuffleSplit(
                n_splits=1,
                train_size=0.50,
                random_state=SEED,
            )

            val_local, test_local = next(
                split2.split(
                    restante,
                    groups=restante["sha256"].values,
                )
            )

            treino = grupo.iloc[train_idx].copy()
            validacao = restante.iloc[val_local].copy()
            teste = restante.iloc[test_local].copy()

        except ValueError as exc:

            raise RuntimeError(
                f"Não foi possível separar a classe {class_name}. "
                "Verifique a quantidade de imagens/grupos."
            ) from exc

        treino["particao"] = "treino"
        validacao["particao"] = "validacao"
        teste["particao"] = "teste"

        partes.extend([
            treino,
            validacao,
            teste,
        ])

    if not partes:
        raise RuntimeError(
            "Nenhuma imagem encontrada. Confira DATA_DIR."
        )

    resultado = pd.concat(
        partes,
        ignore_index=True,
    )

    return resultado[
        ["arquivo", "classe", "label", "sha256", "particao"]
    ]


def salvar_exemplos(df):

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig, axes = plt.subplots(
        2,
        5,
        figsize=(15, 7),
    )

    for ax, class_name in zip(axes.flat, CLASSES):

        subset = df[df["classe"] == class_name]

        ax.axis("off")
        ax.set_title(class_name, fontsize=9)

        if not subset.empty:

            with Image.open(subset.iloc[0]["arquivo"]) as image:
                ax.imshow(image.convert("RGB"))

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "exemplos_classes.png",
        dpi=160,
    )

    plt.close(fig)


def main():

    global DATA_DIR

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
    )

    args = parser.parse_args()

    DATA_DIR = args.data_dir.resolve()

    for folder in [
        SPLITS_DIR,
        RESULTS_DIR,
        FIGURES_DIR,
    ]:

        folder.mkdir(
            parents=True,
            exist_ok=True,
        )

    df = pd.DataFrame(listar_arquivos())

    if df.empty:

        raise SystemExit(
            f"Nenhuma imagem encontrada em {DATA_DIR}. "
            "Veja a estrutura indicada no README."
        )

    validos = []
    invalidos = []

    for row in df.to_dict("records"):

        try:

            with Image.open(row["arquivo"]) as image:
                image.verify()

            with Image.open(row["arquivo"]) as image:

                row["largura"], row["altura"] = image.size
                row["canais"] = len(image.getbands())

            row["sha256"] = sha256_file(row["arquivo"])

            validos.append(row)

        except Exception as exc:

            invalidos.append({
                "arquivo": row["arquivo"],
                "erro": str(exc),
            })

    inventario = pd.DataFrame(validos)

    # Salva o inventário com caminhos relativos.
    caminhos_relativos(inventario).to_csv(
        RESULTS_DIR / "inventario.csv",
        index=False,
    )

    # Salva as imagens inválidas com caminhos relativos.
    df_invalidos = pd.DataFrame(
        invalidos,
        columns=["arquivo", "erro"],
    )

    caminhos_relativos(df_invalidos).to_csv(
        RESULTS_DIR / "imagens_invalidas.csv",
        index=False,
    )

    # Identifica imagens com hashes duplicados.
    duplicatas = (
        inventario[
            inventario.duplicated("sha256", keep=False)
        ]
        .sort_values("sha256")
    )

    caminhos_relativos(duplicatas).to_csv(
        RESULTS_DIR / "duplicatas.csv",
        index=False,
    )

    # Cria as partições.
    splits = criar_splits(inventario)

    # Salva as partições com caminhos relativos.
    caminhos_relativos(splits).to_csv(
        SPLITS_DIR / "splits.csv",
        index=False,
    )

    # Salva a quantidade de imagens por classe e partição.
    resumo = (
        splits.groupby(["classe", "particao"])
        .size()
        .unstack(fill_value=0)
    )

    resumo.to_csv(
        RESULTS_DIR / "contagens_particoes.csv"
    )

    # Salva uma imagem de exemplo de cada classe.
    salvar_exemplos(inventario)

    print("\nImagens válidas:", len(inventario))
    print("Imagens inválidas:", len(invalidos))

    print(
        "Arquivos em grupos de hash duplicado:",
        len(duplicatas),
    )

    print(
        "\nContagens por classe/partição:\n",
        resumo,
    )

    print(
        "\nArquivos salvos em resultados/ e dados/splits/."
    )


if __name__ == "__main__":
    main()
