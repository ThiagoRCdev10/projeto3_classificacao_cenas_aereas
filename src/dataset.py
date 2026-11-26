
from pathlib import Path

import pandas as pd
import tensorflow as tf

from config import ROOT


AUTOTUNE = tf.data.AUTOTUNE


def carregar_particao(
    csv_path,
    particao,
    resolucao,
    batch_size,
    treino=False,
):

    df = pd.read_csv(csv_path)

    df = df[df["particao"] == particao].copy()

    if df.empty:
        raise RuntimeError(
            f"A partição '{particao}' está vazia."
        )

    # Converte os caminhos relativos em caminhos completos.
    paths = []

    for arquivo in df["arquivo"].astype(str):

        caminho = Path(arquivo)

        if not caminho.is_absolute():
            caminho = ROOT / caminho

        paths.append(str(caminho))

    labels = df["label"].astype("int32").values

    ds = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if treino:

        ds = ds.shuffle(
            len(df),
            seed=42,
            reshuffle_each_iteration=True,
        )

    def processar(path, label):

        conteudo = tf.io.read_file(path)

        imagem = tf.io.decode_image(
            conteudo,
            channels=3,
            expand_animations=False,
        )

        imagem.set_shape([None, None, 3])

        imagem = tf.image.resize(
            imagem,
            [resolucao, resolucao],
        )

        imagem = tf.cast(
            imagem,
            tf.float32,
        ) / 255.0

        if treino:

            imagem = tf.image.random_flip_left_right(
                imagem
            )

            imagem = tf.image.random_brightness(
                imagem,
                max_delta=0.08,
            )

        return imagem, label

    ds = ds.map(
        processar,
        num_parallel_calls=AUTOTUNE,
    )

    ds = ds.batch(batch_size)

    ds = ds.prefetch(AUTOTUNE)

    return ds
