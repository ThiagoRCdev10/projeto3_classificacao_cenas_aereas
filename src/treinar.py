
import argparse
import csv
import time
from pathlib import Path
from datetime import datetime

import tensorflow as tf

from config import (
    SEED, SPLITS_DIR, MODELS_DIR, RESULTS_DIR, BATCH_SIZE, EPOCHS,
    LEARNING_RATE, PATIENCE,
)
from src.dataset import carregar_particao
from src.modelos import criar_modelo
from src.utils import set_seed


EXPERIMENTOS = [
    ("MLP-A-128", "MLP-A", 128),
    ("MLP-B-128", "MLP-B", 128),
    ("CNN-A-128", "CNN-A", 128),
    ("CNN-B-128", "CNN-B", 128),
    ("CNN-A-256", "CNN-A", 256),
    ("CNN-B-256", "CNN-B", 256),
]


class F1MacroCheckpoint(tf.keras.callbacks.Callback):
    """Salva o melhor modelo segundo F1 macro calculado na validação."""

    def __init__(self, validacao, destino):
        super().__init__()
        self.validacao = validacao
        self.destino = destino
        self.melhor_f1 = -1.0
        self.epoca_melhor = 0
        self.epocas_sem_melhora = 0

    def on_epoch_end(self, epoch, logs=None):
        import numpy as np
        from sklearn.metrics import f1_score

        y_true, y_pred = [], []

        for x, y in self.validacao:
            pred = self.model.predict(x, verbose=0)
            y_true.extend(y.numpy().tolist())
            y_pred.extend(np.argmax(pred, axis=1).tolist())

        f1 = f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )

        logs = logs or {}
        logs["val_f1_macro"] = f1

        print(f" — val_f1_macro: {f1:.4f}")

        if f1 > self.melhor_f1:
            self.melhor_f1 = f1
            self.epoca_melhor = epoch + 1
            self.epocas_sem_melhora = 0
            self.model.save(self.destino)
        else:
            self.epocas_sem_melhora += 1

        if self.epocas_sem_melhora >= PATIENCE:
            self.model.stop_training = True


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--somente",
        choices=[e[0] for e in EXPERIMENTOS],
    )

    args = parser.parse_args()

    splits = SPLITS_DIR / "splits.csv"

    if not splits.exists():
        raise SystemExit(
            "Execute primeiro: python -m src.preparar_dados"
        )

    print("TensorFlow:", tf.__version__)
    print(
        "GPU(s):",
        tf.config.list_physical_devices("GPU") or "Nenhuma detectada",
    )

    RESULTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    log_path = RESULTS_DIR / "experimentos.csv"
    existe = log_path.exists()

    with open(
        log_path,
        "a",
        newline="",
        encoding="utf-8",
    ) as arquivo:

        writer = csv.DictWriter(
            arquivo,
            fieldnames=[
                "experimento",
                "arquitetura",
                "resolucao",
                "parametros",
                "epocas_executadas",
                "epoca_melhor",
                "f1_macro_validacao",
                "tempo_segundos",
                "segundos_por_epoca",
                "tamanho_modelo_bytes",
                "batch_size",
                "learning_rate",
                "tensorflow",
            ],
        )

        if not existe:
            writer.writeheader()

        for experimento, arquitetura, resolucao in EXPERIMENTOS:

            if args.somente and args.somente != experimento:
                continue

            print(
                f"\n{'=' * 65}\n"
                f"Treinando {experimento}\n"
                f"{'=' * 65}"
            )

            set_seed(SEED)

            treino = carregar_particao(
                splits, "treino", resolucao, args.batch_size, True
            )

            validacao = carregar_particao(
                splits, "validacao", resolucao, args.batch_size, False
            )

            modelo = criar_modelo(arquitetura, resolucao)

            modelo.compile(
                optimizer=tf.keras.optimizers.Adam(
                    learning_rate=LEARNING_RATE
                ),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )

            pasta = MODELS_DIR / experimento
            pasta.mkdir(parents=True, exist_ok=True)

            # Identifica individualmente cada execução
            execucao = datetime.now().strftime("%Y%m%d_%H%M%S")

            # Cria nomes exclusivos para o histórico e o modelo
            historico_path = pasta / f"historico_{execucao}.csv"
            checkpoint = pasta / f"melhor_{execucao}.keras"

            callback_f1 = F1MacroCheckpoint(validacao, checkpoint)

            inicio = time.perf_counter()

            historico = modelo.fit(
                treino,
                validation_data=validacao,
                epochs=args.epochs,
                callbacks=[
                    callback_f1,
                    tf.keras.callbacks.CSVLogger(
                        str(historico_path)
                    ),
                ],
                verbose=1,
            )

            duracao = time.perf_counter() - inicio

            epocas = len(historico.history["loss"])

            tamanho = (
                checkpoint.stat().st_size
                if checkpoint.exists()
                else 0
            )

            writer.writerow({
                "experimento": experimento,
                "arquitetura": arquitetura,
                "resolucao": resolucao,
                "parametros": modelo.count_params(),
                "epocas_executadas": epocas,
                "epoca_melhor": callback_f1.epoca_melhor,
                "f1_macro_validacao": callback_f1.melhor_f1,
                "tempo_segundos": round(duracao, 2),
                "segundos_por_epoca": round(
                    duracao / max(epocas, 1), 2
                ),
                "tamanho_modelo_bytes": tamanho,
                "batch_size": args.batch_size,
                "learning_rate": LEARNING_RATE,
                "tensorflow": tf.__version__,
            })

            arquivo.flush()

            print(
                f"Concluído: {experimento} | "
                f"melhor F1 validação={callback_f1.melhor_f1:.4f} | "
                f"{duracao / 60:.1f} min"
            )


if __name__ == "__main__":
    main()
