import tensorflow as tf
from tensorflow.keras import layers, models

NUM_CLASSES = 10

def construir_mlp_a(input_shape):
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.20),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ], name="MLP_A")

def construir_mlp_b(input_shape):
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Flatten(),
        layers.Dense(512, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.40),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.30),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ], name="MLP_B")

def bloco_conv(x, filtros, pool=True):
    x = layers.Conv2D(filtros, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(filtros, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    if pool:
        x = layers.MaxPooling2D()(x)
    return x

def construir_cnn_a(input_shape):
    entrada = layers.Input(shape=input_shape)
    x = bloco_conv(entrada, 32)
    x = bloco_conv(x, 64)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.35)(x)
    saida = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return models.Model(entrada, saida, name="CNN_A")

def construir_cnn_b(input_shape):
    entrada = layers.Input(shape=input_shape)
    x = bloco_conv(entrada, 32)
    x = bloco_conv(x, 64)
    x = bloco_conv(x, 128)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.45)(x)
    saida = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return models.Model(entrada, saida, name="CNN_B")

def criar_modelo(nome, resolucao):
    shape = (resolucao, resolucao, 3)
    construtores = {
        "MLP-A": construir_mlp_a,
        "MLP-B": construir_mlp_b,
        "CNN-A": construir_cnn_a,
        "CNN-B": construir_cnn_b,
    }
    return construtores[nome](shape)
