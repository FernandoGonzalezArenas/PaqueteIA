import numpy as np

"""
funciones de activacion y sus deribadas
"""


def relu(z):
    # (Rectified Linear Unit) deja pasar valores positivos y vuelve 0 los negativos
    rel = np.maximum(0.0, z)
    # derivada relu: Vale 1 donde z > 0 y 0 donde z <= 0
    d_rel = (z > 0.0).astype(float)
    return (rel, d_rel)


def sigmoide(z):
    # recortar z para estabilidad
    z_estable = np.clip(z, -500.0, 500.0)
    # funcion sigmoide
    s = 1 / (1 + np.exp(-z_estable))
    # derivada de sigmoide(z) con respecto a z: s*(1 - s)
    d_s = s * (1 - s)
    return (s, d_s)


def softmax(z):
    # z tiene forma (n_clases, tamaño_lote)
    # restamos el maximo de cada columna (axis=0) para estabilidad numerica
    z_desplasado = z - np.max(z, axis=0, keepdims=True)
    exp_z = np.exp(z_desplasado)
    # cada columna suma 1.0
    probs = exp_z / np.sum(exp_z, axis=0, keepdims=True)
    return (probs, None)
