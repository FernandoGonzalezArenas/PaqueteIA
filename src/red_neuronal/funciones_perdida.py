import numpy as np


def entropia_cruzada_categorica(y_pred, y_real, eps=1e-12):
    """
    calcula la perdida promedio de entropía cruzada categorica
    - y_pred: probabilidades de forma (n_clases, m) salidas de softmax
    - y_real: etiquetas one-hot de forma (n_clases, m)
    - eps: pequeño valor para evitar log(0)
    """
    y_pred_seguro = np.clip(y_pred, eps, 1.0 - eps)
    # suma por muestra (axis = 0) y promedio sobre el lote (np.mean)
    perdida_por_muestra = -np.sum(y_real * np.log(y_pred_seguro), axis=0)
    return float(np.mean(perdida_por_muestra))


def error_cuadratico_medio(y_pred, y_lote):
    """
    error cuadratico medio:
    calcula el error de la diferencia entre la prediccion de la red y el dato real.
    y_pred e y_lote son de la forma (1, m)
    """
    return np.mean((y_pred - y_lote) ** 2)
