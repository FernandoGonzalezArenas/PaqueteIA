import numpy as np


def metricas_clasificacion_binaria(y_real, y_pred_prob, umbral=0.5):
    """
    y_real: arreglo de forma (1, n) con valores 0 o 1.
    y_pred_prod: arreglo de forma (1, n) de probabilidades en [0, 1].
    """
    y_true = y_real.ravel().astype(int)
    y_pred = (y_pred_prob.ravel() >= umbral).astype(int)
    vp = np.sum((y_pred == 1) & (y_true == 1))
    vn = np.sum((y_pred == 0) & (y_true == 0))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    total = y_true.size

    # precision / exactitud (accuracy): proporcion total de predicciones correctas: (vp + vn)/ total
    accuracy = (vp + vn) / total if total > 0 else 0.0

    # precision de clase positiva (presicion): de las muestras que el modelo predijo como 1, que fraccion realmente eran 1: vp/(vp + fp). util cuando los falsos positivos son costosos.
    precision = vp / (vp + fp) if vp + fp > 0 else 0.0

    # sensibilidad o recall: de las muestras que realmente eran 1, que fraccion detecto el modelo: vp/(vp + fn) util cuando los falsos negativos son costosos.
    recall = vp / (vp + fn) if vp + fn > 0 else 0.0

    # f1_score: media armonica entre presicion y recall (2.0*presicion*recall/(presicion + recall)). resume el equilibrio entre falsos negativos y falsos positivos cuando las clases estan desvalanceadas.
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "matriz_confusion_2x2": np.array([[vn, fp], [fn, vp]]),
    }


def metricas_multiclase(y_real_onehot, y_pred_prob):
    """
    y_real_onehot y y_pred_prob tienen forma (n_clases, n_muestras)
    """

    # obtener el indice de la clase real para cada muestra
    clases_reales = np.argmax(y_real_onehot, axis=0)

    # obtener el indice de la clase predicha para cada muestra
    clases_predichas = np.argmax(y_pred_prob, axis=0)

    # calcular el accuracy comparando ambos vectores
    accuracy = float(np.mean(clases_predichas == clases_reales))

    # crear matriz de confucion de forma (n_clases, n_clases) donde las filas son la clase real y cada columna es la clase predicha
    n_clases = y_real_onehot.shape[0]
    matriz = np.zeros((n_clases, n_clases), dtype=int)
    for real, pred in zip(clases_reales, clases_predichas):
        matriz[real, pred] += 1

    return {
        "accuracy": accuracy,
        "matriz_confucion": matriz,
    }


def metricas_regresion(y_real, y_pred):
    """
    y_real e y_pred tienen forma (n_salidas, n_muestras)
    """
    diferencia = y_pred - y_real

    # MAE (Mean Absolute Error / error absoluto medio): promedio de abs(y_pred, y_real) mide el error promedio en las mismas unidades que Y y es menos sensible a valores atipicos extremos que el error cuadratico.
    mae = float(np.mean(np.abs(diferencia)))

    # Error cuadratico medio: se calcula para obtener su  raíz cuadrada
    mse = float(np.mean(diferencia**2))

    # RMSE (Root Mean Squared Error / Raíz de el error cuadratico medio): Raíz cuadrada de el MSE. tambien esta en las mismas unidades que Y pero penaliza mas los errores grandes.
    rmse = float(np.sqrt(mse))

    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
    }
