import numpy as np
from .funciones_perdida import entropia_cruzada_categorica, error_cuadratico_medio
from .metricas import (
    metricas_clasificacion_binaria,
    metricas_multiclase,
    metricas_regresion,
)


class Densa:
    def __init__(
        self,
        neuronas_actual,
        funcion_activacion,
        neuronas_anterior_entradas=None,
        semilla=42,
    ):
        """
        constructor de la capa
        neuronas_actual: numero de neuronas que tendra la capa actual
        neuronas_anterior: numero de neuronas que tiene la capa anterior o el numero de entradas
        semilla: semilla de aleatoriedad para resultados reproducibles
        funcion_activacion: funcion de activacion matematica que transforma el resultado de la operacion de las neuronas con sus pesos y vias
        """
        self.neuronas_actual = neuronas_actual
        self.neuronas_entradas = neuronas_anterior_entradas
        # guardar la funcion de activacion y su derivada
        self.activacion = funcion_activacion
        self.semilla = semilla

        self.w = None
        self.b = None
        # variables para almacenar datos temporales necesarios durante el Backpropagation
        self.input = None
        self.z = None
        self.output = None

        if self.neuronas_entradas is not None:
            self._inicializar_parametros()

    def _inicializar_parametros(self):
        rng = np.random.default_rng(self.semilla)
        # matriz de pesos de forma (neuronas_actual, neuronas_entradas) con valores pequeños
        self.w = (
            rng.standard_normal((self.neuronas_actual, self.neuronas_entradas)) * 0.1
        )
        # vector columna de sesgos de forma (neuronas_actual, 1)
        self.b = rng.standard_normal((self.neuronas_actual, 1)) * 0.1

    def forward(self, input_data):
        """
        funcion de prediccion (forward pass):
        calcula la multiplicacion matricial de los pesos por las entradas, suma los sesgos y aplica la funcion de activacion.
        """
        if self.neuronas_entradas is None:
            self.neuronas_entradas = input_data.shape[0]
            self._inicializar_parametros()

        # guardamos la entrada para usarla despues en el Backpropagation
        self.input = input_data

        # suma neta z=(w * x) + b
        self.z = self.w @ self.input + self.b

        # salida de la capa aplicando la funcion de activacion
        self.output = self.activacion(self.z)[0]

        return self.output

    def backward(self, d_output, learning_rate, gradiente_ya_es_dz=False):
        """
        fase de propagacion hacia atras (Backpropagation) y optimisacion:
        - resibe el error o gradiente que viene de la capa posterior (d_values_siguientes)
        - calcula los gradientes propios de esta capa utilizando la regla de la cadena
        - actualiza los pesos y sesgos automaticamente
        - devuelve el error propagado hacia la capa anterior.
        * si gradiente_ya_es_dz es True, entonces d_output ya representa dl / dz de esta capa. por ejemplo, y_pred -y_real en softmax con entropía cruzada categorica
        """
        # saber el numero de muestras de el lote
        m = self.input.shape[1]
        _, derivada = self.activacion(self.z)

        # 1.- saber si se aplica la derivada de la funcion de activacion a la suma neta o no
        if gradiente_ya_es_dz or derivada is None:
            d_z = d_output
        else:
            d_z = d_output * derivada

        # 2.- calcular el gradiente para los pesos de esta capa
        # multiplicando d_z por la transpuesta de las entradas guardadas (self.input.t)
        self.d_weights = (d_z @ self.input.T) / m
        # 3.- calcular el gradiente para los sesgos (suma de los errores)
        self.d_biases = np.sum(d_z, axis=1, keepdims=True) / m
        # 4.- calcular el error que se debe enviar hacia la capa anterior (utilizando la transpuestas de los pesos w.t)
        d_inputs = self.w.T @ d_z
        # 5.- actualizacion / optimisacion de pesos y sesgos restando el gradiente
        self.w -= learning_rate * self.d_weights
        self.b -= learning_rate * self.d_biases

        return d_inputs


class RedNeuronal:
    def __init__(self, perdida="mse"):
        self.capas = []
        self.historial_perdida = []
        self.perdida = perdida

    def agregar_capa(self, capa):
        if self.capas and capa.neuronas_entradas is None:
            capa.neuronas_entradas = self.capas[-1].neuronas_actual
            capa._inicializar_parametros()
        self.capas.append(capa)

    def _forward_paso(self, x_lote):
        activacion_actual = x_lote
        for capa in self.capas:
            activacion_actual = capa.forward(activacion_actual)
        return activacion_actual

    def entrenar(
        self,
        X,
        y,
        epocas=100,
        taza_aprendisaje=0.1,
        tamaño_lote=1,
        mesclar=True,
        semilla=42,
    ):
        # X debe tener forma (N_caracteristicas, total_muestras)
        # y debe tener forma (n_salidas, total_muestras)
        total_muestras = X.shape[1]
        rng = np.random.default_rng(semilla)
        self.historial_perdida = []

        for epoca in range(epocas):
            if mesclar:
                indices = rng.permutation(total_muestras)
                X_ep = X[:, indices]
                y_ep = y[:, indices]
            else:
                X_ep = X
                y_ep = y

            suma_perdida = 0.0

            # recorremos el dataset avanzando de tamaño_lote en tamaño_lote
            for inicio in range(0, total_muestras, tamaño_lote):
                fin = inicio + tamaño_lote
                X_lote = X_ep[:, inicio:fin]
                y_lote = y_ep[:, inicio:fin]
                m_lote = X_lote.shape[1]

                # 1.- prediccion hacia adelante, lote completo
                y_pred = self._forward_paso(x_lote=X_lote)

                # 2.- funcion de perdida de el lote, puede ser error cuadratico medio (MSE) o entropía crusada (crossentropy)
                if self.perdida == "crossentropy":
                    perdida_lote = entropia_cruzada_categorica(y_pred, y_lote)
                    # gradiente convinado de entropía cruzada categorica y softmax con respecto a z
                    gradiente_actual = y_pred - y_lote
                    usar_dz_directo = True
                else:
                    perdida_lote = error_cuadratico_medio(y_pred, y_lote)
                    # al promediar en backward dentro de cada capa usamos 2*(y_pred - y_lote) con la funcion de perdida mse deribada
                    gradiente_actual = 2.0 * (y_pred - y_lote)
                    usar_dz_directo = False

                suma_perdida += perdida_lote * m_lote

                # 4.- propagacion hacia atras capa por capa orden inverso
                es_ultima_capa = True
                for capa in reversed(self.capas):
                    gradiente_actual = capa.backward(
                        gradiente_actual,
                        taza_aprendisaje,
                        gradiente_ya_es_dz=(es_ultima_capa and usar_dz_directo),
                    )
                    es_ultima_capa = False

            perdida_promedio = suma_perdida / total_muestras
            self.historial_perdida.append(perdida_promedio)

    def predecir(self, X):
        # solo ejecuta forward; no modifica pesos ni calcula gradientes
        return self._forward_paso(X)

    def evaluar(self, X, Y, tipo=None, umbral=0.5):
        """
        evalúa el modelo sobre X, comparando las predicciones contra Y
        usando las funciones de metricas.py segun el tipo de problema.

        tipo: 'binaria', 'multiclase' o 'regresion'. si es None, se intenta inferir.
        """
        y_pred = self.predecir(X)

        if tipo is None:
            if self.perdida == "crossentropy":
                tipo = "binaria" if Y.shape[0] == 1 else "multiclase"
            else:
                # si es binaria (solo 0's o 1's) con una salida, puede ser binaria o regresion
                # por defecto en perdida mse se asume regresion, a menos que se indique "binaria"
                tipo = "regresion"

        if tipo == "binaria":
            return metricas_clasificacion_binaria(Y, y_pred, umbral=umbral)
        elif tipo == "multiclase":
            return metricas_multiclase(Y, y_pred)
        elif tipo == "regresion":
            return metricas_regresion(Y, y_pred)
        else:
            raise ValueError(
                f"tipo de problema no soportado: '{tipo}'. "
                "usa 'binaria', 'multiclase' o 'regresion'."
            )

    def guardar_pesos(self, ruta_archivo):
        datos = {}
        for idx, capa in enumerate(self.capas):
            datos[f"w_{idx}"] = capa.w
            datos[f"b_{idx}"] = capa.b
        np.savez(ruta_archivo, **datos)

    def cargar_datos(self, ruta_archivo):
        datos = np.load(ruta_archivo)
        for idx, capa in enumerate(self.capas):
            capa.w = datos[f"w_{idx}"]
            capa.b = datos[f"b_{idx}"]
            capa.neuronas_entradas = capa.w.shape[1]
