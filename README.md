<!-- README.md del PaqueteIA -->

# PaqueteIA - Paquete de modelos de inteligencia artificial creados desde 0

Modelos de inteligencia artificial como redes neuronales densas, convolucionales, recurrentes, entre otros modelos y algoritmos creados desde 0 con el fin de aprender a fondo su funcionamiento y usarlos mas adelante en proyectos mas avanzados, conociendo todo el proceso de desarrollo.

## Arquitectura y flujo del paquete

La arquitectura de este proyecto es de paquete instalable como librería python, en constante actualizacion y evolucion con nuevos algoritmos y modelos.

- `pyproject.toml`: Archivo de configuracion donde se específica el nombre del paquete, las dependencias utilizadas, etc.
- `src`: Carpeta donde estara todo el código del paquete
- `red_neuronal`: Carpeta específica del paquete
- archivo `__init__.py`: Archivo del paquete que expone las clases y funciones que incluye.
- `activaciones.py`, `funciones_perdida.py`, `metricas.py`: Archivos de funciones y metodos requeridos en el proceso de la red neuronal, reutilizados segun el modelo elegido.
- modelos de red neuronal: Se crean clases y archivos para cada modelo de red neuronal, como `DNN.py` (densa), `CNN.py` (convolucional), `RNN.py` (recurrente), etc.
- archivo `red.py`: Archivo con el que se crea el modelo de red neuronal, segun la clase de modelo seleccionado por el usuario.

## Instrucciones de instalacion

- 1.- Con el entorno virtual activado, se instala el paquete previamente clonado en local. Para instalarlo se utiliza el comando `pip install .`
- 2.- Ahora en cualquier archivo se puede llamar a el paquete con la linea `from red_neuronal import ...` se especifican las clases que se quiere llamar.
- 3.- Finalmente se prueba como cualquier archivo python creado con librerías externas.

## Métricas y ejemplos de uso

- En el paquete descargado se incluyen ejemplos de uso, con scripts ubicados en una carpeta llamada `implementaciones` dentro de la carpeta del paquete (`PaqueteIA`).
