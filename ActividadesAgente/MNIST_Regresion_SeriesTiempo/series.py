"""
Series de tiempo: datos, ventaneo, modelos, entrenamiento y predicción autoregresiva.

Aquí NO hay Streamlit. Lo usa entrenar_series.py (entrena todo una vez) y, de forma ligera
(sin TensorFlow), las páginas de la app leen los resultados guardados.

Del cuaderno Parte4TAM.ipynb se conserva:
  * Ventanas de entrada w = 1000 puntos y horizonte p = 200 puntos.
  * Cuatro modelos: DNN (64-64-200), SimpleRNN(32), LSTM(32) y GRU(32), cada uno con Dense(200).
  * Adam, MSE, métrica MAE, 15 épocas, lotes de 32.

Además se agrega la versión CORREGIDA (partición cronológica, estandarización y EarlyStopping),
porque la partición del cuaderno tiene fuga de datos (ver verificar_fuga).
"""
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEMILLA = 42
W = 1000                       # ventana de entrada (puntos que el modelo "ve")
P = 200                        # horizonte (puntos que debe predecir)
EPOCAS = 15                    # versión del cuaderno
LOTE = 32
EPOCAS_MAX_CORREGIDA = 30      # techo de la versión corregida (EarlyStopping decide cuándo parar)
PACIENCIA = 3
FRACCIONES = (0.70, 0.10, 0.20)   # entrenamiento / validación / prueba (cronológico)

FS_COSENO, F_COSENO = 10_000, 4.0
RUIDO_SD = 0.15
PISO_RUIDO = RUIDO_SD ** 2     # 0,0225: el MSE mínimo alcanzable en la serie compleja

NOMBRES = ["DNN", "SimpleRNN", "LSTM", "GRU"]


# ---------------------------------------------------------------------------
# 1. SERIES
# ---------------------------------------------------------------------------
def serie_coseno():
    """cos(2π·4·t) con fs = 10 000 Hz, t de -2 a 2 s: 40 000 puntos (como el cuaderno)."""
    t = np.arange(-2, 2, 1 / FS_COSENO)
    return t, np.cos(2 * np.pi * F_COSENO * t)


def serie_compleja():
    """Tendencia + estacionalidad + ruido gaussiano (semilla 42), 40 000 puntos."""
    np.random.seed(SEMILLA)
    t = np.arange(0, 4000, 0.1)
    tendencia = 0.0005 * t
    estacionalidad = np.sin(2 * np.pi * 0.05 * t) + 0.5 * np.cos(2 * np.pi * 0.1 * t)
    ruido = np.random.normal(0, RUIDO_SD, size=len(t))
    return {"t": t, "y": tendencia + estacionalidad + ruido,
            "tendencia": tendencia, "estacionalidad": estacionalidad, "ruido": ruido}


# ---------------------------------------------------------------------------
# 2. VENTANEO
# ---------------------------------------------------------------------------
def _armar(y, inicios, w=W, p=P):
    x = np.stack([y[i:i + w] for i in inicios]).astype("float32")
    d = np.stack([y[i + w:i + w + p] for i in inicios]).astype("float32")
    return x, d


def ventanas_cuaderno(y, w=W, p=P):
    """El ventaneo EXACTO del cuaderno. Devuelve (x_tr, y_tr, x_te, y_te, inicios_tr, inicios_te)."""
    ini_tr = list(range(0, len(y) - 2 * w - p, p))
    ini_te = [i + p for i in ini_tr]            # la ventana de prueba k empieza p puntos después
    x_tr, y_tr = _armar(y, ini_tr, w, p)
    x_te, y_te = _armar(y, ini_te, w, p)
    return x_tr, y_tr, x_te, y_te, np.array(ini_tr), np.array(ini_te)


def particion_cronologica(y, w=W, p=P, fracciones=FRACCIONES, paso=P):
    """
    Corta la serie en tres tramos CONSECUTIVOS (70 % / 10 % / 20 %) y arma las ventanas dentro de
    cada tramo, de modo que ninguna ventana (entrada + horizonte) cruce de un tramo a otro.
    Devuelve un diccionario con x, y e inicios de cada conjunto, y los límites de los tramos.
    """
    n = len(y)
    n_tr = int(n * fracciones[0])
    n_va = int(n * fracciones[1])
    tramos = {"entrenamiento": (0, n_tr), "validacion": (n_tr, n_tr + n_va), "prueba": (n_tr + n_va, n)}
    salida = {"tramos": tramos}
    for nombre, (ini, fin) in tramos.items():
        inicios = np.arange(ini, fin - w - p + 1, paso)
        x, d = _armar(y, inicios, w, p)
        salida[nombre] = {"x": x, "y": d, "inicios": inicios}
    return salida


def contar_ventanas_repetidas(x_a, x_b):
    """Cuántas filas de x_a aparecen EXACTAMENTE igual en x_b (comparación punto a punto con numpy)."""
    conocidas = {fila.tobytes() for fila in np.ascontiguousarray(x_b)}
    return int(sum(fila.tobytes() in conocidas for fila in np.ascontiguousarray(x_a)))


def verificar_fuga(x_tr, y_tr, x_te, y_te):
    """
    Comprueba con numpy que, en el ventaneo del cuaderno, la ventana de prueba k es la ventana de
    entrenamiento k+1 (tanto la entrada como el horizonte).
    """
    n = len(x_tr) - 1
    dif_x = max(float(np.max(np.abs(x_te[k] - x_tr[k + 1]))) for k in range(n))
    dif_y = max(float(np.max(np.abs(y_te[k] - y_tr[k + 1]))) for k in range(n))
    return {"comparadas": n,
            "entradas_identicas": int(sum(np.array_equal(x_te[k], x_tr[k + 1]) for k in range(n))),
            "horizontes_identicos": int(sum(np.array_equal(y_te[k], y_tr[k + 1]) for k in range(n))),
            "dif_max_entrada": dif_x, "dif_max_horizonte": dif_y,
            "ventanas_prueba": int(len(x_te)),
            "prueba_repetida_en_entrenamiento": contar_ventanas_repetidas(x_te, x_tr)}


# ---------------------------------------------------------------------------
# 3. MODELOS
# ---------------------------------------------------------------------------
def _entrada(nombre, x):
    """La DNN recibe (muestras, w); las recurrentes necesitan (muestras, w, 1)."""
    return x if nombre == "DNN" else x[..., None]


def crear_modelo(nombre, w=W, p=P):
    if nombre == "DNN":
        entrada = keras.Input(shape=(w,))
        x = layers.Dense(64, activation="relu")(entrada)
        x = layers.Dense(64, activation="relu")(x)
    else:
        capa = {"SimpleRNN": layers.SimpleRNN, "LSTM": layers.LSTM, "GRU": layers.GRU}[nombre]
        entrada = keras.Input(shape=(w, 1))
        x = capa(32, activation="tanh")(entrada)
    modelo = keras.Model(entrada, layers.Dense(p)(x), name=nombre)
    modelo.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return modelo


def entrenar(nombre, x_tr, y_tr, x_va, y_va, epocas, early):
    """Entrena un modelo. Devuelve (modelo, historial, épocas usadas, mejor época, segundos)."""
    keras.utils.set_random_seed(SEMILLA)
    modelo = crear_modelo(nombre)
    callbacks = ([keras.callbacks.EarlyStopping(monitor="val_loss", patience=PACIENCIA,
                                                restore_best_weights=True)] if early else [])
    t0 = time.time()
    h = modelo.fit(_entrada(nombre, x_tr), y_tr, epochs=epocas, batch_size=LOTE, verbose=0,
                   validation_data=(_entrada(nombre, x_va), y_va), callbacks=callbacks)
    seg = time.time() - t0
    hist = {k: [float(v) for v in vals] for k, vals in h.history.items()}
    usadas = len(hist["val_loss"])
    mejor = int(np.argmin(hist["val_loss"])) + 1 if early else None
    return modelo, hist, usadas, mejor, round(seg, 1)


def predecir(modelo, nombre, x):
    """Predicción directa de los p puntos siguientes para todas las ventanas de x."""
    return modelo.predict(_entrada(nombre, x), verbose=0, batch_size=64)


def autoregresivo(modelo, nombre, ventanas, pasos=P):
    """
    Predicción autoregresiva: el modelo predice UN punto (el primero de su salida), ese punto se
    agrega al final de la ventana, se descarta el primero y se repite. Cada predicción nueva se
    apoya en predicciones anteriores, así que el error se acumula.

    Se llama al modelo directamente, modelo(x, training=False), en vez de model.predict, que
    reconstruye mucho trabajo en cada llamada. Medido aquí con LSTM y 1000 pasos: sin compilar es
    MÁS LENTO que predict (varios segundos por llamada); envuelto en tf.function (se compila una
    sola vez) baja de 0,24 s a 0,06 s. Todas las ventanas pedidas avanzan juntas como un lote:
    son 200 llamadas en total, no 200 por ventana.
    """
    @tf.function
    def un_paso(v):
        return modelo(v, training=False)

    ventana = np.array(ventanas, dtype="float32", copy=True)
    salida = np.empty((len(ventana), pasos), dtype="float32")
    for s in range(pasos):
        pred = un_paso(tf.constant(_entrada(nombre, ventana))).numpy()[:, 0]
        salida[:, s] = pred
        ventana = np.concatenate([ventana[:, 1:], pred[:, None]], axis=1)
    return salida
