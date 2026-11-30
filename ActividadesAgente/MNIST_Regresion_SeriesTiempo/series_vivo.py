"""
Series de tiempo EN VIVO: generar la señal con tus propios valores y entrenar una red en segundos.

Aquí NO hay Streamlit. Generar la señal es solo numpy (instantáneo). TensorFlow se importa de forma
perezosa (dentro de entrenar_vivo), así que la página carga rápido y solo paga ese costo la primera vez
que se pulsa «Entrenar».

Diferencias con lo precomputado de entrenar_series.py (que no se toca):
  * El ventaneo de entrenamiento avanza p/4 puntos (no p), con un tope de unos 600 ejemplos para que el tiempo
    no se dispare. La prueba sí avanza p puntos (ventanas sin traslape).
  * Siempre es la partición cronológica 70 / 10 / 20, con la serie estandarizada con el ENTRENAMIENTO.
  * EarlyStopping con paciencia 3 y restore_best_weights=True; lotes de 32; verbose=0.
  * Opción «quitar la tendencia»: se ajusta una recta SOLO con el 70 % de entrenamiento, se resta de toda la
    serie, se modela el residuo y a cada pronóstico se le vuelve a sumar la recta.
"""
import logging
import time

import numpy as np

SEMILLA_MODELO = 42
LOTE = 32
PACIENCIA = 3
FRACCIONES = (0.70, 0.10, 0.20)
MODELOS_RECURRENTES = ["SimpleRNN", "LSTM", "GRU"]

_FN = {"sin": np.sin, "cos": np.cos}

# Valores iniciales: reproducen EXACTAMENTE las series de las páginas (coseno de 4 Hz; compleja del cuaderno).
PERFILES = {
    "coseno": {
        "n": 40_000, "t0": -2.0, "dt": 1 / 10_000, "unidad_t": "s", "unidad_f": "Hz",
        "fn1": "cos", "fn2": "sin", "nom1": "Coseno", "nom2": "Seno",
        "pendiente": 0.0, "paso_pendiente": 0.05, "rango_pendiente": (-1.0, 1.0), "fmt_pendiente": "%.2f",
        "f1": 4.0, "a1": 1.0, "f2": 8.0, "a2": 0.0, "rango_f": (0.5, 40.0), "paso_f": 0.5, "fmt_f": "%.1f",
        "sigma": 0.0, "semilla": 42, "zoom": 5000,
    },
    "compleja": {
        "n": 40_000, "t0": 0.0, "dt": 0.1, "unidad_t": "", "unidad_f": "ciclos por unidad de t",
        "fn1": "sin", "fn2": "cos", "nom1": "Seno", "nom2": "Coseno",
        "pendiente": 0.0005, "paso_pendiente": 0.0001, "rango_pendiente": (-0.002, 0.002), "fmt_pendiente": "%.4f",
        "f1": 0.05, "a1": 1.0, "f2": 0.1, "a2": 0.5, "rango_f": (0.01, 0.5), "paso_f": 0.01, "fmt_f": "%.2f",
        "sigma": 0.15, "semilla": 42, "zoom": 2000,
    },
}


# ---------------------------------------------------------------------------
# 1. La señal (solo numpy)
# ---------------------------------------------------------------------------
def generar(perfil, pendiente, f1, a1, f2, a2, sigma, semilla):
    """y(t) = tendencia + estacionalidad + ruido. Devuelve un diccionario con t, y y los tres componentes."""
    pr = PERFILES[perfil]
    t = pr["t0"] + np.arange(pr["n"]) * pr["dt"]
    tendencia = pendiente * (t - t[0])
    estacionalidad = (a1 * _FN[pr["fn1"]](2 * np.pi * f1 * t) + a2 * _FN[pr["fn2"]](2 * np.pi * f2 * t))
    ruido = np.random.RandomState(int(semilla)).normal(0, sigma, size=len(t))
    return {"t": t, "y": tendencia + estacionalidad + ruido,
            "tendencia": tendencia, "estacionalidad": estacionalidad, "ruido": ruido}


# ---------------------------------------------------------------------------
# 2. Entrenamiento en vivo
# ---------------------------------------------------------------------------
def _inicios(a, b, w, p, paso):
    """Inicios de las ventanas completas (entrada w + horizonte p) que caben dentro de [a, b)."""
    return np.arange(a, b - w - p + 1, paso)


def _ventanas(y, inicios, w, p):
    x = np.stack([y[i:i + w] for i in inicios]).astype("float32")
    d = np.stack([y[i + w:i + w + p] for i in inicios]).astype("float32")
    return x, d


def _paso(n_tr, w_m, p, maximo=600):
    """Avance de las ventanas de entrenamiento: p/4, pero nunca tantas que pasen de ~600 ejemplos (tiempo acotado)."""
    return max(1, p // 4, -(-(n_tr - w_m - p) // maximo))


def ventanas_validas(n, w, p):
    """True si cada tramo (entrenamiento, validación, prueba) alcanza para al menos una ventana."""
    n_tr, n_va = int(n * FRACCIONES[0]), int(n * FRACCIONES[1])
    return min(n_tr, n_va, n - n_tr - n_va) >= w + p


def entrenar_vivo(y, nombres, w, p, epocas, pasos_ar, quitar_tendencia, w_modelo=None):
    """
    Entrena los modelos `nombres` con la serie y y devuelve métricas y predicciones sobre las ventanas de prueba.

    w        ventana de las ventanas de PRUEBA (la que se dibuja). w_modelo (<= w) es la que lee el modelo:
             las recurrentes usan una ventana más corta, alineada para predecir exactamente los mismos p puntos.
    Las métricas están en las unidades originales de la serie (con la tendencia sumada otra vez si se quitó).
    """
    import series as S                                   # importa TensorFlow la primera vez
    import tensorflow as tf
    from tensorflow import keras

    # Entrenar varios modelos seguidos hace que TensorFlow avise «retracing»: es normal y no es un error.
    class _SinAvisoRetrace(logging.Filter):
        def filter(self, registro):
            return "triggered tf.function retracing" not in registro.getMessage()
    tf.get_logger().addFilter(_SinAvisoRetrace())

    w_m = w_modelo or w
    n = len(y)
    n_tr, n_va = int(n * FRACCIONES[0]), int(n * FRACCIONES[1])
    idx = np.arange(n)
    if quitar_tendencia:
        tend = np.polyval(np.polyfit(idx[:n_tr], y[:n_tr], 1), idx)   # la recta se ajusta SOLO con el entrenamiento
    else:
        tend = np.zeros(n)
    r = y - tend
    media, desv = float(r[:n_tr].mean()), float(r[:n_tr].std()) or 1.0
    z = ((r - media) / desv).astype("float32")

    paso = _paso(n_tr, w_m, p)
    x_tr, y_tr = _ventanas(z, _inicios(0, n_tr, w_m, p, paso), w_m, p)
    x_va, y_va = _ventanas(z, _inicios(n_tr, n_tr + n_va, w_m, p, paso), w_m, p)
    ini_te = _inicios(n_tr + n_va, n, w, p, p)
    x_te, _ = _ventanas(z, ini_te + (w - w_m), w_m, p)
    real = np.stack([y[i + w:i + w + p] for i in ini_te]).astype("float32")
    futuro = ini_te[:, None] + w + np.arange(p)[None, :]
    tend_fut = tend[futuro].astype("float32")

    salida = {"ini_te": ini_te, "real": real, "directa": {}, "ar": {}, "modelos": {},
              "w": w, "w_modelo": w_m, "p": p, "pasos_ar": pasos_ar, "quitar_tendencia": bool(quitar_tendencia),
              "ventanas": {"entrenamiento": len(x_tr), "validacion": len(x_va), "prueba": len(x_te)}}
    t_total = time.time()
    for nombre in nombres:
        keras.backend.clear_session()
        keras.utils.set_random_seed(SEMILLA_MODELO)
        modelo = S.crear_modelo(nombre, w_m, p)
        t0 = time.time()
        h = modelo.fit(S._entrada(nombre, x_tr), y_tr, epochs=epocas, batch_size=LOTE, verbose=0,
                       validation_data=(S._entrada(nombre, x_va), y_va),
                       callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=PACIENCIA,
                                                                restore_best_weights=True)])
        seg = time.time() - t0
        entrada = S._entrada(nombre, x_te)
        directa = np.concatenate([modelo(entrada[i:i + 64], training=False).numpy()
                                  for i in range(0, len(entrada), 64)]) * desv + media + tend_fut
        t1 = time.time()
        ar = S.autoregresivo(modelo, nombre, x_te, pasos_ar) * desv + media + tend_fut[:, :pasos_ar]
        seg_ar = time.time() - t1
        val = np.array(h.history["val_loss"]) * desv ** 2
        salida["directa"][nombre] = directa
        salida["ar"][nombre] = ar
        salida["modelos"][nombre] = {
            "mse": float(np.mean((directa - real) ** 2)), "mae": float(np.mean(np.abs(directa - real))),
            "mse_ar": float(np.mean((ar - real[:, :pasos_ar]) ** 2)),
            "usadas": len(val), "mejor": int(np.argmin(val)) + 1, "seg": round(seg, 1), "seg_ar": round(seg_ar, 1),
            "val_loss": [float(v) for v in val], "loss": [float(v) for v in np.array(h.history["loss"]) * desv ** 2]}
    salida["segundos"] = round(time.time() - t_total, 1)
    return salida


# ---------------------------------------------------------------------------
# 3. Estimación del tiempo de las recurrentes
# ---------------------------------------------------------------------------
# Medido en esta VM (4 núcleos, sin GPU) entrenando las TRES recurrentes juntas con lotes de 32 (ventana de
# 100 y de 200, 3 épocas, 200 pasos autoregresivos: 56 s y 102 s) y redondeado HACIA ARRIBA. Es una
# estimación conservadora (peor caso: sin parar antes); en otro equipo puede variar.
SEG_FIJOS = 15.0                 # compilar los tres modelos y armar las ventanas
SEG_ENTRENAR = 1.7e-4            # por (ventana de entrenamiento × época × punto de la ventana), las tres juntas
SEG_AUTOREGRESIVO = 1.2e-3       # por (paso autoregresivo × punto de la ventana), las tres juntas


def estimar_recurrentes(n, w_modelo, p, epocas, pasos_ar):
    """Segundos aproximados para entrenar SimpleRNN, LSTM y GRU con estos valores."""
    n_tr = int(n * FRACCIONES[0])
    v_tr = len(_inicios(0, n_tr, w_modelo, p, _paso(n_tr, w_modelo, p)))
    return SEG_FIJOS + SEG_ENTRENAR * v_tr * epocas * w_modelo + SEG_AUTOREGRESIVO * pasos_ar * w_modelo
