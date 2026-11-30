"""
Entrena TODO lo de series de tiempo una sola vez y lo guarda en modelos/series/.
La app no entrena nada de esto: solo lee los archivos.

    python entrenar_series.py                 # todo (unos 20-30 min en una VM de 4 núcleos)
    python entrenar_series.py --solo seno     # solo el seno (segundos)
    python entrenar_series.py --solo coseno   # solo el pronóstico del coseno
    python entrenar_series.py --solo compleja # solo la serie compleja

Qué se guarda en modelos/series/:
    resultados.json     métricas, historiales, parámetros, tiempos, verificación de la fuga
    predicciones.npz    series y predicciones (directas y autoregresivas)
    *.keras             los 16 modelos de series (2 señales × 2 versiones × 4 modelos)

Las dos versiones de cada señal:
    cuaderno   como en Parte4TAM.ipynb: la ventana de prueba k es casi (de hecho, exactamente) la de
               entrenamiento k+1; sin estandarizar; 15 épocas; la «validación» es la prueba.
    corregida  partición cronológica 70/10/20 sin ventanas que crucen de un tramo a otro, serie
               estandarizada con la media y desviación del ENTRENAMIENTO y EarlyStopping
               (paciencia 3, restore_best_weights=True).
Todas las métricas se informan en las unidades originales de la serie, para poder compararlas.
"""
import argparse
import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

import regresion_resumen as RR
import series as S

AQUI = os.path.dirname(os.path.abspath(__file__))
SALIDA = os.path.join(AQUI, "modelos", "series")
RUTA_JSON = os.path.join(SALIDA, "resultados.json")
RUTA_NPZ = os.path.join(SALIDA, "predicciones.npz")


def _r(valores, dec=6):
    return [round(float(v), dec) for v in np.asarray(valores).ravel()]


def _metricas(pred, real):
    return float(np.mean((pred - real) ** 2)), float(np.mean(np.abs(pred - real)))


def entrenar_version(senal, version, y, n_ar, arrays):
    """Entrena los 4 modelos de una versión y devuelve el diccionario de resultados."""
    corregida = version == "corregida"
    if corregida:
        pc_o = S.particion_cronologica(y)                       # unidades originales
        n_tr = pc_o["tramos"]["entrenamiento"][1]
        media, desv = float(y[:n_tr].mean()), float(y[:n_tr].std())
        z = (y - media) / desv                                  # estandarizada con el ENTRENAMIENTO
        pc = S.particion_cronologica(z)
        x_tr, y_tr = pc["entrenamiento"]["x"], pc["entrenamiento"]["y"]
        x_va, y_va = pc["validacion"]["x"], pc["validacion"]["y"]
        x_te, ini_te = pc["prueba"]["x"], pc["prueba"]["inicios"]
        y_te_orig = pc_o["prueba"]["y"]
        epocas, early = S.EPOCAS_MAX_CORREGIDA, True
        info = {"media": media, "desv": desv,
                "tramos": {k: list(map(int, v)) for k, v in pc["tramos"].items()},
                "ventanas": {k: int(len(pc[k]["x"])) for k in ("entrenamiento", "validacion", "prueba")},
                "prueba_repetida_en_entrenamiento": S.contar_ventanas_repetidas(
                    pc_o["prueba"]["x"], pc_o["entrenamiento"]["x"]),
                "validacion_repetida_en_entrenamiento": S.contar_ventanas_repetidas(
                    pc_o["validacion"]["x"], pc_o["entrenamiento"]["x"])}
    else:
        x_tr, y_tr, x_te, y_te_orig, ini_tr, ini_te = S.ventanas_cuaderno(y)
        x_va, y_va = x_te, y_te_orig                            # el cuaderno valida con la prueba
        media, desv = 0.0, 1.0
        epocas, early = S.EPOCAS, False
        info = {"media": 0.0, "desv": 1.0,
                "ventanas": {"entrenamiento": int(len(x_tr)), "validacion": int(len(x_te)),
                             "prueba": int(len(x_te))}}
        info["fuga"] = S.verificar_fuga(x_tr, y_tr, x_te, y_te_orig)

    idx_ar = np.unique(np.linspace(0, len(x_te) - 1, n_ar).round().astype(int))
    clave = f"{senal}_{version}"
    arrays[f"{clave}_ini_te"] = ini_te.astype("int32")
    arrays[f"{clave}_idx_ar"] = idx_ar.astype("int32")

    modelos = {}
    for nombre in S.NOMBRES:
        print(f"  · {clave} / {nombre}: entrenando (máx. {epocas} épocas)…", flush=True)
        modelo, h, usadas, mejor, seg = S.entrenar(nombre, x_tr, y_tr, x_va, y_va, epocas, early)
        directa = S.predecir(modelo, nombre, x_te) * desv + media
        mse, mae = _metricas(directa, y_te_orig)
        t_ar = time.time()
        ar = S.autoregresivo(modelo, nombre, x_te[idx_ar]) * desv + media
        seg_ar = round(time.time() - t_ar, 1)
        arrays[f"{clave}_{nombre}_directa"] = directa.astype("float32")
        arrays[f"{clave}_{nombre}_ar"] = ar.astype("float32")
        modelo.save(os.path.join(SALIDA, f"{clave}_{nombre.lower()}.keras"))
        modelos[nombre] = {
            "mse_prueba": mse, "mae_prueba": mae, "parametros": int(modelo.count_params()),
            "epocas_usadas": usadas, "mejor_epoca": mejor, "segundos": seg, "segundos_autoregresivo": seg_ar,
            "historial": {"loss": _r(np.array(h["loss"]) * desv ** 2, 7),
                          "val_loss": _r(np.array(h["val_loss"]) * desv ** 2, 7),
                          "mae": _r(np.array(h["mae"]) * desv, 6),
                          "val_mae": _r(np.array(h["val_mae"]) * desv, 6)}}
        print(f"    MSE prueba {mse:.5f} | MAE {mae:.5f} | {usadas} épocas | {seg} s entrenar, "
              f"{seg_ar} s autoregresivo", flush=True)
    return {"modelos": modelos, "epocas_max": epocas, "early": early, **info}


def principal():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo", choices=["seno", "coseno", "compleja"], help="entrenar solo una parte")
    ap.add_argument("--ventanas-ar", type=int, default=10,
                    help="cuántas ventanas de prueba (repartidas) llevan predicción autoregresiva")
    args = ap.parse_args()

    os.makedirs(SALIDA, exist_ok=True)
    res = json.load(open(RUTA_JSON, encoding="utf-8")) if os.path.exists(RUTA_JSON) else {}
    arrays = {}
    if os.path.exists(RUTA_NPZ):
        previo = np.load(RUTA_NPZ)
        arrays = {k: previo[k] for k in previo.files}
    res["config"] = {"w": S.W, "p": S.P, "epocas": S.EPOCAS, "lote": S.LOTE, "paciencia": S.PACIENCIA,
                     "epocas_max_corregida": S.EPOCAS_MAX_CORREGIDA, "fracciones": list(S.FRACCIONES),
                     "semilla": S.SEMILLA, "piso_ruido": S.PISO_RUIDO, "ventanas_ar": args.ventanas_ar,
                     "version_tensorflow": S.tf.__version__}

    if args.solo in (None, "seno"):
        print("\n" + "=" * 70 + "\n  SENO (cuaderno: 15-20-14, tanh)\n" + "=" * 70, flush=True)
        res["seno"] = RR.entrenar_seno()

    series = {}
    if args.solo in (None, "coseno"):
        series["coseno"] = S.serie_coseno()[1]
    if args.solo in (None, "compleja"):
        c = S.serie_compleja()
        series["compleja"] = c["y"]
        for k in ("t", "tendencia", "estacionalidad", "ruido"):
            arrays[f"compleja_{k}"] = c[k].astype("float32")
    for senal, y in series.items():
        print("\n" + "=" * 70 + f"\n  SERIE: {senal}\n" + "=" * 70, flush=True)
        arrays[f"{senal}_serie"] = y.astype("float32")
        res[senal] = {"varianza_senal": float(np.var(y)), "puntos": int(len(y))}
        for version in ("cuaderno", "corregida"):
            res[senal][version] = entrenar_version(senal, version, y, args.ventanas_ar, arrays)
        if senal == "compleja":
            res[senal]["piso_ruido"] = S.PISO_RUIDO

    np.savez_compressed(RUTA_NPZ, **arrays)
    with open(RUTA_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("\nListo. Archivos en", SALIDA)


if __name__ == "__main__":
    principal()
