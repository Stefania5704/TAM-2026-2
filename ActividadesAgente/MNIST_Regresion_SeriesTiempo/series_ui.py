"""
Piezas visuales que comparten las páginas de «Series de tiempo».

Aquí NO se entrena nada ni se importa TensorFlow: todo se dibuja a partir de los archivos que
dejó entrenar_series.py (resultados.json y predicciones.npz).
"""
import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import visualizaciones as viz
from comun import miles, mostrar, num

NOMBRES = ["DNN", "SimpleRNN", "LSTM", "GRU"]
COLOR = {"DNN": viz.ORQUIDEA, "SimpleRNN": viz.ORO_ROSA, "LSTM": viz.SALVIA, "GRU": "#6C4A9E"}
TRAZO = {"DNN": "--", "SimpleRNN": "--", "LSTM": "-.", "GRU": ":"}
CONTEXTO = "#B8A6BD"
VERSIONES = {"cuaderno": "Versión del cuaderno", "corregida": "Versión corregida"}


# ---------------------------------------------------------------------------
# Tablas y curvas
# ---------------------------------------------------------------------------
def tabla_resultados(ver, piso=None):
    """Una fila por modelo: parámetros, MSE y MAE en prueba, épocas (y cuántas veces el piso del ruido)."""
    filas = []
    for n in NOMBRES:
        m = ver["modelos"][n]
        fila = {"Modelo": n, "Parámetros": miles(m["parametros"]),
                "MSE en prueba": num(m["mse_prueba"], 4), "MAE en prueba": num(m["mae_prueba"], 4),
                "Épocas usadas": f"{m['epocas_usadas']}" + (f" (mejor: {m['mejor_epoca']})" if m["mejor_epoca"] else "")}
        if piso:
            fila["MSE ÷ piso del ruido"] = f"{m['mse_prueba'] / piso:.1f} ×".replace(".", ",")
        filas.append(fila)
    return pd.DataFrame(filas)


def curvas_validacion(ver, piso=None, altura=300, escala_log=True):
    """Pérdida de validación (MSE) por época de los 4 modelos; opcionalmente la línea del piso del ruido."""
    filas = [{"modelo": n, "época": e + 1, "MSE": v}
             for n in NOMBRES for e, v in enumerate(ver["modelos"][n]["historial"]["val_loss"])]
    esc = alt.Scale(type="log") if escala_log else alt.Scale(zero=False)
    g = (alt.Chart(pd.DataFrame(filas)).mark_line(strokeWidth=2.2, point=True)
         .encode(x=alt.X("época:Q", axis=alt.Axis(tickMinStep=1)),
                 y=alt.Y("MSE:Q", scale=esc, title="MSE de validación"),
                 color=alt.Color("modelo:N", scale=alt.Scale(domain=NOMBRES, range=[COLOR[n] for n in NOMBRES]),
                                 legend=alt.Legend(orient="top", title=None)),
                 tooltip=["modelo", "época", alt.Tooltip("MSE:Q", format=".4f")])
         .properties(height=altura))
    if piso:
        regla = (alt.Chart(pd.DataFrame({"y": [piso]})).mark_rule(strokeDash=[6, 4], color=viz.CIRUELA, size=1.6)
                 .encode(y="y:Q"))
        g = g + regla
    return viz._estilo_altair(g)


def tabla_comparacion(res_senal, piso=None):
    """Versión del cuaderno y versión corregida lado a lado, una fila por modelo."""
    cu, co = res_senal["cuaderno"]["modelos"], res_senal["corregida"]["modelos"]
    filas = []
    for n in NOMBRES:
        fila = {"Modelo": n,
                "MSE · cuaderno": num(cu[n]["mse_prueba"], 4), "MSE · corregida": num(co[n]["mse_prueba"], 4),
                "MAE · cuaderno": num(cu[n]["mae_prueba"], 4), "MAE · corregida": num(co[n]["mae_prueba"], 4),
                "Épocas · cuaderno": f"{cu[n]['epocas_usadas']}", "Épocas · corregida": f"{co[n]['epocas_usadas']}"}
        if piso:
            fila["MSE corregida ÷ piso"] = f"{co[n]['mse_prueba'] / piso:.1f} ×".replace(".", ",")
        filas.append(fila)
    return pd.DataFrame(filas)


def grafico_comparacion(res_senal, piso=None, altura=280):
    """Barras agrupadas: MSE en prueba de cada modelo, versión del cuaderno contra versión corregida."""
    filas = [{"modelo": n, "versión": VERSIONES[v], "MSE": res_senal[v]["modelos"][n]["mse_prueba"]}
             for n in NOMBRES for v in ("cuaderno", "corregida")]
    g = (alt.Chart(pd.DataFrame(filas)).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
         .encode(x=alt.X("modelo:N", sort=NOMBRES, title=None, axis=alt.Axis(labelAngle=0)),
                 xOffset="versión:N",
                 y=alt.Y("MSE:Q", title="MSE en prueba (más bajo = mejor)"),
                 color=alt.Color("versión:N", scale=alt.Scale(domain=list(VERSIONES.values()),
                                                              range=[viz.ORO_ROSA, viz.SALVIA]),
                                 legend=alt.Legend(orient="top", title=None)),
                 tooltip=["modelo", "versión", alt.Tooltip("MSE:Q", format=".4f")])
         .properties(height=altura))
    if piso:
        g = g + alt.Chart(pd.DataFrame({"y": [piso]})).mark_rule(strokeDash=[6, 4], color=viz.CIRUELA, size=1.6).encode(y="y:Q")
    return viz._estilo_altair(g)


def grafico_piso(ver, piso, altura=300):
    """Barras del MSE en prueba de cada modelo contra la línea del piso (varianza del ruido)."""
    df = pd.DataFrame({"modelo": NOMBRES, "MSE": [ver["modelos"][n]["mse_prueba"] for n in NOMBRES]})
    barras = (alt.Chart(df).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
              .encode(x=alt.X("modelo:N", sort=NOMBRES, title=None, axis=alt.Axis(labelAngle=0)),
                      y=alt.Y("MSE:Q", title="MSE en prueba"),
                      color=alt.Color("modelo:N", scale=alt.Scale(domain=NOMBRES, range=[COLOR[n] for n in NOMBRES]),
                                      legend=None),
                      tooltip=["modelo", alt.Tooltip("MSE:Q", format=".4f")]))
    regla = alt.Chart(pd.DataFrame({"y": [piso], "t": [f"piso = {piso:.4f}".replace(".", ",")]})) \
        .mark_rule(strokeDash=[6, 4], color=viz.CIRUELA, size=2).encode(y="y:Q")
    texto = alt.Chart(pd.DataFrame({"y": [piso], "t": [f"piso del ruido = {piso:.4f}".replace(".", ",")]})) \
        .mark_text(align="left", dx=6, dy=-8, color=viz.CIRUELA, fontSize=12).encode(y="y:Q", text="t:N", x=alt.value(4))
    return viz._estilo_altair((barras + regla + texto).properties(height=altura))


def grafico_senales(res, version, altura=300):
    """MSE de cada modelo en la señal simple (coseno) y en la compleja, en escala logarítmica."""
    filas = [{"modelo": n, "señal": nombre_senal, "MSE": res[clave][version]["modelos"][n]["mse_prueba"]}
             for n in NOMBRES for clave, nombre_senal in (("coseno", "Coseno (simple)"), ("compleja", "Compleja"))]
    g = (alt.Chart(pd.DataFrame(filas)).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
         .encode(x=alt.X("modelo:N", sort=NOMBRES, title=None, axis=alt.Axis(labelAngle=0)),
                 xOffset="señal:N",
                 y=alt.Y("MSE:Q", scale=alt.Scale(type="log"), title="MSE en prueba (escala log)"),
                 color=alt.Color("señal:N", scale=alt.Scale(domain=["Coseno (simple)", "Compleja"],
                                                            range=[viz.SALVIA, viz.ORQUIDEA]),
                                 legend=alt.Legend(orient="top", title=None)),
                 tooltip=["modelo", "señal", alt.Tooltip("MSE:Q", format=".4f")])
         .properties(height=altura))
    return viz._estilo_altair(g)


# ---------------------------------------------------------------------------
# Gráfica 2 × 2 como la del cuaderno (+ la realidad en la columna autoregresiva)
# ---------------------------------------------------------------------------
def datos_ventana(arr, senal, version, pos, w, p):
    """Todo lo de UNA ventana de prueba: entrada, realidad, predicciones directas y autoregresivas."""
    y = arr[f"{senal}_serie"]
    idx = arr[f"{senal}_{version}_idx_ar"]
    ini = arr[f"{senal}_{version}_ini_te"]
    k = int(idx[pos])
    i = int(ini[k])
    return {"k": k, "inicio": i, "ventana": y[i:i + w], "real": y[i + w:i + w + p],
            "directa": {n: arr[f"{senal}_{version}_{n}_directa"][k] for n in NOMBRES},
            "ar": {n: arr[f"{senal}_{version}_{n}_ar"][pos] for n in NOMBRES}}


def metricas_ventana(d):
    """MSE de la predicción directa y de la autoregresiva en esa ventana, por modelo."""
    filas = []
    for n in NOMBRES:
        filas.append({"Modelo": n,
                      "MSE directo": num(float(np.mean((d["directa"][n] - d["real"]) ** 2)), 4),
                      "MSE autoregresivo": num(float(np.mean((d["ar"][n] - d["real"]) ** 2)), 4)})
    return pd.DataFrame(filas)


def figura_2x2(d, w, p, n_ctx_izq):
    """Izquierda: predicción directa de los 200 puntos. Derecha: autoregresiva (el error se acumula)."""
    fig, ejes = plt.subplots(2, 2, figsize=(13, 8.2))
    fig.patch.set_alpha(0)
    x_ven = np.arange(w)
    x_fut = np.arange(w, w + p)
    c0 = max(0, w - n_ctx_izq)
    for fila, grupo in enumerate([["DNN"], ["SimpleRNN", "LSTM", "GRU"]]):
        izq, der = ejes[fila]
        izq.plot(np.arange(c0, w), d["ventana"][c0:], color=CONTEXTO, lw=1.6, label="Ventana de entrada")
        der.plot(x_ven, d["ventana"], color=CONTEXTO, lw=1.2, label="Ventana de entrada")
        for ax in (izq, der):
            ax.plot(x_fut, d["real"], color=viz.CIRUELA, lw=2.4, label="Realidad")
        for n in grupo:
            izq.plot(x_fut, d["directa"][n], TRAZO[n], color=COLOR[n], lw=2, label=f"Predicción {n}")
            der.plot(x_fut, d["ar"][n], TRAZO[n], color=COLOR[n], lw=2, label=f"Autoregresivo {n}")
        nombre_grupo = "DNN" if fila == 0 else "recurrentes (SimpleRNN, LSTM, GRU)"
        izq.set_title(f"Predicción directa de {p} puntos — {nombre_grupo}", fontsize=11, color=viz.CIRUELA)
        der.set_title(f"Predicción autoregresiva (error acumulado) — {nombre_grupo}", fontsize=11, color=viz.CIRUELA)
        for ax in (izq, der):
            ax.grid(True, color=viz.CUARZO, lw=0.8)
            ax.set_facecolor("none")
            ax.legend(fontsize=8, loc="upper left", framealpha=0.85)
            ax.set_xlabel("puntos de la ventana + horizonte")
    fig.tight_layout()
    return fig


def error_acumulado(d):
    """Gráfico de líneas: error cuadrático acumulado de la predicción autoregresiva, paso a paso."""
    filas = []
    for n in NOMBRES:
        acum = np.cumsum((d["ar"][n] - d["real"]) ** 2)
        filas += [{"modelo": n, "paso": s + 1, "error acumulado": float(v)} for s, v in enumerate(acum)]
    g = (alt.Chart(pd.DataFrame(filas)).mark_line(strokeWidth=2.2)
         .encode(x=alt.X("paso:Q", title="paso hacia el futuro (puntos)"),
                 y=alt.Y("error acumulado:Q", title="suma de errores al cuadrado"),
                 color=alt.Color("modelo:N", scale=alt.Scale(domain=NOMBRES, range=[COLOR[n] for n in NOMBRES]),
                                 legend=alt.Legend(orient="top", title=None)),
                 tooltip=["modelo", "paso", alt.Tooltip("error acumulado:Q", format=".3f")])
         .properties(height=230))
    return viz._estilo_altair(g)


def bloque_predicciones(arr, cfg, senal, version, clave, etiqueta_tiempo, n_ctx_izq):
    """Selector de ventana + gráfica 2×2 + tabla de errores + error acumulado."""
    idx = arr[f"{senal}_{version}_idx_ar"]
    ini = arr[f"{senal}_{version}_ini_te"]
    total = len(ini)
    pos = st.select_slider(
        "Ventana de prueba a mirar", options=list(range(len(idx))), value=len(idx) - 1, key=clave,
        format_func=lambda j: f"n.º {int(idx[j]) + 1} de {total}",
        help="Cada ventana de prueba es un tramo distinto de la serie. Guardé las predicciones "
             "autoregresivas de unas cuantas ventanas repartidas a lo largo de la prueba.")
    d = datos_ventana(arr, senal, version, pos, cfg["w"], cfg["p"])
    st.caption(f"Ventana de prueba n.º {d['k'] + 1} de {total}. {etiqueta_tiempo(d['inicio'])}")
    mostrar(figura_2x2(d, cfg["w"], cfg["p"], n_ctx_izq))
    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        st.markdown("**Error de esta ventana**")
        st.dataframe(metricas_ventana(d), hide_index=True, width="stretch")
    with c2:
        st.markdown("**Cómo se acumula el error autoregresivo**")
        st.altair_chart(error_acumulado(d), width="stretch")


# ---------------------------------------------------------------------------
# Diagramas
# ---------------------------------------------------------------------------
def diagrama_ventaneo(y, inicio, w, p):
    """Arriba: un tramo de la serie con la ventana de entrada (w) y el horizonte (p). Abajo: tres ventanas
    consecutivas, cada una desplazada p puntos respecto de la anterior."""
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 5.4), gridspec_kw={"height_ratios": [2.2, 1.3]})
    fig.patch.set_alpha(0)
    margen = 150
    a, b = inicio - margen, inicio + w + p + margen
    x = np.arange(a, b)
    ax.plot(x, y[a:b], color=CONTEXTO, lw=1.4)
    ax.axvspan(inicio, inicio + w, color=viz.CUARZO, alpha=0.75)
    ax.axvspan(inicio + w, inicio + w + p, color=viz.ORQUIDEA, alpha=0.30)
    ax.plot(np.arange(inicio, inicio + w), y[inicio:inicio + w], color=viz.CIRUELA, lw=1.4)
    ax.plot(np.arange(inicio + w, inicio + w + p), y[inicio + w:inicio + w + p], color=viz.ORQUIDEA, lw=2.2)
    cima = ax.get_ylim()[1]
    ax.annotate("", xy=(inicio + w, cima), xytext=(inicio, cima),
                arrowprops=dict(arrowstyle="<->", color=viz.CIRUELA, lw=1.5))
    ax.text(inicio + w / 2, cima, f"ENTRADA: ventana de w = {miles(w)} puntos (lo que el modelo ve)",
            ha="center", va="bottom", color=viz.CIRUELA, fontsize=10)
    ax.annotate("", xy=(inicio + w + p, cima), xytext=(inicio + w, cima),
                arrowprops=dict(arrowstyle="<->", color=viz.ORQUIDEA, lw=1.5))
    ax.text(inicio + w + p / 2, cima * 0.98, f"p = {p}\nSALIDA", ha="left", va="top",
            color=viz.ORQUIDEA, fontsize=10, rotation=0)
    ax.set_xlim(a, b)
    ax.set_ylabel("valor de la serie")
    ax.set_title("Una ventana: el modelo mira w puntos y debe adivinar los p siguientes", color=viz.CIRUELA)
    ax.set_xticks([])
    # tres ventanas consecutivas
    for j in range(3):
        o = j * p
        ax2.barh(-j, w, left=o, height=0.55, color=viz.CUARZO, edgecolor=viz.CIRUELA, lw=1)
        ax2.barh(-j, p, left=o + w, height=0.55, color=viz.ORQUIDEA, alpha=0.75, edgecolor=viz.ORQUIDEA)
        ax2.text(o + w / 2, -j, f"entrada de la ventana {j + 1}", ha="center", va="center", fontsize=9, color=viz.CIRUELA)
    ax2.set_yticks([])
    ax2.set_xlim(a - inicio - 0, w + 3 * p + margen)
    ax2.set_xlabel(f"posición en la serie (puntos): cada ventana nueva se corre p = {p} puntos")
    for s in ("top", "right", "left"):
        ax2.spines[s].set_visible(False)
    ax2.set_facecolor("none")
    ax.set_facecolor("none")
    fig.tight_layout()
    return fig


def diagrama_fuga(w, p):
    """Muestra que la ventana de prueba k y la de entrenamiento k+1 ocupan EXACTAMENTE el mismo tramo."""
    fig, ax = plt.subplots(figsize=(12, 3.3))
    fig.patch.set_alpha(0)
    filas = [("Entrenamiento k", 0, viz.SALVIA), ("Entrenamiento k+1", p, viz.SALVIA), ("Prueba k", p, viz.ORQUIDEA)]
    for j, (etq, o, col) in enumerate(filas):
        y0 = -j * 1.0
        ax.barh(y0, w, left=o, height=0.62, color=col, alpha=0.30, edgecolor=col, lw=1.4)
        ax.barh(y0, p, left=o + w, height=0.62, color=col, alpha=0.75, edgecolor=col, lw=1.4)
        ax.text(-30, y0, etq, ha="right", va="center", fontsize=10, color=viz.CIRUELA)
    ax.axvspan(p, p + w + p, ymin=0.02, ymax=0.62, color=viz.ORO_ROSA, alpha=0.18, zorder=0)
    ax.text(p + (w + p) / 2, -2.58, "mismo tramo de la serie: «prueba k» = «entrenamiento k+1»",
            ha="center", va="top", fontsize=10, color=viz.CIRUELA)
    ax.set_xlim(-w * 0.2, w + 2 * p + 40)
    ax.set_ylim(-3.0, 0.6)
    ax.set_yticks([])
    ax.set_xlabel("posición en la serie (puntos).   Tono claro = entrada (w).   Tono fuerte = horizonte (p).")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_facecolor("none")
    fig.tight_layout()
    return fig


def diagrama_cronologico(n, tramos):
    """Una barra con los tres tramos consecutivos (entrenamiento, validación, prueba)."""
    fig, ax = plt.subplots(figsize=(12, 1.7))
    fig.patch.set_alpha(0)
    colores = {"entrenamiento": viz.SALVIA, "validacion": viz.ORO_ROSA, "prueba": viz.ORQUIDEA}
    nombres = {"entrenamiento": "Entrenamiento", "validacion": "Validación", "prueba": "Prueba"}
    for k, (a, b) in tramos.items():
        ax.barh(0, b - a, left=a, height=0.7, color=colores[k], alpha=0.85, edgecolor="white", lw=3)
        ax.text((a + b) / 2, 0, f"{nombres[k]}\n{(b - a) / n * 100:.0f} %", ha="center", va="center",
                color="white", fontsize=10, fontweight="bold")
    ax.set_xlim(0, n)
    ax.set_yticks([])
    ax.set_xlabel("tiempo →   (tres tramos consecutivos: ninguna ventana cruza de un tramo a otro)")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_facecolor("none")
    fig.tight_layout()
    return fig
