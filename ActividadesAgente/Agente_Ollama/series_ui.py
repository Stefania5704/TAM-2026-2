"""
Piezas visuales que comparten las páginas de «Series de tiempo».

Casi todo se dibuja a partir de los archivos que dejó entrenar_series.py (resultados.json y
predicciones.npz). La excepción es laboratorio(): genera la señal con controles y, SOLO al pulsar
«Entrenar DNN», entrena en vivo con series_vivo.py (TensorFlow se importa en ese momento).
"""
import sys
import time

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import series_vivo as V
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
    for n in (n for n in NOMBRES if n in d["directa"]):
        filas.append({"Modelo": n,
                      "MSE directo": num(float(np.mean((d["directa"][n] - d["real"]) ** 2)), 4),
                      "MSE autoregresivo": num(float(np.mean((d["ar"][n] - d["real"][:len(d["ar"][n])]) ** 2)), 4)})
    return pd.DataFrame(filas)


def figura_2x2(d, w, p, n_ctx_izq):
    """Izquierda: predicción directa de los p puntos. Derecha: autoregresiva (el error se acumula).
    Una fila por grupo de modelos presente en d (DNN; SimpleRNN, LSTM y GRU): 2 × 2 con los cuatro."""
    grupos = [g for g in (["DNN"], ["SimpleRNN", "LSTM", "GRU"]) if any(n in d["directa"] for n in g)]
    fig, ejes = plt.subplots(len(grupos), 2, figsize=(13, 4.1 * len(grupos)), squeeze=False)
    fig.patch.set_alpha(0)
    x_ven = np.arange(w)
    x_fut = np.arange(w, w + p)
    c0 = max(0, w - n_ctx_izq)
    for fila, grupo in enumerate(grupos):
        grupo = [n for n in grupo if n in d["directa"]]
        izq, der = ejes[fila]
        izq.plot(np.arange(c0, w), d["ventana"][c0:], color=CONTEXTO, lw=1.6, label="Ventana de entrada")
        der.plot(x_ven, d["ventana"], color=CONTEXTO, lw=1.2, label="Ventana de entrada")
        for ax in (izq, der):
            ax.plot(x_fut, d["real"], color=viz.CIRUELA, lw=2.4, label="Realidad")
        for n in grupo:
            izq.plot(x_fut, d["directa"][n], TRAZO[n], color=COLOR[n], lw=2, label=f"Predicción {n}")
            der.plot(x_fut[:len(d["ar"][n])], d["ar"][n], TRAZO[n], color=COLOR[n], lw=2, label=f"Autoregresivo {n}")
        nombre_grupo = "DNN" if grupo == ["DNN"] else "recurrentes (" + ", ".join(grupo) + ")"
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
    for n in (n for n in NOMBRES if n in d["ar"]):
        acum = np.cumsum((d["ar"][n] - d["real"][:len(d["ar"][n])]) ** 2)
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
# Laboratorio en vivo: genera la señal y entrena una DNN (compartido por las dos páginas)
# ---------------------------------------------------------------------------
def linea(t, v, color, altura, titulo_y, dominio=None, estilo=True, titulo_x="tiempo t"):
    """Una línea de altair (t, valor) con el estilo de la app."""
    df = pd.DataFrame({"t": t, "valor": v})
    esc = alt.Scale(domain=dominio) if dominio else alt.Scale(zero=False)
    g = (alt.Chart(df).mark_line(color=color, strokeWidth=1.6)
         .encode(x=alt.X("t:Q", title=titulo_x), y=alt.Y("valor:Q", scale=esc, title=titulo_y),
                 tooltip=[alt.Tooltip("t:Q", format=".3f"), alt.Tooltip("valor:Q", format=".3f")])
         .properties(height=altura))
    return viz._estilo_altair(g) if estilo else g


def _fm(x):
    """Error con 4 decimales (5 si es muy pequeño) y coma decimal."""
    return num(x, 5 if x < 0.001 else 4)


def _guardar(cache, orden, clave, valor, maximo=8):
    """Guarda en la caché de la sesión y borra lo más viejo si hay demasiado (la memoria no crece sin límite)."""
    cache[clave] = valor
    if clave in orden:
        orden.remove(clave)
    orden.append(clave)
    while len(orden) > maximo:
        cache.pop(orden.pop(0), None)


def _grafico_mse(filas, piso):
    """Barras del MSE en prueba por modelo/variante, con la línea del piso del ruido."""
    g = (alt.Chart(pd.DataFrame(filas)).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
         .encode(x=alt.X("etiqueta:N", sort=None, title=None, axis=alt.Axis(labelAngle=0, labelLimit=140)),
                 y=alt.Y("MSE:Q", title="MSE en prueba"),
                 color=alt.Color("modelo:N", scale=alt.Scale(domain=NOMBRES, range=[COLOR[n] for n in NOMBRES]),
                                 legend=None),
                 tooltip=["etiqueta", alt.Tooltip("MSE:Q", format=".5f")]).properties(height=260))
    if piso > 0:
        g = g + (alt.Chart(pd.DataFrame({"y": [piso]})).mark_rule(strokeDash=[6, 4], color=viz.CIRUELA, size=2)
                 .encode(y="y:Q"))
    return viz._estilo_altair(g)


def _resultados_dnn(senal, variantes, rec, sigma):
    """Métricas, comparación con el piso del ruido, gráfica 2 × 2 y errores de lo ya entrenado."""
    piso = sigma ** 2
    sin = next((r for r in variantes if not r["quitar_tendencia"]), None)
    con = next((r for r in variantes if r["quitar_tendencia"]), None)
    principal = variantes[-1]
    y, w, p = principal["y"], principal["w"], principal["p"]

    st.markdown("**Error de la DNN en el tramo de prueba** (el último 20 % de la serie, que no vio al entrenar)")
    if sin and con:
        a, b = st.columns(2, gap="large")
        for col, r, titulo in ((a, sin, "Sin quitar la tendencia"), (b, con, "Quitando la tendencia")):
            m = r["modelos"]["DNN"]
            with col:
                st.markdown(f"**{titulo}**")
                m1, m2, m3 = st.columns(3)
                if r is con:
                    s = sin["modelos"]["DNN"]
                    dl = lambda x, y0: f"{(x - y0) / y0 * 100:+.0f} %".replace(".", ",") if y0 > 0 else None
                    m1.metric("MSE (directa)", _fm(m["mse"]), dl(m["mse"], s["mse"]), delta_color="inverse")
                    m2.metric("MAE (directa)", _fm(m["mae"]), dl(m["mae"], s["mae"]), delta_color="inverse")
                    m3.metric("MSE autoregresivo", _fm(m["mse_ar"]), dl(m["mse_ar"], s["mse_ar"]), delta_color="inverse")
                else:
                    m1.metric("MSE (directa)", _fm(m["mse"]))
                    m2.metric("MAE (directa)", _fm(m["mae"]))
                    m3.metric("MSE autoregresivo", _fm(m["mse_ar"]))
        mejora = sin["modelos"]["DNN"]["mse"] / max(con["modelos"]["DNN"]["mse"], 1e-12)
        st.markdown(
            "<div class='nota'><b>Lectura.</b> "
            + (f"Quitar la tendencia dejó el MSE directo en {_fm(con['modelos']['DNN']['mse'])} contra "
               f"{_fm(sin['modelos']['DNN']['mse'])} sin quitarla (<b>{num(mejora, 1)} veces</b> "
               f"{'menos' if mejora >= 1 else 'más'} error). "
               if mejora >= 1 else
               f"Con estos valores quitar la tendencia <b>no ayudó</b>: MSE {_fm(con['modelos']['DNN']['mse'])} "
               f"contra {_fm(sin['modelos']['DNN']['mse'])} sin quitarla (si la serie casi no tiene tendencia, "
               "la recta ajustada solo agrega ruido). ")
            + "Los porcentajes de la derecha comparan contra la versión sin corregir (más bajo = mejor).</div>",
            unsafe_allow_html=True)
    else:
        m = principal["modelos"]["DNN"]
        m1, m2, m3 = st.columns(3)
        m1.metric("MSE (directa)", _fm(m["mse"]))
        m2.metric("MAE (directa)", _fm(m["mae"]))
        m3.metric("MSE autoregresivo", _fm(m["mse_ar"]))
        if principal["quitar_tendencia"]:
            st.caption("Esta versión quita la tendencia. Para ver cuánto cambia el error contra la versión sin "
                       "corregir, deja activado el interruptor y pulsa Entrenar DNN otra vez.")

    # --- contra el piso del ruido ---
    mejor = principal["modelos"]["DNN"]["mse"]
    if piso > 0:
        st.markdown(f"**Contra el piso del ruido.** Con σ = {num(sigma, 2)}, el MSE mínimo alcanzable es "
                    f"σ² = {num(piso, 4)}. La DNN queda en {_fm(mejor)}, es decir "
                    f"**{num(mejor / piso, 1)} veces el piso**"
                    + (f" (y {num(max(mejor - piso, 0), 4)} de ese error todavía era evitable)." if mejor > piso
                       else " (por debajo del piso: con pocas ventanas de prueba puede pasar por azar)."))
    else:
        st.markdown("**Contra el piso del ruido.** Con σ = 0 no hay ruido: el piso es 0 y todo el error es "
                    "evitable (lo que aún no aprendió la red).")
    filas = [{"etiqueta": "DNN sin quitar tendencia" if r is sin else "DNN quitando tendencia", "modelo": "DNN",
              "MSE": r["modelos"]["DNN"]["mse"]} for r in variantes]
    if rec:
        filas += [{"etiqueta": n, "modelo": n, "MSE": rec["modelos"][n]["mse"]} for n in V.MODELOS_RECURRENTES]
    st.altair_chart(_grafico_mse(filas, piso), width="stretch")
    st.caption("Línea punteada: piso del ruido σ²" if piso > 0 else "Sin ruido (σ = 0): no hay línea de piso.")
    m = principal["modelos"]["DNN"]
    st.caption(f"DNN: {m['usadas']} épocas usadas (mejor: {m['mejor']}), {m['seg']} s entrenando y "
               f"{m['seg_ar']} s en la predicción autoregresiva de {principal['pasos_ar']} pasos. Ventanas: "
               f"{principal['ventanas']['entrenamiento']} de entrenamiento, {principal['ventanas']['validacion']} "
               f"de validación y {principal['ventanas']['prueba']} de prueba.")

    # --- recurrentes entrenadas en vivo ---
    if rec:
        st.markdown(f"**Recurrentes entrenadas en vivo** (ventana más corta: {rec['w_modelo']} puntos, para que "
                    "sea rápido; predicen los mismos p puntos)")
        st.dataframe(pd.DataFrame([{"Modelo": n, "MSE directo": _fm(rec["modelos"][n]["mse"]),
                                    "MAE directo": _fm(rec["modelos"][n]["mae"]),
                                    "MSE autoregresivo": _fm(rec["modelos"][n]["mse_ar"]),
                                    "Épocas": rec["modelos"][n]["usadas"],
                                    "Segundos": rec["modelos"][n]["seg"] + rec["modelos"][n]["seg_ar"]}
                                   for n in V.MODELOS_RECURRENTES]), hide_index=True, width="stretch")

    # --- gráfica 2x2 ---
    n_v = len(principal["ini_te"])
    st.markdown("**Predicciones** (ventanas del último 20 % de la serie)")
    pos = st.slider("Ventana de prueba a mirar", 1, n_v, n_v, key=f"viv_{senal}_ventana_{n_v}_{int(principal['quitar_tendencia'])}") - 1
    i = int(principal["ini_te"][pos])
    d = {"k": pos, "inicio": i, "ventana": y[i:i + w], "real": principal["real"][pos],
         "directa": {"DNN": principal["directa"]["DNN"][pos]}, "ar": {"DNN": principal["ar"]["DNN"][pos]}}
    if rec:
        for n in V.MODELOS_RECURRENTES:
            d["directa"][n] = rec["directa"][n][pos]
            d["ar"][n] = rec["ar"][n][pos]
    mostrar(figura_2x2(d, w, p, w if senal == "coseno" else min(100, w)))
    if not rec:
        st.caption("Con solo la DNN la figura tiene una fila. Si entrenas también las recurrentes, se completa el 2 × 2.")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("**Error de esta ventana**")
        st.dataframe(metricas_ventana(d), hide_index=True, width="stretch")
    with c2:
        st.markdown("**Cómo se acumula el error autoregresivo**")
        st.altair_chart(error_acumulado(d), width="stretch")


@st.fragment
def laboratorio(senal):
    """
    Controles + señal + entrenamiento en vivo. Es un fragmento: mover un control solo vuelve a ejecutar ESTA
    función (no toda la página), así la señal se redibuja al instante. Entrenar solo ocurre al pulsar el botón.
    """
    pr = V.PERFILES[senal]
    k = lambda s: f"viv_{senal}_{s}"
    est = st.session_state.setdefault(k("estado"), {"cache": {}, "orden": [], "mostrar": None,
                                                    "rec": {}, "orden_rec": [], "mostrar_rec": None, "tiempo": None})
    lo, hi = pr["rango_f"]

    # ---------------- controles de la señal ----------------
    st.markdown("#### Genera la señal")
    st.caption("Estos controles están aquí, no en la barra lateral. La señal se redibuja al instante (no entrena nada).")
    with st.container(border=True):
        c = st.columns(4, gap="medium")
        pend = c[0].slider("Pendiente de la tendencia", *pr["rango_pendiente"], pr["pendiente"], pr["paso_pendiente"],
                           format=pr["fmt_pendiente"], key=k("pend"))
        sigma = c[1].slider("Ruido σ", 0.0, 1.0, pr["sigma"], 0.01, key=k("sigma"),
                            help="Desviación estándar del ruido gaussiano. El MSE mínimo alcanzable es σ².")
        semilla = c[2].number_input("Semilla del ruido", 0, 99999, pr["semilla"], 1, key=k("semilla"))
        c[3].markdown(f"<div class='nota'>y(t) = tendencia + {pr['nom1'].lower()} + {pr['nom2'].lower()} + ruido"
                      f"<br>{miles(pr['n'])} puntos</div>", unsafe_allow_html=True)
        c = st.columns(4, gap="medium")
        f1 = c[0].slider(f"Frecuencia 1 · {pr['nom1'].lower()} ({pr['unidad_f']})", lo, hi, pr["f1"], pr["paso_f"],
                         format=pr["fmt_f"], key=k("f1"))
        a1 = c[1].slider("Amplitud 1", 0.0, 2.0, pr["a1"], 0.05, key=k("a1"))
        f2 = c[2].slider(f"Frecuencia 2 · {pr['nom2'].lower()} ({pr['unidad_f']})", lo, hi, pr["f2"], pr["paso_f"],
                         format=pr["fmt_f"], key=k("f2"))
        a2 = c[3].slider("Amplitud 2", 0.0, 2.0, pr["a2"], 0.05, key=k("a2"))

    g = V.generar(senal, pend, f1, a1, f2, a2, sigma, semilla)
    t, y = g["t"], g["y"]
    xt = f"tiempo ({pr['unidad_t']})" if pr["unidad_t"] else "tiempo t"
    base = linea(t[::10], y[::10], viz.ORQUIDEA, 230, "y(t)", estilo=False, titulo_x=xt)
    tend = (alt.Chart(pd.DataFrame({"t": t[::10], "valor": g["tendencia"][::10]}))
            .mark_line(color=viz.CIRUELA, strokeWidth=2.6).encode(x="t:Q", y="valor:Q"))
    st.markdown("**La señal completa** (la línea oscura es solo la tendencia)")
    st.altair_chart(viz._estilo_altair(base + tend), width="stretch")
    z = pr["zoom"]
    a, b, c3 = st.columns(3, gap="large")
    with a:
        st.markdown("**Tendencia**")
        st.altair_chart(linea(t[::40], g["tendencia"][::40], viz.CIRUELA, 180, "tendencia", titulo_x=xt), width="stretch")
    with b:
        st.markdown("**Estacionalidad** (un tramo)")
        st.altair_chart(linea(t[:z:max(1, z // 1000)], g["estacionalidad"][:z:max(1, z // 1000)], viz.SALVIA, 180,
                              "estacionalidad", titulo_x=xt), width="stretch")
    with c3:
        st.markdown("**Ruido** (un tramo)")
        st.altair_chart(linea(t[:z:max(1, z // 1000)], g["ruido"][:z:max(1, z // 1000)], viz.ORO_ROSA, 180,
                              "ruido", titulo_x=xt), width="stretch")

    # ---------------- controles del entrenamiento ----------------
    st.markdown("#### Entrena una DNN con esta señal")
    with st.container(border=True):
        c = st.columns(4, gap="medium")
        w = c[0].slider("Ventana w (puntos que ve)", 100, 2000, 1000, 100, key=k("w"))
        p = c[1].slider("Horizonte p (puntos a predecir)", 20, 400, 200, 20, key=k("p"))
        epocas = c[2].slider("Épocas máximas", 5, 60, 20, 5, key=k("epocas"),
                             help="Con EarlyStopping (paciencia 3) suele parar antes.")
        pasos = c[3].slider("Pasos autoregresivos", 10, 400, 200, 10, key=k("pasos"),
                            help="Cuántos puntos se predicen uno a uno (se recorta a p).")
        pasos = min(pasos, p)
        c = st.columns([1, 1, 1], gap="medium", vertical_alignment="bottom")
        quitar = c[0].toggle("Quitar la tendencia antes de modelar", key=k("detr"),
                             help="Resta una recta ajustada SOLO con el 70 % de entrenamiento, modela el residuo "
                                  "y se la vuelve a sumar al pronóstico. Entrena también la versión sin quitarla, "
                                  "para comparar lado a lado.")
        usar_rec = c[1].toggle("Entrenar también las recurrentes (lento)", key=k("rec"))
        entrenar = c[2].button("Entrenar DNN", type="primary", width="stretch", key=k("entrenar"))

    P = (pend, f1, a1, f2, a2, sigma, int(semilla), w, p, epocas, pasos)
    necesarias = [(P, False)] + ([(P, True)] if quitar else [])
    cache, orden = est["cache"], est["orden"]

    if entrenar:
        faltan = [n for n in necesarias if n not in cache]
        if not faltan:
            st.toast("Ya estaba entrenado con estos valores: no se repite.")
        t0 = time.time()
        for (_, detr) in faltan:
            frio = "series" not in sys.modules
            with st.spinner("Entrenando la DNN" + (" (la primera vez carga TensorFlow, unos segundos más)" if frio else "")
                            + ("… quitando la tendencia" if detr else "…")):
                res = V.entrenar_vivo(y, ["DNN"], w, p, epocas, pasos, detr)
            res["y"], res["P"] = y, P
            _guardar(cache, orden, (P, detr), res)
        est["mostrar"] = necesarias
        if faltan:
            est["tiempo"] = round(time.time() - t0, 1)

    # ---------------- recurrentes (opcional, lento) ----------------
    w_rec = ep_rec = None
    if usar_rec:
        with st.container(border=True):
            c = st.columns(3, gap="medium", vertical_alignment="bottom")
            w_rec = c[0].slider("Ventana de las recurrentes", 50, 300, 100, 50, key=k("w_rec"),
                                help="Más corta que la de la DNN: leer 1 000 pasos con una recurrente tarda mucho.")
            ep_rec = c[1].slider("Épocas de las recurrentes", 1, 10, 3, 1, key=k("ep_rec"))
            w_rec = min(w_rec, w)
            seg_est = V.estimar_recurrentes(pr["n"], w_rec, p, ep_rec, pasos)
            lanzar_rec = c[2].button(f"Entrenar recurrentes (≈ {seg_est:.0f} s)", width="stretch", key=k("entrenar_rec"))
            st.caption(f"Estimación de SimpleRNN + LSTM + GRU: **unos {seg_est:.0f} s** ({seg_est / 60:.1f} min), "
                       "medida en esta VM (4 núcleos, sin GPU) y redondeada hacia arriba. Si no quieres esperar, baja "
                       "las épocas, la ventana de las recurrentes o los pasos autoregresivos. No es parte de «Entrenar DNN»: "
                       "solo corre al pulsar este botón.")
        clave_rec = (P, quitar, w_rec, ep_rec)
        if lanzar_rec and clave_rec not in est["rec"]:
            t0 = time.time()
            with st.spinner(f"Entrenando SimpleRNN, LSTM y GRU (≈ {seg_est:.0f} s)…"):
                r = V.entrenar_vivo(y, V.MODELOS_RECURRENTES, w, p, ep_rec, pasos, quitar, w_modelo=w_rec)
            r["P"] = P
            _guardar(est["rec"], est["orden_rec"], clave_rec, r, maximo=3)
            est["mostrar_rec"] = clave_rec
            est["tiempo_rec"] = round(time.time() - t0, 1)
            est["estimado_rec"] = round(seg_est)
        elif lanzar_rec:
            est["mostrar_rec"] = clave_rec
            st.toast("Las recurrentes ya estaban entrenadas con estos valores.")

    # ---------------- qué mostrar ----------------
    if all(n in cache for n in necesarias):
        est["mostrar"], rancio = necesarias, False
    else:
        rancio = est["mostrar"] is not None
    if est["mostrar"] is None or any(n not in cache for n in est["mostrar"]):
        st.info("Aún no hay resultados con estos valores: pulsa **Entrenar DNN** (tarda unos segundos).")
        return
    if rancio:
        st.info("Los controles cambiaron; pulsa Entrenar DNN para actualizar. Abajo se ven los resultados de los "
                "valores anteriores.", icon=":material/update:")
    elif est["tiempo"] is not None:
        st.caption(f"Último entrenamiento: {est['tiempo']} s en total (reloj de pared; incluye cargar TensorFlow la "
                   "primera vez). Resultados guardados en esta sesión: cambiar un control no reentrena.")
    variantes = [cache[n] for n in est["mostrar"]]
    sigma_mostrado = variantes[-1]["P"][5]

    rec = None
    if usar_rec and est["mostrar_rec"] in est["rec"]:
        cand = est["rec"][est["mostrar_rec"]]
        principal = variantes[-1]
        if cand["P"] == principal["P"] and cand["quitar_tendencia"] == principal["quitar_tendencia"]:
            rec = cand
            if est.get("tiempo_rec"):
                st.caption(f"Recurrentes: entrené en {est['tiempo_rec']} s (estimado: {est.get('estimado_rec')} s).")
        else:
            st.info("Las recurrentes se entrenaron con otros valores; pulsa «Entrenar recurrentes» para actualizarlas.",
                    icon=":material/update:")
    _resultados_dnn(senal, variantes, rec, sigma_mostrado)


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
