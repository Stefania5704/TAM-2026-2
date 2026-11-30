"""
Página «Pronóstico del coseno» — primera de la sección «Series de tiempo».

Un coseno de 4 Hz (fs = 10 000) se corta en ventanas: el modelo recibe w = 1000 puntos y debe
adivinar los p = 200 siguientes. Se comparan DNN, SimpleRNN, LSTM y GRU, con predicción directa y
autoregresiva, y al final la versión CORREGIDA (partición cronológica, sin fuga de datos).

Arriba hay un laboratorio EN VIVO (series_ui.laboratorio): generas la señal y entrenas una DNN en segundos.
Todo lo demás se LEE de modelos/series/ (lo genera entrenar_series.py); la página no reentrena los modelos guardados.
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import series_ui as ui
import visualizaciones as viz
from comun import exigir_series, miles, mostrar, num

RES_TODO, ARR = exigir_series("coseno")
CFG, RES = RES_TODO["config"], RES_TODO["coseno"]
W, P = CFG["w"], CFG["p"]
CU, CO = RES["cuaderno"], RES["corregida"]
Y = ARR["coseno_serie"]


def tiempo(i):
    """Instante (s) en que empieza la ventana que arranca en el índice i."""
    return f"Empieza en t = {num(-2 + i / 10000, 2)} s."


mejor_cu = min(ui.NOMBRES, key=lambda n: CU["modelos"][n]["mse_prueba"])
mejor_co = min(ui.NOMBRES, key=lambda n: CO["modelos"][n]["mse_prueba"])

st.markdown(
    "<div class='hero'><div><h1>Pronosticar una onda con ventanas</h1>"
    "<p class='bajada'>Un coseno de 4 Hz, medido 10 000 veces por segundo durante 4 segundos (40 000 puntos). "
    f"En vez de darle a la red el tiempo, ahora le damos el <b>pasado reciente</b> ({miles(W)} puntos) y le "
    f"pedimos el <b>futuro inmediato</b> ({P} puntos). Comparamos cuatro tipos de red: DNN, SimpleRNN, LSTM y GRU."
    "</p></div></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 1. La señal y el ventaneo
# ---------------------------------------------------------------------------
st.markdown("## 1. La señal, el ventaneo y una DNN en vivo")
ui.laboratorio("coseno")

st.markdown("### El ventaneo")
st.caption(f"Cada ejemplo: una **entrada** de w = {miles(W)} puntos seguidos y una **salida** de los p = {P} puntos "
           "siguientes (valores por defecto). Para el siguiente ejemplo se corre la ventana p puntos.")
with st.expander("¿Qué es el ventaneo? Explicación y analogía"):
    st.markdown(
        f"Para entrenar una red a **pronosticar** hay que convertir la serie en ejemplos. Cada ejemplo es una "
        f"**ventana**: la **entrada** son {miles(W)} puntos seguidos (**w**, lo que el modelo ve) y la **salida** son los "
        f"{P} puntos que vienen justo después (**p**, el horizonte que debe adivinar). {miles(W)} puntos son 0,1 s: "
        f"menos de medio ciclo. {P} puntos son 0,02 s. La señal completa tiene 4 Hz: 4 ciclos por segundo, así que "
        "en 4 s hay 16 ciclos (cada ciclo dura 2 500 puntos).")
    st.markdown("<div class='nota'><b>Analogía.</b> Es como escuchar los últimos 0,1 segundos de una canción y "
                "tararear los 0,02 segundos que siguen. Para el siguiente ejemplo corremos la ventana "
                f"<b>p = {P}</b> puntos hacia adelante y repetimos.</div>", unsafe_allow_html=True)
mostrar(ui.diagrama_ventaneo(Y, 12000, W, P))
st.caption(f"De toda la serie salen {CU['ventanas']['entrenamiento']} ventanas de entrenamiento y "
           f"{CU['ventanas']['prueba']} de prueba (con el ventaneo del cuaderno).")

# ---------------------------------------------------------------------------
# 2. Los cuatro modelos
# ---------------------------------------------------------------------------
st.markdown("## 2. Cuatro modelos, la misma tarea")
st.write("Los cuatro reciben la ventana y entregan 200 números. Cambia la forma de «leer» la ventana:")
m = CU["modelos"]
arq = pd.DataFrame([
    {"Modelo": "DNN", "Arquitectura": "Dense 64 ReLU → Dense 64 ReLU → Dense 200", "Parámetros": miles(m["DNN"]["parametros"]),
     "Cómo lee la ventana": "Todos los 1000 puntos de golpe, como una foto"},
    {"Modelo": "SimpleRNN", "Arquitectura": "SimpleRNN(32) → Dense 200", "Parámetros": miles(m["SimpleRNN"]["parametros"]),
     "Cómo lee la ventana": "Punto por punto, con una memoria corta que se reescribe"},
    {"Modelo": "LSTM", "Arquitectura": "LSTM(32) → Dense 200", "Parámetros": miles(m["LSTM"]["parametros"]),
     "Cómo lee la ventana": "Punto por punto, con «puertas» que deciden qué recordar y qué olvidar"},
    {"Modelo": "GRU", "Arquitectura": "GRU(32) → Dense 200", "Parámetros": miles(m["GRU"]["parametros"]),
     "Cómo lee la ventana": "Como la LSTM, pero con menos puertas (más simple)"}])
st.dataframe(arq, hide_index=True, width="stretch")
with st.expander("Analogía: la foto contra el libro"):
    st.markdown(
        "<div class='nota'><b>Analogía.</b> La DNN mira una foto de todo el pasado a la vez. Las redes recurrentes "
        "<i>leen</i> el pasado como un libro, de izquierda a derecha, y van tomando notas en una libreta de 32 "
        "casillas. SimpleRNN reescribe la libreta entera en cada paso; LSTM y GRU tienen reglas para no borrar lo "
        "importante.</div>", unsafe_allow_html=True)
st.caption(f"Los cuatro: optimizador Adam, pérdida MSE, métrica MAE, {CFG['epocas']} épocas, lotes de {CFG['lote']}.")

# ---------------------------------------------------------------------------
# 3. Resultados de la versión del cuaderno
# ---------------------------------------------------------------------------
st.markdown("## 3. Resultados con el ventaneo del cuaderno")
st.dataframe(ui.tabla_resultados(CU), hide_index=True, width="stretch")
st.caption("MSE = error cuadrático medio; MAE = error absoluto medio, ambos sobre las ventanas de prueba "
           "(la amplitud de la señal es 1; su varianza, 0,5).")
a, b = st.columns(2, gap="large")
with a:
    st.markdown("**Pérdida de validación por época**")
    st.altair_chart(ui.curvas_validacion(CU), width="stretch")
with b:
    st.markdown("**MSE en prueba por modelo**")
    ranking = pd.DataFrame({"modelo": ui.NOMBRES, "MSE": [CU["modelos"][n]["mse_prueba"] for n in ui.NOMBRES]})
    gr = (alt.Chart(ranking).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
          .encode(x=alt.X("modelo:N", sort=ui.NOMBRES, title=None, axis=alt.Axis(labelAngle=0)),
                  y=alt.Y("MSE:Q", title="MSE en prueba"),
                  color=alt.Color("modelo:N", scale=alt.Scale(domain=ui.NOMBRES, range=[ui.COLOR[n] for n in ui.NOMBRES]),
                                  legend=None),
                  tooltip=["modelo", alt.Tooltip("MSE:Q", format=".4f")]).properties(height=300))
    st.altair_chart(viz._estilo_altair(gr), width="stretch")
st.markdown(f"<div class='nota'><b>Lectura.</b> En esta señal limpia el mejor es <b>{mejor_cu}</b> "
            f"(MSE {num(CU['modelos'][mejor_cu]['mse_prueba'], 4)}).</div>", unsafe_allow_html=True)

st.markdown("### Predicción directa y autoregresiva")
with st.expander("¿Qué diferencia hay entre predicción directa y autoregresiva?"):
    st.markdown(
        f"- **Directa (columna izquierda):** el modelo mira la ventana y entrega de una vez los {P} puntos siguientes.\n"
        "- **Autoregresiva (columna derecha):** el modelo predice **un** punto, lo agrega al final de la ventana, "
        "descarta el primero y repite 200 veces. Cada paso se apoya en predicciones anteriores, así que "
        "**los errores se acumulan**.\n\n"
        "Analogía: la directa es dibujar un tramo de camino mirando el mapa; la autoregresiva es caminar "
        "mirando solo tus propios pasos anteriores: un pequeño desvío al principio se agranda con cada paso.")
st.caption("Izquierda: directa (los p puntos de una vez). Derecha: autoregresiva (un punto a la vez; los errores se acumulan).")
ui.bloque_predicciones(ARR, CFG, "coseno", "cuaderno", "ventana_cos_cuaderno", tiempo, n_ctx_izq=W)

# ---------------------------------------------------------------------------
# 4. La corrección: fuga de datos
# ---------------------------------------------------------------------------
fuga = CU["fuga"]
st.markdown("## 4. Una corrección: la prueba no era independiente")
st.caption(f"En el cuaderno, la ventana de prueba k es idéntica a la de entrenamiento k+1 (comprobado con numpy, punto a punto).")
with st.expander("¿Por qué la prueba del cuaderno no era independiente?"):
    st.markdown(
        f"En el cuaderno, la ventana de **prueba k** se arma {P} puntos después de la de **entrenamiento k**, que es "
        f"justo donde empieza la de **entrenamiento k+1**. Resultado: son la misma ventana. Lo comprobé con numpy "
        f"comparando punto a punto:")
c1, c2, c3 = st.columns(3)
c1.metric("Entradas de prueba idénticas a una de entrenamiento",
          f"{fuga['entradas_identicas']} de {fuga['comparadas']}")
c2.metric("Horizontes idénticos", f"{fuga['horizontes_identicos']} de {fuga['comparadas']}")
c3.metric("Diferencia máxima", num(max(fuga["dif_max_entrada"], fuga["dif_max_horizonte"]), 1))
mostrar(ui.diagrama_fuga(W, P))
with st.expander("Analogía: estudiar con el examen en la hoja de estudio"):
    st.markdown(
        "<div class='nota'><b>Analogía.</b> Es como estudiar para un examen con las preguntas del examen "
        f"mezcladas en la hoja de estudio: sacar buena nota no demuestra que aprendiste. De las {fuga['ventanas_prueba']} "
        f"ventanas de prueba, {fuga['prueba_repetida_en_entrenamiento']} ya estaban, idénticas, en el entrenamiento "
        "(la que falta es la última, que no tiene «siguiente»). Esa prueba mide cuánto <i>recuerda</i> el modelo, "
        "no cuánto sabe <i>pronosticar</i>.</div>",
        unsafe_allow_html=True)

st.markdown("### La versión corregida")
t = CO["tramos"]
n_total = RES["puntos"]
with st.expander("¿Cómo es la partición corregida?"):
    st.markdown(
        "Se corta la serie en **tres tramos consecutivos**: primero el 70 % para entrenar, el 10 % siguiente para "
        "validar y el 20 % final para probar. Las ventanas se arman **dentro** de cada tramo, así que ninguna cruza "
        "de uno a otro. Además: (1) se **estandariza** la serie con la media y la desviación del entrenamiento "
        f"(media {num(CO['media'], 3)}, desviación {num(CO['desv'], 3)}), y (2) se usa **EarlyStopping** "
        f"(paciencia {CFG['paciencia']}, `restore_best_weights=True`), con un máximo de {CFG['epocas_max_corregida']} épocas.")
mostrar(ui.diagrama_cronologico(n_total, {k: tuple(v) for k, v in t.items()}))
st.caption(f"Ventanas: {CO['ventanas']['entrenamiento']} de entrenamiento, {CO['ventanas']['validacion']} de validación "
           f"y {CO['ventanas']['prueba']} de prueba. Las métricas están en las unidades originales de la señal, para "
           "poder compararlas con las del cuaderno.")

st.markdown("#### Lado a lado")
st.dataframe(ui.tabla_comparacion(RES), hide_index=True, width="stretch")
x1, x2 = st.columns(2, gap="large")
with x1:
    st.altair_chart(ui.grafico_comparacion(RES), width="stretch")
with x2:
    st.markdown("**Pérdida de validación (versión corregida)**")
    st.altair_chart(ui.curvas_validacion(CO), width="stretch")

rep = CO["prueba_repetida_en_entrenamiento"]
st.markdown(
    f"<div class='nota'><b>Lectura.</b> Con la partición corregida el mejor es <b>{mejor_co}</b> "
    f"(MSE {num(CO['modelos'][mejor_co]['mse_prueba'], 4)}); en la del cuaderno era <b>{mejor_cu}</b> "
    f"(MSE {num(CU['modelos'][mejor_cu]['mse_prueba'], 4)}). Los dos números no son del todo comparables: la "
    "prueba corregida es el último 20 % de la serie y la del cuaderno está repartida por toda ella.</div>",
    unsafe_allow_html=True)
with st.expander("Una trampa que queda: este coseno es perfectamente periódico"):
    st.markdown(
        f"Aun con la partición cronológica, {rep} de las {CO['ventanas']['prueba']} ventanas de prueba son idénticas a "
        "alguna de entrenamiento. No es fuga de la partición: este coseno es *perfectamente periódico* "
        "(se repite cada 2 500 puntos) y el futuro es, literalmente, una copia del pasado. Con una señal real, con "
        "ruido y tendencia, eso no pasa; por eso la página siguiente usa una serie más realista (y por eso, en el "
        "laboratorio de arriba, puedes agregarle ruido y tendencia a este mismo coseno).")

st.markdown("**Predicciones de la versión corregida**")
ui.bloque_predicciones(ARR, CFG, "coseno", "corregida", "ventana_cos_corregida", tiempo, n_ctx_izq=W)
