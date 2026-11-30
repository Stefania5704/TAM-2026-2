"""
Página «Serie compleja» — tendencia + estacionalidad + ruido (cuaderno Parte4TAM, «Nueva Sección»).

Reproduce el cuaderno (40 000 puntos, ventanas w = 1000 y p = 200, DNN / SimpleRNN / LSTM / GRU),
explica por qué el MSE mínimo alcanzable es la varianza del ruido, muestra la fuga de datos del
cuaderno con su versión corregida y cierra comparando con la señal simple (el coseno).

Arriba hay un laboratorio EN VIVO (series_ui.laboratorio): generas la serie, quitas la tendencia y entrenas una DNN
en segundos. Todo lo demás se LEE de modelos/series/ (lo genera entrenar_series.py).
"""
import math

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import series_ui as ui
import visualizaciones as viz
from comun import exigir_series, miles, mostrar, num

RES_TODO, ARR = exigir_series("coseno", "compleja")
CFG, RES = RES_TODO["config"], RES_TODO["compleja"]
W, P = CFG["w"], CFG["p"]
CU, CO = RES["cuaderno"], RES["corregida"]
PISO = CFG["piso_ruido"]
Y, T = ARR["compleja_serie"], ARR["compleja_t"]


def tiempo(i):
    return f"Empieza en t = {num(i * 0.1, 1)}."


def _ratio(x):
    return f"{x:.1f}".replace(".", ",") + " ×"


mejor_cu = min(ui.NOMBRES, key=lambda n: CU["modelos"][n]["mse_prueba"])
mejor_co = min(ui.NOMBRES, key=lambda n: CO["modelos"][n]["mse_prueba"])

st.markdown(
    "<div class='hero'><div><h1>Una serie de tiempo más realista</h1>"
    "<p class='bajada'>Las series reales no son ondas perfectas: tienen una <b>tendencia</b> de fondo, "
    "ciclos de <b>estacionalidad</b> y un <b>ruido</b> impredecible. Aquí construimos una con 40 000 puntos "
    "y le pedimos a los mismos cuatro modelos (DNN, SimpleRNN, LSTM y GRU) que pronostiquen los 200 puntos "
    "siguientes a partir de 1 000.</p></div></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 1. La señal y sus tres componentes
# ---------------------------------------------------------------------------
st.markdown("## 1. La señal y sus tres componentes, y una DNN en vivo")
st.markdown("La serie es la **suma** de tres piezas: &nbsp; **y(t) = tendencia + estacionalidad + ruido**.")
ui.laboratorio("compleja")
with st.expander("¿Qué es cada componente? Explicación y analogías"):
    st.markdown("**Tendencia** (por defecto 0,0005 · t). Es la **dirección de fondo**: la serie sube despacio, de 0 a 2 "
                "en 4 000 instantes. Analogía: el nivel del mar que sube un poquito cada año mientras las olas van y vienen.")
    st.markdown("**Estacionalidad** (por defecto sen(2π·0,05·t) + 0,5·cos(2π·0,1·t)). Es el **patrón que se repite**: "
                "un ciclo cada 20 instantes (200 puntos) mezclado con otro más rápido, cada 10. Analogía: las "
                "estaciones del año. Es la parte que un modelo sí puede aprender.")
    st.markdown("**Ruido** (por defecto normal(0 ; 0,15), semilla 42). Son **sacudidas al azar**, distintas en cada "
                "instante e independientes entre sí. Analogía: el viento que mueve la veleta de un lado a otro: no hay "
                "forma de saber hacia dónde irá en el próximo segundo.")
    st.caption("Los gráficos de tendencia, estacionalidad y ruido del laboratorio muestran un tramo (estacionalidad y "
               "ruido) para que se vea el detalle.")

# ---------------------------------------------------------------------------
# 2. El ventaneo
# ---------------------------------------------------------------------------
st.markdown("## 2. El ventaneo: qué ve el modelo y qué debe predecir")
st.caption(f"El modelo recibe w = {miles(W)} puntos seguidos y debe predecir los p = {P} puntos siguientes "
           f"(valores por defecto; en el laboratorio puedes cambiarlos). Salen {CU['ventanas']['entrenamiento']} "
           f"ejemplos de entrenamiento y {CU['ventanas']['prueba']} de prueba con el ventaneo del cuaderno.")
with st.expander("¿Qué ve el modelo y qué debe predecir? Explicación"):
    st.markdown(
        f"El modelo no recibe la serie entera. Recibe una **ventana de entrada** de **w = {miles(W)} puntos** seguidos "
        f"y debe predecir el **horizonte** de los **p = {P} puntos** que vienen después. Para armar el siguiente "
        f"ejemplo se desplaza la ventana p puntos. Con los 40 000 puntos salen "
        f"{CU['ventanas']['entrenamiento']} ejemplos de entrenamiento y {CU['ventanas']['prueba']} de prueba "
        "(con el ventaneo del cuaderno).")
mostrar(ui.diagrama_ventaneo(Y, 12000, W, P))
with st.expander("Analogía: el pulso del paciente"):
    st.markdown("<div class='nota'><b>Analogía.</b> Es como mirar el pulso de un paciente durante los últimos "
                f"{miles(W)} latidos para anticipar los próximos {P}. Una ventana más larga da más contexto pero "
                "cuesta más de procesar; un horizonte más largo es más difícil de acertar.</div>",
                unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 3. Resultados de la versión del cuaderno
# ---------------------------------------------------------------------------
st.markdown("## 3. Los cuatro modelos del cuaderno")
st.markdown("Misma arquitectura que en el cuaderno: **DNN** (Dense 64 ReLU → Dense 64 ReLU → Dense 200), y "
            "**SimpleRNN(32)**, **LSTM(32)** y **GRU(32)**, cada una con una capa Dense(200) de salida. "
            f"Adam, MSE, métrica MAE, {CFG['epocas']} épocas, lotes de {CFG['lote']}.")
st.dataframe(ui.tabla_resultados(CU, piso=PISO), hide_index=True, width="stretch")
st.caption("La última columna dice cuántas veces el MSE de cada modelo supera al piso del ruido (sección 4).")
x1, x2 = st.columns(2, gap="large")
with x1:
    st.markdown("**Pérdida de validación por época** (la línea punteada es el piso del ruido)")
    st.altair_chart(ui.curvas_validacion(CU, piso=PISO), width="stretch")
with x2:
    st.markdown("**MSE en prueba contra el piso del ruido**")
    st.altair_chart(ui.grafico_piso(CU, PISO), width="stretch")

st.markdown("### Predicción directa y autoregresiva")
with st.expander("¿Qué diferencia hay entre predicción directa y autoregresiva?"):
    st.markdown(
        f"- **Directa (izquierda):** de una vez, los {P} puntos siguientes. Se muestran solo los últimos 100 puntos "
        "de la ventana de entrada para que se vea el detalle.\n"
        "- **Autoregresiva (derecha):** un punto a la vez; cada predicción se agrega a la ventana y se vuelve a "
        "predecir. Se dibuja también la realidad, para ver cómo se separa la predicción a medida que el error se acumula.")
st.caption("Izquierda: directa (los p puntos de una vez). Derecha: autoregresiva (un punto a la vez; el error se acumula).")
ui.bloque_predicciones(ARR, CFG, "compleja", "cuaderno", "ventana_ts_cuaderno", tiempo, n_ctx_izq=100)

# ---------------------------------------------------------------------------
# 4. El piso del ruido
# ---------------------------------------------------------------------------
st.markdown("## 4. ¿Qué tan bajo puede llegar el error? El piso del ruido")
st.markdown("El ruido se sortea al azar en cada punto: **ningún modelo puede predecirlo**. El **mejor MSE posible es la varianza del ruido**:")
with st.expander("¿Por qué el error no puede bajar de σ²? Explicación"):
    st.markdown(
        "El ruido se sortea al azar en cada punto: **ningún modelo puede predecirlo**, por bueno que sea. "
        "Aunque un modelo aprendiera a la perfección la tendencia y la estacionalidad, el valor real seguiría "
        "desviándose de su predicción por el ruido, en promedio 0,15 hacia cada lado. El MSE promedia esas "
        "desviaciones al cuadrado, así que el **mejor MSE posible es la varianza del ruido**:")
st.latex(r"\mathrm{MSE}_{\min} = \sigma^2_{\text{ruido}} = 0{,}15^2 = 0{,}0225")
with st.expander("Analogía: el temblor de pulso del arquero"):
    st.markdown("<div class='nota'><b>Analogía.</b> Es el temblor de pulso de un arquero perfecto: sabe exactamente "
                "dónde apuntar, pero la flecha siempre cae un poquito corrida. Ese corrimiento no es culpa de "
                "su técnica y no se puede entrenar para quitarlo.</div>", unsafe_allow_html=True)
filas_piso = []
for n in ui.NOMBRES:
    for clave, nom in (("cuaderno", "cuaderno"), ("corregida", "corregida")):
        v = RES[clave]["modelos"][n]["mse_prueba"]
        filas_piso.append({"Modelo": n, "Versión": nom, "MSE en prueba": num(v, 4),
                           "Piso del ruido": num(PISO, 4), "Veces el piso": _ratio(v / PISO),
                           "Parte del error que sí era evitable": num(max(v - PISO, 0), 4)})
st.dataframe(pd.DataFrame(filas_piso), hide_index=True, width="stretch")
st.caption("«Evitable» = MSE − piso: lo que podría mejorar un modelo ideal. Un modelo no puede bajar del piso "
           "con datos que no ha visto; si lo hiciera, estaría memorizando el ruido.")

# ---------------------------------------------------------------------------
# 5. Por qué gana la DNN
# ---------------------------------------------------------------------------
st.markdown("## 5. ¿Por qué aquí la DNN les gana a las recurrentes?")
n_tr = CU["ventanas"]["entrenamiento"]
lotes = math.ceil(n_tr / CFG["lote"])
actualizaciones = lotes * CFG["epocas"]
mc = CU["modelos"]
st.markdown(
    f"En la versión del cuaderno la DNN logra un MSE de {num(mc['DNN']['mse_prueba'], 3)}, y las recurrentes entre "
    f"{num(min(mc[n]['mse_prueba'] for n in ui.NOMBRES[1:]), 3)} y {num(max(mc[n]['mse_prueba'] for n in ui.NOMBRES[1:]), 3)}: "
    "lo contrario de lo que suele decirse («las recurrentes son para series de tiempo»).")
with st.expander("¿Por qué ocurre? Cuatro razones (y qué pasa con la versión corregida)"):
    st.markdown(
        f"En la versión del cuaderno la DNN logra un MSE de {num(mc['DNN']['mse_prueba'], 3)}, y las recurrentes entre "
        f"{num(min(mc[n]['mse_prueba'] for n in ui.NOMBRES[1:]), 3)} y {num(max(mc[n]['mse_prueba'] for n in ui.NOMBRES[1:]), 3)}. "
        "Es lo contrario de lo que suele decirse («las recurrentes son para series de tiempo»), y tiene explicación:")
    st.markdown(
        f"1. **Secuencias de {miles(W)} pasos.** Una red recurrente lee la ventana punto por punto y, para aprender, "
        f"la señal de error tiene que viajar {miles(W)} pasos hacia atrás. En ese viaje se va apagando (gradientes que "
        f"se desvanecen) o se dispara. LSTM y GRU lo manejan mejor que SimpleRNN, pero {miles(W)} pasos siguen siendo "
        "muchos. La DNN, en cambio, ve todos los puntos a la vez: no hay nada que recordar.\n"
        f"2. **Pocas épocas.** Con {n_tr} ejemplos y lotes de {CFG['lote']} hay {lotes} lotes por época, es decir solo "
        f"**{actualizaciones} actualizaciones de pesos** en {CFG['epocas']} épocas. A una red con memoria y puertas "
        "le hace falta mucho más entrenamiento que a una capa densa simple para ordenar sus 32 «casillas».\n"
        "3. **Datos sin estandarizar.** La serie no está centrada: arranca cerca de 0 pero la tendencia la lleva "
        "hasta valores cercanos a 3,5. Las recurrentes usan tanh, que se «satura» (se aplana) con valores grandes y "
        "aprende peor; la DNN con ReLU lo tolera mejor. Estandarizar centra la serie en 0 y le da escala 1.\n"
        "4. **Hay poco que recordar.** El patrón es suave y se repite cada 200 puntos: con ver la ventana completa "
        "la DNN ya tiene lo necesario. La memoria sofisticada de LSTM/GRU se luce cuando hay dependencias largas "
        "y complicadas, y aquí no las hay.")
    cm = CO["modelos"]
    _rec = [cm[n]["mse_prueba"] for n in ui.NOMBRES[1:]]
    st.markdown(
        f"**¿Y con la versión corregida?** Estandarizada y con hasta {CFG['epocas_max_corregida']} épocas y EarlyStopping, "
        + (f"la DNN sigue ganando ({num(cm['DNN']['mse_prueba'], 3)} contra {num(min(_rec), 3)}–{num(max(_rec), 3)} de las "
           "recurrentes): estandarizar y entrenar con paro temprano <b>no</b> cerró la brecha por sí solo. "
           if mejor_co == "DNN" else
           f"el mejor pasa a ser {mejor_co}. ")
        + "Ojo: esa prueba trae además el problema de la tendencia (secciones 1 y 6), así que no aísla bien el efecto de cada ajuste.",
        unsafe_allow_html=True)
st.markdown("<div class='nota'><b>Moraleja.</b> No existe «el mejor modelo»: depende de los datos, del largo de la "
            "ventana, del tiempo de entrenamiento y del preprocesamiento. Una DNN sencilla y bien alimentada "
            "puede ganarle a una arquitectura más famosa. Por eso se comparan, no se asume.</div>",
            unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 6. Fuga de datos y versión corregida
# ---------------------------------------------------------------------------
fuga = CU["fuga"]
st.markdown("## 6. Una corrección: la prueba del cuaderno no es independiente")
st.caption("En el cuaderno, la ventana de prueba k es idéntica a la de entrenamiento k+1 (comprobado con numpy, punto a punto).")
with st.expander("¿Por qué la prueba del cuaderno no es independiente?"):
    st.markdown(
        f"En el cuaderno, la ventana de **prueba k** empieza {P} puntos después de la de **entrenamiento k**, que es "
        "justo donde empieza la de **entrenamiento k+1**: las dos se desplazan p puntos. Comparé las ventanas "
        "con numpy, punto a punto:")
c1, c2, c3 = st.columns(3)
c1.metric("Entradas de prueba idénticas a una de entrenamiento", f"{fuga['entradas_identicas']} de {fuga['comparadas']}")
c2.metric("Horizontes idénticos", f"{fuga['horizontes_identicos']} de {fuga['comparadas']}")
c3.metric("Diferencia máxima", num(max(fuga["dif_max_entrada"], fuga["dif_max_horizonte"]), 1))
mostrar(ui.diagrama_fuga(W, P))
with st.expander("Qué significa y analogía del examen"):
    st.markdown(
        "<div class='nota'><b>Qué significa.</b> No son «casi iguales»: son <i>exactamente</i> iguales. De las "
        f"{fuga['ventanas_prueba']} ventanas de prueba, {fuga['prueba_repetida_en_entrenamiento']} están completas "
        "(entrada y respuesta) en el conjunto de entrenamiento. La «validación» del cuaderno es esa misma prueba, así "
        "que además las curvas de validación mienten. <br><br><b>Analogía.</b> Es dejar que el estudiante vea el "
        "examen mientras estudia: la nota sube, pero no mide si aprendió a resolver problemas nuevos. Con ruido "
        "esto es más grave: una red puede <i>memorizar</i> el ruido de esas ventanas y parecer mejor de lo que es."
        "</div>", unsafe_allow_html=True)

st.markdown("### La versión corregida")
with st.expander("¿Qué cambia en la versión corregida? Tres ajustes"):
    st.markdown(
        "1. **Partición cronológica:** el primer 70 % de la serie para entrenar, el siguiente 10 % para validar y el "
        "último 20 % para probar. Las ventanas se arman *dentro* de cada tramo, de modo que ninguna cruza de uno a "
        "otro: el modelo se prueba con un futuro que no ha visto. Es lo que pasa en la vida real: se entrena con el "
        "pasado y se pronostica lo que viene.\n"
        f"2. **Estandarización con el entrenamiento:** a toda la serie se le resta la media del entrenamiento "
        f"({num(CO['media'], 3)}) y se divide por su desviación ({num(CO['desv'], 3)}). Se usan solo datos del "
        "entrenamiento para no «filtrar» información del futuro. Las métricas se devuelven a las unidades originales.\n"
        f"3. **EarlyStopping:** se detiene el entrenamiento cuando la validación no mejora en {CFG['paciencia']} épocas "
        f"seguidas y se restauran los mejores pesos (`restore_best_weights=True`), con un máximo de "
        f"{CFG['epocas_max_corregida']} épocas.")
mostrar(ui.diagrama_cronologico(RES["puntos"], {k: tuple(v) for k, v in CO["tramos"].items()}))
st.caption(f"Ventanas: {CO['ventanas']['entrenamiento']} de entrenamiento, {CO['ventanas']['validacion']} de validación "
           f"y {CO['ventanas']['prueba']} de prueba. Repetidas entre prueba y entrenamiento: "
           f"{CO['prueba_repetida_en_entrenamiento']} (en el cuaderno: {fuga['prueba_repetida_en_entrenamiento']}).")

st.markdown("#### Lado a lado: cuaderno contra corregida")
st.dataframe(ui.tabla_comparacion(RES, piso=PISO), hide_index=True, width="stretch")
y1, y2 = st.columns(2, gap="large")
with y1:
    st.markdown("**MSE en prueba** (línea punteada: piso del ruido)")
    st.altair_chart(ui.grafico_comparacion(RES, piso=PISO), width="stretch")
with y2:
    st.markdown("**Pérdida de validación, versión corregida**")
    st.altair_chart(ui.curvas_validacion(CO, piso=PISO), width="stretch")
tr_fin = CO["tramos"]["entrenamiento"][1]
pr_ini = CO["tramos"]["prueba"][0]
real_co = np.stack([Y[i + W:i + W + P] for i in ARR["compleja_corregida_ini_te"]])
filas_sesgo = []
for n in ui.NOMBRES:
    e = ARR[f"compleja_corregida_{n}_directa"] - real_co
    filas_sesgo.append({"Modelo": n, "MSE": num(float(np.mean(e ** 2)), 3),
                        "Sesgo (error medio)": num(float(e.mean()), 3),
                        "Parte del MSE que es sesgo": f"{float(e.mean()) ** 2 / float(np.mean(e ** 2)) * 100:.0f} %",
                        "MSE sin el sesgo": num(float(e.var()), 3)})
st.markdown("#### ¿Por qué la versión corregida sale peor?")
st.caption("La prueba corregida es honesta y trae una dificultad real: la tendencia. Casi todo el error es sesgo (los modelos predicen por debajo de la realidad).")
with st.expander("¿Por qué el error de la corregida es mayor? Explicación"):
    st.markdown(
        f"A primera vista es raro: el error de la versión corregida es mayor que el del cuaderno. No es que la "
        f"corrección empeore los modelos: es que **la prueba del cuaderno estaba contaminada** y la corregida es "
        f"una prueba honesta. Y esa prueba trae una dificultad real: la **tendencia**. En el entrenamiento la serie "
        f"vale en promedio {num(float(Y[:tr_fin].mean()), 2)}; en el tramo de prueba, {num(float(Y[pr_ini:].mean()), 2)}. "
        "Los modelos nunca vieron esos niveles, y casi todo su error es un **sesgo** (predicen por debajo de la realidad):")
st.dataframe(pd.DataFrame(filas_sesgo), hide_index=True, width="stretch")
st.markdown("<div class='nota'><b>Lectura.</b> Quitando el sesgo, el MSE de los cuatro modelos baja mucho: la "
            "estacionalidad sí la captan. Lo que no logran es «subir de nivel» con la tendencia. Para series con "
            "tendencia se suele <i>quitar la tendencia</i> antes de modelar: <b>en el laboratorio de la sección 1 "
            "puedes probarlo</b> (interruptor «Quitar la tendencia antes de modelar»).</div>",
            unsafe_allow_html=True)
with st.expander("Analogía: el nivel del mar"):
    st.markdown("Aprendiste a predecir las olas mirando un mar que estaba a 0,7 m; cuando el nivel del mar sube a "
                "1,8 m, tus olas siguen bien dibujadas pero todas quedan más abajo de lo real. Restarle al mar su "
                "nivel de fondo (la tendencia) antes de aprender las olas, y sumárselo al final, arregla justo eso.")
st.markdown("**Predicciones de la versión corregida** (ventanas del último 20 % de la serie)")
ui.bloque_predicciones(ARR, CFG, "compleja", "corregida", "ventana_ts_corregida", tiempo, n_ctx_izq=100)

# ---------------------------------------------------------------------------
# 7. Simple contra compleja
# ---------------------------------------------------------------------------
st.markdown("## 7. Señal simple contra señal compleja")
st.markdown("Los mismos cuatro modelos, con la misma arquitectura, en el coseno de la página anterior y en esta serie.")
version = st.radio("Versión", ["cuaderno", "corregida"], horizontal=True, key="cmp_version",
                   format_func=lambda v: ui.VERSIONES[v])
cos, comp = RES_TODO["coseno"][version]["modelos"], RES[version]["modelos"]
filas = []
for n in ui.NOMBRES:
    filas.append({"Modelo": n, "MSE coseno": num(cos[n]["mse_prueba"], 4), "MSE compleja": num(comp[n]["mse_prueba"], 4),
                  "Cuánto empeora": _ratio(comp[n]["mse_prueba"] / cos[n]["mse_prueba"]),
                  "MAE coseno": num(cos[n]["mae_prueba"], 4), "MAE compleja": num(comp[n]["mae_prueba"], 4)})
z1, z2 = st.columns([1.15, 1], gap="large")
with z1:
    st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch")
with z2:
    st.altair_chart(ui.grafico_senales(RES_TODO, version), width="stretch")
orden_cos = sorted(ui.NOMBRES, key=lambda n: cos[n]["mse_prueba"])
orden_comp = sorted(ui.NOMBRES, key=lambda n: comp[n]["mse_prueba"])
st.markdown(
    f"<div class='nota'><b>Lectura.</b> Orden de mejor a peor en el coseno: <b>{' < '.join(orden_cos)}</b>. "
    f"En la serie compleja: <b>{' < '.join(orden_comp)}</b>. "
    f"El error de {orden_comp[0]} pasa de {num(cos[orden_comp[0]]['mse_prueba'], 4)} a "
    f"{num(comp[orden_comp[0]]['mse_prueba'], 4)}. Parte del aumento es inevitable: la serie compleja trae un "
    f"piso de ruido de {num(PISO, 4)} que el coseno limpio no tiene. El resto es lo que cuesta aprender "
    "una señal con tendencia, dos ciclos mezclados y ruido en lugar de una onda pura.</div>",
    unsafe_allow_html=True)
