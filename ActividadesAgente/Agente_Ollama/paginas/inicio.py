"""
Página «Inicio» — presenta el proyecto completo: tres temas, una sola herramienta.
"""
import streamlit as st

st.markdown("<div class='hero'><div><h1>Atelier neuronal</h1>"
            "<p class='bajada'>Un solo curso, tres tipos de problema y <b>una misma herramienta</b>: "
            "las redes neuronales. Una red es una función con muchos números ajustables (los pesos). "
            "Entrenarla es ir moviendo esos números, poquito a poquito, hasta que el error baje.</p>"
            "</div></div>", unsafe_allow_html=True)

st.markdown("<div class='nota'><b>Qué las une.</b> En los tres temas se hace lo mismo: se muestran ejemplos "
            "a la red, se mide cuánto se equivoca con una <i>función de pérdida</i> y un optimizador (Adam) "
            "corrige los pesos. Lo que cambia es qué entra, qué sale y cómo se mide el error.</div>",
            unsafe_allow_html=True)

c1, c2, c3 = st.columns(3, gap="large")
with c1:
    with st.container(border=True):
        st.markdown("### 🔢 Clasificar")
        st.write("**MNIST:** ¿qué dígito es? Una red densa y una convolucional miran una imagen "
                 "escrita a mano. Puedes dibujar tu propio número.")
        st.markdown("- **Entrada:** imagen de 28 × 28 píxeles\n"
                    "- **Salida:** una categoría (0 a 9) con su probabilidad\n"
                    "- **Pérdida:** entropía cruzada")
        st.page_link("paginas/mnist.py", label="Ir a los dígitos", icon="🔢", width="stretch")
with c2:
    with st.container(border=True):
        st.markdown("### 📈 Ajustar una función")
        st.write("**Regresión:** la red aprende una recta, y luego un coseno o un seno, "
                 "a partir de puntos.")
        st.markdown("- **Entrada:** un número (x o el tiempo t)\n"
                    "- **Salida:** otro número (y)\n"
                    "- **Pérdida:** error cuadrático medio (MSE)")
        st.page_link("paginas/regresion_lineal.py", label="Regresión lineal", icon="📈", width="stretch")
        st.page_link("paginas/regresion_coseno.py", label="Coseno y seno", icon="〰️", width="stretch")
with c3:
    with st.container(border=True):
        st.markdown("### 🔮 Pronosticar")
        st.write("**Series de tiempo:** con los valores pasados, la red predice lo que viene. "
                 "Se comparan redes densas y recurrentes (SimpleRNN, LSTM, GRU).")
        st.markdown("- **Entrada:** una ventana de valores pasados\n"
                    "- **Salida:** los valores futuros\n"
                    "- **Pérdida:** MSE sobre el futuro")
        st.page_link("paginas/pronostico_coseno.py", label="Pronóstico del coseno", icon="🔮", width="stretch")
        st.page_link("paginas/series_tiempo.py", label="Serie compleja", icon="📉", width="stretch")

st.markdown("### Para terminar")
st.page_link("paginas/resumen.py", label="Resumen de todos los modelos en una tabla", icon="📋")
st.caption("Cada sección trae sus propios controles; en las páginas de regresión mover un control "
           "no entrena, hay que pulsar **Entrenar**.")
