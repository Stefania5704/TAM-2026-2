"""
Página «Asistente de circuitos» — proyecto final: preguntas sobre circuitos con dos libros y una IA local.

Toda la lógica vive en asistente_circuitos/asistente.py (sin Streamlit). Esta página solo la dibuja:
cargar libros, preparar índices (solo al pulsar el botón), elegir el modelo de Ollama y chatear.
"""
import dataclasses
import os

import pandas as pd
import streamlit as st

from asistente_circuitos import asistente as A
from comun import miles, num

ss = st.session_state
ss.setdefault("asc_libros", {})        # clave ("teoria"/"problemas") -> Libro indexado
ss.setdefault("asc_historial", [])     # mensajes del chat (sobreviven a los reruns)

NOMBRES_ETAPA = {"filtro": "🧭 Filtro temático", "busqueda": "🔎 Buscando pasajes…",
                 "espera": "⏳ Esperando a Ollama…", "generacion": "✍️ Generando la respuesta"}
PREGUNTAS_PRUEBA = [
    ("Tensión", "qué es tensión"),
    ("Thévenin", "Calcula el equivalente de Thévenin visto desde R2 de un divisor con Vs = 12 V, "
                 "R1 = 4 kΩ y R2 = 8 kΩ"),
    ("Fuera de tema", "¿cuál es la capital de Francia?"),
]


# ===========================================================================
# Ayudas (nada pesado se ejecuta al importar)
# ===========================================================================
@st.cache_data(ttl=5, show_spinner=False)
def estado_ollama():
    """Consulta a Ollama (se repite cada 5 s como máximo). Devuelve un diccionario simple."""
    if not A.ollama_disponible():
        return {"activo": False, "modelos": [], "embeddings": False}
    try:
        return {"activo": True, "modelos": A.listar_modelos(), "embeddings": A.embeddings_instalado()}
    except A.OllamaNoDisponible:
        return {"activo": False, "modelos": [], "embeddings": False}


@st.cache_data(show_spinner="Revisando el PDF…", max_entries=16)
def diagnostico(ruta, fecha_modificacion):
    """Páginas, páginas escaneadas y hash del PDF (la fecha solo invalida la caché si el archivo cambia)."""
    return A.diagnosticar_pdf(ruta)


def avisar_ollama(error):
    """Aviso amable (sin traceback) con los comandos que arreglan el problema."""
    st.warning(error.mensaje + " Prueba en una terminal:", icon="⚠️")
    for comando in error.comandos:
        st.code(comando, language="bash")


def duracion(segundos):
    if segundos < 90:
        return f"{segundos:.0f} s"
    return f"{segundos / 60:.0f} min"


def resumen_libro(libro):
    s = libro.stats
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Páginas", miles(s["paginas"]))
    c2.metric("Capítulos detectados", miles(s["capitulos"]))
    c3.metric("Pasajes", miles(s["pasajes"]))
    c4.metric("Páginas con OCR", miles(s["paginas_ocr"]))
    st.caption(("✅ Índice ya existente: se reutilizó sin recalcular." if libro.desde_cache
                else "🆕 Índice recién creado.") + f"  Archivo: {libro.nombre_pdf}")


def mostrar_detalle(r):
    """Debajo de cada respuesta: pasajes, qué decidió cada filtro, citas y fuentes."""
    f1, f2 = r["filtro1"], r["filtro2"]
    if r.get("calculo"):
        with st.container(border=True):
            st.markdown("**🧮 Cálculo verificado en Python**")
            c = r["calculo"]
            st.write(c["resumen"])
            st.caption(c["interpretacion"] + " Lectura alternativa (R2 retirada como carga): "
                       f"Vth = {num(c['alternativa']['Vth'], 2)} V, Rth = {num(c['alternativa']['Rth'] / 1000, 3)} kΩ. "
                       "Este resultado se le entregó a la IA dentro del prompt para que explique el procedimiento.")
    with st.expander("Pasajes recuperados"):
        if r["pasajes"]:
            tabla = pd.DataFrame([{
                "Libro": p["libro"], "Capítulo": p["capitulo"], "Pasaje": p["pasaje"], "Página": p["pagina"],
                "Problema": p.get("problema"),
                "Habilidad": p["skill"], "Similitud": round(p["score"], 3)} for p in r["pasajes"]])
            st.dataframe(tabla, hide_index=True, width="stretch", alt="Pasajes recuperados de los libros")
            for p in r["pasajes"]:
                st.markdown(f"**{p['etiqueta']}**")
                st.caption(p["texto"][:500] + ("…" if len(p["texto"]) > 500 else ""))
        elif f2:
            st.write(f"Ningún pasaje llegó a la similitud mínima ({num(f2['umbral'], 2)}). "
                     f"La mejor fue {num(f2['mejor_puntuacion'], 2)}.")
        else:
            st.write("No se buscó en los libros porque la pregunta no es de circuitos.")
    with st.expander("Qué decidió cada filtro"):
        sim = f" (similitud con circuitos: {num(f1['similitud'], 2)})" if f1["similitud"] is not None else ""
        st.markdown(f"**Filtro 1 · temático:** {'✅ pasa' if f1['aceptada'] else '⛔ rechaza'} — {f1['motivo']}{sim}")
        if f1["nota"]:
            st.caption(f1["nota"])
        if f2:
            st.markdown("**Filtro 2 · selección:** libros usados → "
                        + " y ".join(A.NOMBRES_LIBRO[k] for k in f2["libros"]) + f" — {f2['motivo']}")
            if f2["similitud_descripcion"]:
                st.caption("Similitud pregunta/descripción: " + ", ".join(
                    f"{k} {num(v, 2)}" for k, v in f2["similitud_descripcion"].items()))
            if r["falta_respaldo"]:
                st.caption("Sin respaldo suficiente en los libros: la IA fue avisada y no debe citar.")
        for n in r["notas"]:
            st.caption(n)
    if r["llm_llamado"]:
        with st.expander("Citas verificadas y fuentes"):
            ok, mal = r["citas"]["verificadas"], r["citas"]["eliminadas"]
            st.write(f"Citas verificadas: **{len(ok)}** · marcadas como no verificadas: **{len(mal)}**")
            if mal:
                st.caption("No coinciden con ningún pasaje recuperado: " + "; ".join(mal))
            if r.get("fuentes_agregadas"):
                st.caption("El modelo no citó nada verificable: la lista «Fuentes consultadas» de la respuesta se armó "
                           "con los pasajes recuperados (no con texto del modelo).")
            if r["fuentes"]:
                st.markdown("**Pasajes recuperados (fuentes)**\n" + "\n".join(f"- {f}" for f in r["fuentes"]))
            else:
                st.caption("Sin fuentes: la respuesta no tiene respaldo en los libros.")
    if r["tiempos"]:
        st.caption("Tiempos: " + " · ".join(f"{k} {num(v, 1)} s" for k, v in r["tiempos"].items()))


# ===========================================================================
# 1. Título, analogía y las tres capas
# ===========================================================================
st.title("Asistente de circuitos")
st.markdown(
    "<div class='bajada'>Un estudiante con <b>dos libros</b> y un <b>tutor</b>. Tú preguntas; el estudiante "
    "decide si la pregunta es de circuitos, busca las páginas útiles en el libro correcto y se las pasa al "
    "tutor (una IA que corre en tu propio computador) para que te lo explique con sus palabras.</div>",
    unsafe_allow_html=True)

st.graphviz_chart("""
digraph G {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fontname="Manrope", fontsize=12, color="#E9D6E2", margin="0.18,0.1"];
  edge [color="#B03A78"];
  P [label="Tu pregunta", fillcolor="#F3D3E0"];
  F1 [label="Capa 1\\nFiltro temático\\n¿es de circuitos?", fillcolor="#fbeef4"];
  F2 [label="Capa 2\\nSelección y búsqueda\\n¿qué libro? ¿qué pasajes?", fillcolor="#fbeef4"];
  IA [label="Capa 3\\nIA local (Ollama)\\nredacta y cita", fillcolor="#dfeee8"];
  X [label="«No tengo datos\\nde esa información»", fillcolor="#ffffff", fontcolor="#7b6280"];
  P -> F1 -> F2 -> IA;
  F1 -> X [style=dashed, label=" no", fontname="Manrope", fontsize=10];
}
""", width="stretch")

c1, c2, c3 = st.columns(3, gap="large")
with c1:
    with st.container(border=True):
        st.markdown("### 1 · Filtro temático")
        st.write("Como el portero de una biblioteca de circuitos: mira si la pregunta usa palabras del tema "
                 "(tensión, Ohm, Thévenin, 4 kΩ…) y mide qué tan parecida es a frases de circuitos. "
                 "Si no es del tema, responde «No tengo datos de esa información» y la IA ni se entera.")
with c2:
    with st.container(border=True):
        st.markdown("### 2 · Selección y búsqueda")
        st.write("Decide si buscar en el libro de **teoría**, en el de **problemas** o en los dos "
                 "(según lo que pides: «qué es…» o «calcula…»). Luego marca hasta 4 pasajes, "
                 "como poner post-its en las páginas correctas.")
with c3:
    with st.container(border=True):
        st.markdown("### 3 · Respuesta con IA")
        st.write("El tutor lee tu pregunta y los pasajes marcados, y redacta la respuesta en español. "
                 "Solo puede citar capítulo, pasaje y página de lo que le dimos; las citas inventadas se marcan.")

st.markdown(
    "<div class='nota'><b>Qué es un «pasaje».</b> Un libro entero no cabe en la memoria de un modelo pequeño, "
    "así que se parte en trozos de unos 1 000 caracteres. Cada trozo se convierte en una lista de números "
    "(su <i>embedding</i>), como unas coordenadas del significado: dos trozos que hablan de lo mismo quedan "
    "cerca. Buscar es medir qué trozos quedan más cerca de tu pregunta.</div>", unsafe_allow_html=True)

# ===========================================================================
# 2. Los dos libros
# ===========================================================================
st.header("Tus libros")
with st.container(border=True):
    st.markdown("**Libros recomendados** (usa copias legales): "
                "**Teoría:** *Fundamentos de circuitos eléctricos* de Alexander y Sadiku, o *Análisis de circuitos "
                "en ingeniería* de Hayt, Kemmerly y Durbin. "
                "**Problemas:** *Circuitos eléctricos* de la serie Schaum (Nahvi y Edminister).")
    st.caption("Por defecto se usa «Fundamentos de circuitos eléctricos» (Alexander-Sadiku) si está en Descargas; "
               "«LibroCircuitos.pdf» sigue disponible en la lista.")
    st.caption("Las páginas que cita el asistente son las del PDF (la primera hoja es la página 1); "
               "pueden diferir del número impreso en el libro.")

LIBROS = [("teoria", "LIBRO 1 — TEORÍA", A.DESCRIPCION_TEORIA),
          ("problemas", "LIBRO 2 — PROBLEMAS RESUELTOS", A.DESCRIPCION_PROBLEMAS)]
descargas = A.pdfs_en_descargas()
rutas, diagnosticos = {}, {}
columnas = st.columns(2, gap="large")
for (clave, titulo, descripcion), col in zip(LIBROS, columnas):
    with col:
        with st.container(border=True):
            st.subheader(titulo)
            subido = st.file_uploader("Sube el PDF", type="pdf", key=f"asc_subir_{clave}")
            nombres = ["(ninguno)"] + list(descargas)
            predeterminado = A.pdf_por_defecto(clave, descargas)       # teoría: Fundamentos de circuitos eléctricos
            opcion = st.selectbox("…o usa un PDF de la carpeta Descargas", nombres,
                                  index=nombres.index(predeterminado) if predeterminado else 0,
                                  key=f"asc_disco_{clave}")
            st.text_area("Descripción del libro (editable; el filtro 2 la usa para decidir dónde buscar)",
                         value=descripcion, height=130, key=f"asc_desc_{clave}")
            ruta = None
            if subido is not None:
                ruta = A.guardar_subido(subido.name, subido.getvalue())
            elif opcion != "(ninguno)":
                ruta = descargas[opcion]
            if ruta:
                rutas[clave] = ruta
                d = diagnostico(ruta, os.path.getmtime(ruta))
                diagnosticos[clave] = d
                if d["indice_existe"] and A.existe_indice(d["hash"]):
                    st.caption(f"✅ {d['paginas']} páginas · índice ya existente (no hace falta preparar de nuevo).")
                elif d["paginas_ocr"]:
                    st.caption(f"📄 {d['paginas']} páginas · {d['paginas_ocr']} sin texto (escaneadas): se leerán con OCR"
                               f" (≈ {duracion(d['segundos_ocr'])} con 4 procesos; solo la primera vez).")
                else:
                    st.caption(f"📄 {d['paginas']} páginas con texto extraíble: no hace falta OCR.")

# Reutilizar índices que ya existen y olvidar los de PDFs que ya no están elegidos
for clave in [k for k in ss.asc_libros if k not in rutas]:
    del ss.asc_libros[clave]
for clave, d in diagnosticos.items():
    actual = ss.asc_libros.get(clave)
    if (actual is None or actual.hash != d["hash"]) and A.existe_indice(d["hash"]):
        ss.asc_libros[clave] = A.cargar_indice(d["hash"], clave)
    elif actual is not None and actual.hash != d["hash"]:
        del ss.asc_libros[clave]

# ===========================================================================
# 3. Modelo de IA (Ollama)
# ===========================================================================
st.header("Modelo de IA")
estado = estado_ollama()
modelo = None
if not estado["activo"]:
    st.warning("Ollama no está encendido (la IA corre en tu computador, no en internet). "
               "Enciéndelo en una terminal y pulsa «Volver a comprobar»:", icon="⚠️")
    st.code("ollama serve\n# o bien:\nsudo systemctl start ollama", language="bash")
else:
    if not estado["embeddings"]:
        st.warning(f"Falta el modelo que convierte texto en números ({A.MODELO_EMBED}):", icon="⚠️")
        st.code(f"ollama pull {A.MODELO_EMBED}", language="bash")
    if not estado["modelos"]:
        st.warning("No hay ningún modelo de chat instalado. Descarga uno (el primero es más preciso, "
                   "el segundo más liviano):", icon="⚠️")
        st.code("ollama pull qwen2.5:1.5b\nollama pull llama3.2:1b", language="bash")
    else:
        por_defecto = A.modelo_por_defecto(estado["modelos"])
        modelo = st.selectbox("Modelo de chat", estado["modelos"],
                              index=estado["modelos"].index(por_defecto), key="asc_modelo")
if st.button("Volver a comprobar Ollama", key="asc_recomprobar"):
    estado_ollama.clear()
    st.rerun()
with st.expander("Ajustes avanzados"):
    umbral = st.slider("Similitud mínima para que un pasaje respalde la respuesta", 0.20, 0.90,
                       A.UMBRAL_RESPALDO, 0.01, key="asc_umbral",
                       help="Más alto = más exigente: la IA recibirá menos pasajes (o ninguno) y avisará que no hay respaldo.")
    hilos = st.slider("Páginas de OCR en paralelo", 1, 4, 4, key="asc_hilos")

# ===========================================================================
# 4. Preparar índices (solo al pulsar el botón)
# ===========================================================================
st.header("Índices")
st.caption("Preparar un libro lo parte en pasajes y calcula sus embeddings. Se hace una sola vez por PDF: "
           "el resultado se guarda en disco y, si el PDF no cambia, se reutiliza.")
FASES = {"texto": "Leyendo el texto", "ocr": "OCR de páginas escaneadas", "embeddings": "Calculando embeddings"}
if st.button("Preparar índices", type="primary", key="asc_preparar", disabled=not rutas):
    for clave, titulo, _ in LIBROS:
        if clave not in rutas:
            continue
        with st.status(f"Preparando {A.NOMBRES_LIBRO[clave]}…", expanded=True) as paso:
            barra = st.progress(0.0, text="Empezando…")

            def avance(fase, hecho, total, mensaje="", barra=barra):
                barra.progress(min(1.0, hecho / max(total, 1)), text=f"{FASES.get(fase, fase)}: {hecho}/{total}")

            try:
                ss.asc_libros[clave] = A.indexar_libro(rutas[clave], clave, avance, hilos=hilos)
                paso.update(label=f"{A.NOMBRES_LIBRO[clave]} listo", state="complete", expanded=False)
            except A.OllamaNoDisponible as e:
                paso.update(label=f"No se pudo preparar {A.NOMBRES_LIBRO[clave]}", state="error")
                avisar_ollama(e)
            except A.OCRNoDisponible as e:
                paso.update(label=f"Falta el OCR para {A.NOMBRES_LIBRO[clave]}", state="error")
                st.warning(str(e), icon="⚠️")
            except ValueError as e:
                paso.update(label=str(e), state="error")

for clave, titulo, _ in LIBROS:
    if clave in ss.asc_libros:
        st.markdown(f"**{titulo}**")
        resumen_libro(ss.asc_libros[clave])
if not ss.asc_libros:
    st.info("Elige al menos un PDF y pulsa «Preparar índices» para poder preguntar.")

# ===========================================================================
# 5. Chat
# ===========================================================================
st.header("Pregunta")
st.caption("Pruebas rápidas:")
cols = st.columns(len(PREGUNTAS_PRUEBA))
for (rotulo, texto), col in zip(PREGUNTAS_PRUEBA, cols):
    if col.button(f"«{rotulo}»", key=f"asc_prueba_{rotulo}", width="stretch",
                  help=texto, disabled=not ss.asc_libros):
        ss.asc_pendiente = texto

if ss.asc_historial and st.button("Borrar la conversación", key="asc_borrar"):
    ss.asc_historial = []
    st.rerun()

for msg in ss.asc_historial:
    with st.chat_message(msg["rol"]):
        st.markdown(msg["texto"])
        if msg["rol"] == "assistant":
            mostrar_detalle(msg["resultado"])

pregunta = st.chat_input("Escribe tu pregunta de circuitos…", key="asc_chat", disabled=not ss.asc_libros)
pregunta = pregunta or ss.pop("asc_pendiente", None)

if pregunta:
    with st.chat_message("user"):
        st.markdown(pregunta)
    libros = {k: dataclasses.replace(l, descripcion=ss.get(f"asc_desc_{k}", l.descripcion))
              for k, l in ss.asc_libros.items()}
    descripciones = {k: l.descripcion for k, l in libros.items()}
    with st.chat_message("assistant"):
        resultado, primer = None, None
        eventos = A.consultar(pregunta, libros, modelo, descripciones, umbral=umbral)
        try:
            with st.status("🧭 Revisando si es de circuitos…", expanded=True) as estado_consulta:
                for ev in eventos:
                    if ev["evento"] == "etapa_ini":
                        estado_consulta.update(label=NOMBRES_ETAPA[ev["etapa"]])
                    elif ev["evento"] == "etapa_fin":
                        st.write(f"{NOMBRES_ETAPA[ev['etapa']]} — {num(ev['segundos'], 1)} s · {ev['detalle']}")
                    elif ev["evento"] == "token":
                        primer = ev["texto"]
                        break
                    else:
                        resultado = ev["resultado"]
            if primer is not None:
                recibido = {}

                def tokens():
                    yield primer
                    for ev in eventos:
                        if ev["evento"] == "token":
                            yield ev["texto"]
                        elif ev["evento"] == "fin":
                            recibido["r"] = ev["resultado"]

                espacio = st.empty()
                with espacio.container():
                    st.write_stream(tokens())
                resultado = recibido.get("r")
            if resultado is None:
                raise A.OllamaNoDisponible("La IA no devolvió ninguna respuesta.", ["ollama serve"])
            espacio_final = resultado["respuesta"] or "_(El modelo no devolvió texto. Prueba con otro modelo.)_"
            if primer is not None:
                espacio.markdown(espacio_final)       # reemplaza el texto en crudo por el verificado
            else:
                st.markdown(espacio_final)
            total = sum(resultado["tiempos"].values())
            estado_consulta.update(label=f"✅ Listo en {num(total, 1)} s", state="complete", expanded=False)
            mostrar_detalle(resultado)
            ss.asc_historial.append({"rol": "user", "texto": pregunta})
            ss.asc_historial.append({"rol": "assistant", "texto": resultado["respuesta"] or espacio_final,
                                     "resultado": resultado})
        except A.OllamaNoDisponible as e:
            avisar_ollama(e)
