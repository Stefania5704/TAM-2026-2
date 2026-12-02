"""
Asistente de circuitos — TODA la lógica (sin Streamlit).

Idea en una frase: dos libros (teoría y problemas resueltos) se parten en "pasajes",
cada pasaje se convierte en una lista de números (su embedding) y, al preguntar,
se buscan los pasajes más parecidos a la pregunta y se los damos a un modelo de
lenguaje que corre en tu computador (Ollama) para que redacte la respuesta.

Analogía: es como un estudiante con dos libros y un tutor. El estudiante primero
decide si la pregunta es de circuitos (FILTRO 1), luego decide en qué libro mirar
y marca las páginas útiles (FILTRO 2) y, por último, el tutor (la IA, CAPA 3)
explica con sus propias palabras citando solo lo que está marcado.

Las páginas que cita son las del PDF (la primera hoja del archivo es la página 1);
pueden diferir del número impreso en el libro.

Pasos principales:
    indexar_libro(...)   PDF -> pasajes + embeddings (con caché en disco por hash)
    consultar(...)       generador de eventos: filtro 1 -> filtro 2 -> respuesta con IA
    verificar_citas(...) quita o marca las citas que el modelo se inventó
"""
import dataclasses
import hashlib
import json
import os
import re
import shutil
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests

from . import calculos

# ===========================================================================
# 0. CONSTANTES Y RUTAS
# ===========================================================================
AQUI = os.path.dirname(os.path.abspath(__file__))
CARPETA_INDICES = os.path.join(AQUI, "indices")      # .npz + .json por PDF (ignorada por git)
CARPETA_SUBIDOS = os.path.join(AQUI, "subidos")      # PDFs subidos desde la página (ignorada)

OLLAMA_URL = "http://localhost:11434"
MODELO_EMBED = "nomic-embed-text"
MODELOS_SUGERIDOS = ("qwen2.5:1.5b", "llama3.2:1b")
NUM_CTX = 4096
TEMPERATURA = 0.1

RESPUESTA_FUERA_TEMA = "No tengo datos de esa información"
VERSION_INDICE = 2            # súbela si cambia el formato de pasajes/chunking (2: capítulos robustos, texto limpio)

TAM_PASAJE = 1000             # caracteres por pasaje
SOLAPE_PASAJE = 150           # caracteres compartidos entre pasajes vecinos
MIN_CARS_TEXTO = 40           # una página con menos texto que esto se manda a OCR
DPI_OCR = 200
SEGUNDOS_OCR_POR_PAGINA = 6.0  # estimación sin paralelismo (CPU de VM)

# Umbrales de similitud coseno (embeddings nomic-embed-text, vectores normalizados).
# CALIBRADOS con embeddings reales (probar_asistente.py, sección «Filtros», imprime la distribución):
#   preguntas de circuitos (30):  similitud con las anclas 0.63 – 0.89
#   preguntas ajenas (30):        0.52 – 0.73; las ajenas SIN palabras de circuitos llegan a 0.63-0.65
#   y las que reutilizan palabras como «tensión arterial» o «resistencia al cambio» llegan a 0.70-0.73.
# Por eso la similitud sola NO basta (capital de Francia daba 0.55); manda el vocabulario y la similitud
# se usa como segunda llave con estos umbrales (se prefiere rechazar a dejar pasar):
UMBRAL_TEMA = 0.67            # filtro 1: pregunta SIN vocabulario de circuitos (ajenas: máx 0.65)
UMBRAL_TEMA_ESTRICTO = 0.80   # filtro 1: término ambiguo + contexto ajeno (ajenas: máx 0.73)
UMBRAL_AMBIGUO = 0.62         # filtro 1: término ambiguo SIN contexto ajeno («qué es una malla» = 0.67)
MARGEN_CONTRASTE = 0.05       # sin vocabulario: ancla de circuitos debe ganar a las anclas de otros temas
UMBRAL_RESPALDO = 0.50        # filtro 2: un pasaje "respalda" la pregunta si llega a esto
K_TOTAL = 4                   # pasajes máximos enviados a la IA
MAX_CAPITULO = 60             # números de capítulo mayores se consideran ruido
TIMEOUT_EMBED = 60           # segundos de espera por lote de embeddings (antes 180 sin reintento)
LOTE_EMBED = 8                # textos por petición de embeddings
KEEP_ALIVE = "30m"            # Ollama mantiene los modelos en memoria (evita recargas de 15-35 s)

NOMBRES_LIBRO = {"teoria": "Teoría", "problemas": "Problemas"}

DESCRIPCION_TEORIA = (
    "Libro de teoría de circuitos eléctricos: definiciones (tensión, corriente, resistencia, "
    "potencia, capacitores, inductores), leyes (Ohm, Kirchhoff), teoremas (Thévenin, Norton, "
    "superposición), análisis nodal y de mallas, y condiciones para aplicar cada método.")
DESCRIPCION_PROBLEMAS = (
    "Libro de problemas resueltos de circuitos eléctricos: enunciados con valores numéricos, "
    "procedimiento paso a paso, cálculos de tensiones, corrientes, resistencias equivalentes, "
    "equivalentes de Thévenin y Norton, y la comprobación del resultado.")

# Habilidades por libro: cada una es una reformulación de la pregunta ({tema}).
HABILIDADES = {
    "teoria": [
        ("Teoría · conceptos", "definición y concepto de {tema}"),
        ("Teoría · leyes", "ley o teorema aplicable a {tema}"),
        ("Teoría · condiciones", "condiciones de aplicación de {tema}"),
    ],
    "problemas": [
        ("Problemas · enunciado", "enunciado de problema resuelto sobre {tema}"),
        ("Problemas · procedimiento", "procedimiento paso a paso para {tema}"),
        ("Problemas · comprobación", "comprobación y verificación del resultado de {tema}"),
    ],
}


# ===========================================================================
# 1. OLLAMA (HTTP con requests)
# ===========================================================================
class OllamaNoDisponible(Exception):
    """Ollama no responde o falta un modelo. El mensaje ya es amable para mostrar tal cual."""

    def __init__(self, mensaje, comandos=None):
        super().__init__(mensaje)
        self.mensaje = mensaje
        self.comandos = comandos or []


class OCRNoDisponible(Exception):
    """Falta tesseract (o su idioma español) o poppler: el mensaje dice qué instalar."""


COMANDOS_SERVIDOR = ["ollama serve", "sudo systemctl start ollama"]


def ollama_disponible(timeout=1.5):
    """True si el servidor de Ollama contesta (prueba corta, no bloquea la página)."""
    try:
        return requests.get(f"{OLLAMA_URL}/api/tags", timeout=timeout).ok
    except requests.RequestException:
        return False


def _es_modelo_de_embeddings(nombre):
    n = nombre.lower()
    return "embed" in n or n.startswith(("nomic", "bge", "mxbai", "all-minilm", "snowflake"))


def _nombres_instalados():
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        r.raise_for_status()
        return [m.get("name", "") for m in r.json().get("models", [])]
    except requests.RequestException:
        raise OllamaNoDisponible("No puedo hablar con Ollama (http://localhost:11434).",
                                 COMANDOS_SERVIDOR)


def listar_modelos():
    """Modelos de chat instalados (sin los de embeddings). Lanza OllamaNoDisponible si está apagado."""
    return sorted(n for n in _nombres_instalados() if n and not _es_modelo_de_embeddings(n))


def embeddings_instalado():
    """True si nomic-embed-text está instalado (acepta la etiqueta ':latest')."""
    return any(n.split(":")[0] == MODELO_EMBED for n in _nombres_instalados())


def modelo_por_defecto(modelos):
    """qwen2.5:1.5b si está, si no llama3.2:1b, si no el primero de la lista."""
    for sugerido in MODELOS_SUGERIDOS:
        if sugerido in modelos:
            return sugerido
    return modelos[0] if modelos else None


def _normalizar_vectores(m):
    m = np.asarray(m, dtype=np.float32)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.maximum(n, 1e-12)


def _post_embed(trozo):
    """Un POST a /api/embed con timeout razonable y UN reintento. Lanza OllamaNoDisponible (sin traceback largo)."""
    ultimo = None
    for intento in range(2):
        try:
            r = requests.post(f"{OLLAMA_URL}/api/embed", timeout=(5, TIMEOUT_EMBED),
                              json={"model": MODELO_EMBED, "input": trozo, "keep_alive": KEEP_ALIVE})
        except requests.Timeout:
            ultimo = "Ollama tardó demasiado en calcular embeddings (¿está ocupado cargando otro modelo?)."
            continue
        except requests.RequestException:
            raise OllamaNoDisponible("No puedo hablar con Ollama (http://localhost:11434).",
                                     COMANDOS_SERVIDOR) from None
        if r.status_code == 404:
            raise OllamaNoDisponible(f"Falta el modelo de embeddings «{MODELO_EMBED}».",
                                     [f"ollama pull {MODELO_EMBED}"])
        if not r.ok:
            ultimo = f"Ollama respondió con error {r.status_code} al calcular embeddings."
            continue
        return r.json()["embeddings"]
    raise OllamaNoDisponible(ultimo, COMANDOS_SERVIDOR)


def embed(textos, tipo="documento", lote=LOTE_EMBED):
    """Embeddings de una lista de textos con nomic-embed-text (matriz float32 normalizada).

    tipo: "documento" (pasajes) o "consulta" (preguntas). nomic funciona mejor si cada
    texto lleva su prefijo, así que se lo ponemos aquí. Va en lotes pequeños (lotes grandes se
    vuelven no lineales en CPU), con keep_alive para que el modelo no se descargue y un reintento.
    """
    if isinstance(textos, str):
        textos = [textos]
    prefijo = "search_document: " if tipo == "documento" else "search_query: "
    salida = []
    for i in range(0, len(textos), lote):
        salida.extend(_post_embed([prefijo + t for t in textos[i:i + lote]]))
    return _normalizar_vectores(salida)


def precalentar(modelo=None, embeddings=True):
    """Carga los modelos en memoria (keep_alive) para que la primera pregunta no pague la carga. Devuelve segundos."""
    t0 = time.perf_counter()
    try:
        if embeddings:
            _post_embed(["search_query: hola"])
        if modelo:
            requests.post(f"{OLLAMA_URL}/api/chat", timeout=(5, 180), json={
                "model": modelo, "stream": False, "keep_alive": KEEP_ALIVE,
                "messages": [{"role": "user", "content": "hola"}], "options": {"num_predict": 1}})
    except (requests.RequestException, OllamaNoDisponible):
        pass
    return time.perf_counter() - t0


def descargar_modelo(modelo):
    """Libera de la memoria un modelo de chat (sirve para medir una carga en frío)."""
    try:
        requests.post(f"{OLLAMA_URL}/api/generate", json={"model": modelo, "keep_alive": 0}, timeout=15)
    except requests.RequestException:
        pass


def generar_stream(modelo, system, prompt):
    """Generador de trozos de texto de la respuesta (streaming de /api/chat)."""
    if not modelo:
        raise OllamaNoDisponible("No hay ningún modelo de chat elegido.", ["ollama pull qwen2.5:1.5b"])
    cuerpo = {
        "model": modelo, "stream": True,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        "keep_alive": KEEP_ALIVE,
        # repeat_penalty y num_predict frenan los bucles de repetición típicos de un modelo de 1.5B
        "options": {"temperature": TEMPERATURA, "num_ctx": NUM_CTX, "repeat_penalty": 1.15, "num_predict": 700},
    }
    try:
        r = requests.post(f"{OLLAMA_URL}/api/chat", json=cuerpo, stream=True, timeout=(5, 600))
    except requests.RequestException:
        raise OllamaNoDisponible("No puedo hablar con Ollama (http://localhost:11434).", COMANDOS_SERVIDOR)
    if r.status_code == 404:
        raise OllamaNoDisponible(f"El modelo «{modelo}» no está instalado.", [f"ollama pull {modelo}"])
    if not r.ok:
        raise OllamaNoDisponible(f"Ollama respondió con error {r.status_code}.", COMANDOS_SERVIDOR)
    try:
        for linea in r.iter_lines():
            if not linea:
                continue
            d = json.loads(linea)
            if d.get("error"):
                raise OllamaNoDisponible(f"Ollama dijo: {d['error']}", COMANDOS_SERVIDOR)
            trozo = d.get("message", {}).get("content", "")
            if trozo:
                yield trozo
            if d.get("done"):
                break
    except requests.RequestException:
        raise OllamaNoDisponible("Se cortó la conexión con Ollama mientras respondía.", COMANDOS_SERVIDOR)


# ===========================================================================
# 2. TEXTO: normalizar, hash, partir en pasajes
# ===========================================================================
def normalizar(texto):
    """Minúsculas y sin tildes: «Thévenin» -> «thevenin». Sirve para comparar sin sorpresas."""
    s = unicodedata.normalize("NFD", texto.lower())
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def hash_archivo(ruta):
    """SHA-256 de los bytes del archivo (identifica al PDF aunque cambie de nombre)."""
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def hash_bytes(datos):
    return hashlib.sha256(datos).hexdigest()


def guardar_subido(nombre, datos):
    """Guarda un PDF subido en subidos/<hash>.pdf (si no estaba) y devuelve su ruta."""
    os.makedirs(CARPETA_SUBIDOS, exist_ok=True)
    ruta = os.path.join(CARPETA_SUBIDOS, hash_bytes(datos) + ".pdf")
    if not os.path.exists(ruta):
        with open(ruta, "wb") as f:
            f.write(datos)
    return ruta


def pdfs_en_descargas():
    """PDFs sueltos en ~/Downloads y ~/Descargas: {nombre visible: ruta}."""
    hallados = {}
    for carpeta in ("Downloads", "Descargas"):
        base = os.path.join(os.path.expanduser("~"), carpeta)
        if os.path.isdir(base):
            for n in sorted(os.listdir(base)):
                if n.lower().endswith(".pdf"):
                    hallados[f"{carpeta}/{n}"] = os.path.join(base, n)
    return hallados


# Algunos PDF (Alexander-Sadiku) extraen los símbolos matemáticos como «/H11005». Se traducen los frecuentes.
_GLIFOS = {"11005": "=", "11001": "+", "11002": "−", "11003": "×", "11021": "<", "11022": ">", "9024": "Ω",
           "9275": "ω", "9266": "π", "9004": "Δ", "20862": "/"}
_RE_GLIFO = re.compile(r"/H(" + "|".join(sorted(_GLIFOS, key=len, reverse=True)) + ")")
# Pie de imprenta que se repite en cada página: «01Alex(001-024).indd   10 01/02/13   08:58»
_RE_PIE_IMPRENTA = re.compile(r"^.*\.indd\s+\d+\s+\d{1,2}/\d{1,2}/\d{2,4}\s+\d{1,2}:\d{2}\s*$", re.M)


# PDFs preferidos por libro (el primero que exista en Descargas es el predeterminado).
PDFS_PREFERIDOS = {
    "teoria": ("Fundamentos de Circuitos Electricos.pdf", "LibroCircuitos.pdf"),
    "problemas": ("LibroEjerciciosCircuitos.pdf",),
}


def pdf_por_defecto(clave, hallados):
    """Nombre visible (clave de pdfs_en_descargas) del PDF predeterminado de ese libro, o None."""
    for nombre in PDFS_PREFERIDOS.get(clave, ()):
        for visible in hallados:
            if visible.split("/", 1)[-1] == nombre:
                return visible
    return None


def _limpiar_pagina(texto):
    t = texto.replace("\r", "").replace("\x00", "").replace("\xa0", " ")
    t = _RE_PIE_IMPRENTA.sub("", t)
    t = _RE_GLIFO.sub(lambda m: _GLIFOS[m.group(1)], t)
    t = re.sub(r"-\n(?=[a-záéíóúñ])", "", t)         # palabra cortada al final de línea
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r" ?\n ?", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def trocear(texto, tam=TAM_PASAJE, solape=SOLAPE_PASAJE):
    """Parte un texto en trozos de ~tam caracteres con solape, cortando en frontera de párrafo/frase.

    Devuelve una lista de (inicio, fin). Corta en el último separador natural de la
    mitad final del trozo; si no hay ninguno, en el último espacio.
    """
    n = len(texto)
    trozos, ini = [], 0
    while ini < n:
        fin = min(ini + tam, n)
        if fin < n:
            desde = ini + tam // 2
            ventana = texto[desde:fin]
            cortes = [ventana.rfind(s) + len(s) for s in ("\n\n", ".\n", ". ", "? ", "! ", "\n", "; ")
                      if ventana.rfind(s) != -1]
            if cortes:
                fin = desde + max(cortes)
            else:
                k = texto.rfind(" ", desde, fin)
                fin = k + 1 if k != -1 else fin
        trozos.append((ini, fin))
        if fin >= n:
            break
        nuevo = max(fin - solape, ini + 1)
        while nuevo < fin and not texto[nuevo - 1].isspace():   # no empezar a mitad de palabra
            nuevo += 1
        ini = nuevo
    return trozos


# --- Detección de capítulos ------------------------------------------------
# Tolera ruido de OCR: CAPITULO / CAPÍTULO / Capitulo / CAP1TULO / CAPlTULO, espacios de más, mayúsculas.
_CAP = r"CAP[IÍ1Ll]TULO"
RE_CAPITULO = re.compile(r"^\s*(?:\d{1,4}\s+)?(?:" + _CAP + r"|CHAPTER)\s+(\d{1,2})\b[\s.:—–-]*(.*)$", re.IGNORECASE)
RE_CAP_SOLO = re.compile(r"^\s*" + _CAP + r"\s*$", re.IGNORECASE)          # «capítulo» y el número en la línea de abajo
RE_NUM_SOLO = re.compile(r"^\s*(\d{1,2})\s*$")
RE_PROBLEMA = re.compile(r"^\s*(\d{1,3})\s*[.,]?\s*[-—–]+\s*(?=\S)", re.MULTILINE)   # «58.- Repita el problema…»
SIN_CAPITULOS = "Libro sin capítulos"
RE_APENDICE = re.compile(r"^\s*Ap[eé]ndice\s+([A-Z])\s*$", re.IGNORECASE)             # «Apéndice B» solo en la línea
RE_FIN_LIBRO = re.compile(r"^\s*(?:Ap[eé]ndice\s+[A-Z]\s+)?(?:Respuestas\s+a\s+los|Bibliograf[ií]a|"
                          r"[ÍI]ndice\s+(?:anal[ií]tico|alfab[eé]tico|de\s+materias|general|tem[aá]tico))", re.IGNORECASE)


def _candidatos_capitulo(lineas):
    """(indice_de_linea, numero, titulo, tipo) de las líneas de UNA página que parecen un capítulo."""
    hallados = []
    for i, linea in enumerate(lineas):
        m = RE_CAPITULO.match(linea) if len(linea) <= 120 else None
        if m and 1 <= int(m.group(1)) <= MAX_CAPITULO:
            titulo = re.sub(r"\s+\d{1,4}$", "", m.group(2).strip())            # quita el número de página del encabezado
            tipo = "encabezado" if titulo and i <= 1 else "linea"          # encabezado corrido: título completo
            if not titulo and i + 1 < len(lineas) and 0 < len(lineas[i + 1].strip()) <= 80:
                titulo = lineas[i + 1].strip()
            hallados.append((i, int(m.group(1)), titulo, tipo))
    for i, linea in enumerate(lineas[:15]):          # página de apertura: «Título … capítulo / 1»
        if RE_CAP_SOLO.match(linea):
            for sig in lineas[i + 1:i + 4]:
                n = RE_NUM_SOLO.match(sig)
                if n and 1 <= int(n.group(1)) <= MAX_CAPITULO:
                    primera = next((l.strip() for l in lineas if l.strip()), "")
                    hallados.append((0, int(n.group(1)), primera if len(primera) <= 80 else "", "apertura"))
                    break
                if sig.strip():
                    break
    return hallados


def segmentar_capitulos(paginas):
    """Reparte el texto de las páginas en capítulos.

    paginas: lista de dicts con "pagina" y "texto". Devuelve una lista ordenada de
    {"capitulo": n, "titulo": str, "partes": [(pagina, texto), ...]}. El texto anterior al
    primer capítulo es el capítulo 0 «Preliminares».

    Los encabezados repetidos («10 Capítulo 1 Conceptos básicos» en cada hoja par) y las
    referencias («véase el Capítulo 4») NO deben crear capítulos, así que:
      - se aceptan «Capítulo N» al inicio de línea (con ruido de OCR) y páginas de apertura
        («… capítulo» y el número en la línea siguiente);
      - una página con 3 números distintos (un índice) se ignora;
      - solo se acepta el capítulo siguiente (actual + 1), o un salto de hasta 3 si ese número aparece
        en 2 o más páginas distintas; así vale la PRIMERA aparición de cada número y las demás se ignoran.
    Si el libro no tiene ningún capítulo (p. ej. una colección de problemas numerados), todo queda
    en un único capítulo 1 llamado «Libro sin capítulos».
    """
    lineas_por_pagina = [(p["pagina"], p["texto"].split("\n")) for p in paginas]
    candidatos, paginas_de, titulos_enc = {}, {}, {}
    for pag, lineas in lineas_por_pagina:
        hallados = _candidatos_capitulo(lineas)
        if len({n for _, n, _, _ in hallados}) >= 3:         # página de índice
            continue
        if hallados:
            candidatos[pag] = hallados
            for n in {n for _, n, _, _ in hallados}:
                paginas_de.setdefault(n, set()).add(pag)
            for _, n, titulo, tipo in hallados:           # el encabezado repetido trae el título completo
                if tipo == "encabezado" and len(titulo) > len(titulos_enc.get(n, "")):
                    titulos_enc[n] = titulo

    capitulos = [{"capitulo": 0, "titulo": "Preliminares", "partes": []}]
    actual = 0
    for pag, lineas in lineas_por_pagina:
        arriba = " ".join(l.strip() for l in lineas[:2])
        if actual >= 1 and RE_FIN_LIBRO.match(arriba):      # respuestas, bibliografía e índice: no son contenido
            break
        marcas = {}
        for i, num, titulo, tipo in sorted(candidatos.get(pag, [])):
            siguiente = num == actual + 1
            salto_confirmado = actual < num <= actual + 3 and len(paginas_de[num]) >= 2
            if (siguiente or salto_confirmado) and i not in marcas:
                marcas[i] = (num, titulos_enc.get(num) or titulo if tipo == "apertura" else titulo)
                actual = num
        ap = RE_APENDICE.match(lineas[0]) if actual >= 1 and lineas and 0 not in marcas else None
        if ap and len(lineas) > 1 and lineas[1].strip():      # «Apéndice A» sigue la numeración (cap. siguiente)
            resto = [l.strip() for l in lineas[1:3] if l.strip()]
            nombre = resto[0] + (" " + resto[1] if len(resto) > 1 and len(resto[1]) < 40 and resto[1][0].islower() else "")
            actual += 1
            marcas[0] = (actual, f"Apéndice {ap.group(1).upper()}: {nombre}")
        inicio = 0
        for i in sorted(marcas):
            if i > inicio:
                capitulos[-1]["partes"].append((pag, "\n".join(lineas[inicio:i])))
            num, titulo = marcas[i]
            capitulos.append({"capitulo": num, "titulo": titulo or f"Capítulo {num}", "partes": []})
            inicio = i
        capitulos[-1]["partes"].append((pag, "\n".join(lineas[inicio:])))
    if len(capitulos) == 1:
        capitulos[0].update(capitulo=1, titulo=SIN_CAPITULOS)
    return [c for c in capitulos if any(t.strip() for _, t in c["partes"])]


def _marcas_problemas(texto):
    """[(posición, número)] de los problemas numerados «58.- …» (solo la secuencia creciente)."""
    marcas, ultimo = [], 0
    for m in RE_PROBLEMA.finditer(texto):
        n = int(m.group(1))
        if ultimo < n <= ultimo + 8:         # el OCR se salta algunos números
            marcas.append((m.start(), n))
            ultimo = n
    return marcas


def construir_pasajes(paginas):
    """Pasajes numerados DENTRO de cada capítulo. Devuelve (pasajes, capitulos_detectados).

    En libros sin capítulos con problemas numerados, cada pasaje lleva además "problema" (el último
    número de problema que empezó antes que él).
    """
    pasajes = []
    for cap in segmentar_capitulos(paginas):
        texto, marcas = "", []                 # marcas: (offset, página)
        for pag, t in cap["partes"]:
            marcas.append((len(texto), pag))
            texto += t + "\n"
        sin_cap = cap["titulo"] == SIN_CAPITULOS
        problemas = _marcas_problemas(texto) if sin_cap else []
        n = 0
        for ini, fin in trocear(texto):
            trozo = texto[ini:fin].strip()
            if len(trozo) < MIN_CARS_TEXTO and n > 0:
                continue
            if not trozo:
                continue
            pos = ini + (len(texto[ini:fin]) - len(texto[ini:fin].lstrip()))
            pagina = [p for off, p in marcas if off <= pos][-1]
            n += 1
            p = {"capitulo": cap["capitulo"], "titulo_cap": cap["titulo"],
                 "pasaje": n, "pagina": pagina, "texto": trozo}
            if problemas:
                antes = [num for off, num in problemas if off <= pos]
                dentro = [num for off, num in problemas if pos < off < fin]
                if antes or dentro:
                    p["problema"] = antes[-1] if antes else dentro[0]
            pasajes.append(p)
    caps = sorted({p["capitulo"] for p in pasajes if p["capitulo"] > 0 and p["titulo_cap"] != SIN_CAPITULOS})
    return pasajes, caps


def etiqueta(p):
    """Identificador citable, p. ej. «Teoría · Cap. 3 · Pasaje 12 · pág. 87»."""
    return f"{p['libro']} · Cap. {p['capitulo']} · Pasaje {p['pasaje']} · pág. {p['pagina']}"


# ===========================================================================
# 3. LECTURA DEL PDF (texto + OCR con caché en disco)
# ===========================================================================
def ocr_disponible():
    """(ok, mensaje). Comprueba tesseract, su idioma español y poppler (pdftoppm)."""
    if not shutil.which("tesseract"):
        return False, ("No encuentro **tesseract** (lee páginas escaneadas). Instálalo con: "
                       "`sudo apt install tesseract-ocr tesseract-ocr-spa`")
    if not shutil.which("pdftoppm"):
        return False, "Falta **poppler**: `sudo apt install poppler-utils`"
    try:
        import pytesseract
        idiomas = pytesseract.get_languages(config="")
    except Exception:
        return False, "No pude consultar los idiomas de tesseract. Revisa la instalación de `tesseract-ocr`."
    if "spa" not in idiomas:
        return False, "A tesseract le falta el idioma español: `sudo apt install tesseract-ocr-spa`"
    return True, "OCR listo"


def _ruta_cache_ocr(h):
    return os.path.join(CARPETA_INDICES, "ocr", f"{h}.json")


def leer_cache_ocr(h):
    """Texto OCR ya calculado: {"12": "texto…"} (vacío si no hay caché)."""
    try:
        with open(_ruta_cache_ocr(h), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _guardar_cache_ocr(h, cache):
    ruta = _ruta_cache_ocr(h)
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    tmp = ruta + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False)
    os.replace(tmp, ruta)


def _ocr_pagina(ruta_pdf, numero):
    """OCR de UNA página (numero desde 1): la rasteriza a ~200 dpi y la lee con tesseract en español."""
    from pdf2image import convert_from_path
    import pytesseract
    img = convert_from_path(ruta_pdf, dpi=DPI_OCR, first_page=numero, last_page=numero)[0]
    return pytesseract.image_to_string(img, lang="spa")


def _textos_pdf(ruta_pdf):
    from pypdf import PdfReader
    textos = []
    for pagina in PdfReader(ruta_pdf).pages:
        try:
            textos.append(pagina.extract_text() or "")
        except Exception:
            textos.append("")
    return textos


def diagnosticar_pdf(ruta_pdf, hilos=4):
    """Revisión rápida (sin OCR): páginas, cuántas necesitan OCR, cuántas ya están en caché y el tiempo estimado."""
    h = hash_archivo(ruta_pdf)
    if existe_indice(h):                       # índice listo: no hace falta releer 800 páginas (~25 s)
        _, js, _ = _rutas_indice(h)
        with open(js, encoding="utf-8") as f:
            st = json.load(f)["stats"]
        return {"hash": h, "paginas": st["paginas"], "paginas_ocr": st["paginas_ocr"], "ocr_pendientes": 0,
                "indice_existe": True, "segundos_ocr": 0.0}
    textos = _textos_pdf(ruta_pdf)
    sin_texto = [i + 1 for i, t in enumerate(textos) if len(t.strip()) < MIN_CARS_TEXTO]
    cache = leer_cache_ocr(h)
    pendientes = [n for n in sin_texto if str(n) not in cache]
    return {"hash": h, "paginas": len(textos), "paginas_ocr": len(sin_texto),
            "ocr_pendientes": len(pendientes), "indice_existe": existe_indice(h),
            "segundos_ocr": estimar_ocr_segundos(len(pendientes), hilos)}


def estimar_ocr_segundos(n_paginas, hilos=4):
    return n_paginas * SEGUNDOS_OCR_POR_PAGINA / max(1, hilos)


def extraer_paginas(ruta_pdf, h, progreso=None, hilos=4, ocr_fn=None):
    """Texto de cada página: pypdf y, si hay menos de MIN_CARS_TEXTO caracteres, OCR.

    El OCR se guarda en disco por hash (indices/ocr/<hash>.json) cada pocas páginas, así que
    si se interrumpe o se reindexa, no se repite. Devuelve (paginas, n_paginas_ocr).
    """
    textos = _textos_pdf(ruta_pdf)
    if progreso:
        progreso("texto", len(textos), len(textos), "Texto leído de las páginas")
    sin_texto = [i + 1 for i, t in enumerate(textos) if len(t.strip()) < MIN_CARS_TEXTO]
    cache = leer_cache_ocr(h)
    pendientes = [n for n in sin_texto if str(n) not in cache]
    if pendientes:
        if ocr_fn is None:
            ok, msg = ocr_disponible()
            if not ok:
                raise OCRNoDisponible(msg)
            ocr_fn = _ocr_pagina
            os.environ.setdefault("OMP_THREAD_LIMIT", "1")   # un hilo por tesseract: el paralelismo lo damos nosotros
        candado, hechas = threading.Lock(), 0
        try:
            with ThreadPoolExecutor(max_workers=max(1, hilos)) as pool:
                futuros = {pool.submit(ocr_fn, ruta_pdf, n): n for n in pendientes}
                for fut in as_completed(futuros):
                    n = futuros[fut]
                    with candado:
                        cache[str(n)] = fut.result()
                        hechas += 1
                        if hechas % 5 == 0:
                            _guardar_cache_ocr(h, cache)
                    if progreso:
                        progreso("ocr", hechas, len(pendientes), f"OCR de la página {n}")
        finally:
            with candado:
                _guardar_cache_ocr(h, cache)
    paginas = []
    for i, t in enumerate(textos):
        n = i + 1
        es_ocr = n in sin_texto
        paginas.append({"pagina": n, "ocr": es_ocr,
                        "texto": _limpiar_pagina(cache.get(str(n), "") if es_ocr else t)})
    return paginas, len(sin_texto)


# ===========================================================================
# 4. ÍNDICE: pasajes + embeddings, con caché en disco
# ===========================================================================
@dataclasses.dataclass
class Libro:
    """Un libro indexado: pasajes (dicts), matriz de embeddings y estadísticas."""
    clave: str                 # "teoria" o "problemas"
    nombre: str                # «Teoría» o «Problemas»
    hash: str
    nombre_pdf: str
    pasajes: list
    emb: np.ndarray
    stats: dict
    desde_cache: bool = False
    descripcion: str = ""


def _rutas_indice(h):
    return (os.path.join(CARPETA_INDICES, f"{h}.npz"), os.path.join(CARPETA_INDICES, f"{h}.json"),
            os.path.join(CARPETA_INDICES, f"{h}.parcial.npy"))


def existe_indice(h):
    """True si ya hay un índice válido (misma versión) para ese hash de PDF."""
    npz, js, _ = _rutas_indice(h)
    if not (os.path.exists(npz) and os.path.exists(js)):
        return False
    try:
        with open(js, encoding="utf-8") as f:
            return json.load(f).get("version") == VERSION_INDICE
    except (OSError, ValueError):
        return False


def cargar_indice(h, clave):
    """Lee el índice guardado y lo devuelve como Libro (o None si no existe)."""
    if not existe_indice(h):
        return None
    npz, js, _ = _rutas_indice(h)
    with open(js, encoding="utf-8") as f:
        meta = json.load(f)
    emb = np.load(npz)["emb"].astype(np.float32)
    nombre = NOMBRES_LIBRO[clave]
    pasajes = [dict(p, libro=nombre) for p in meta["pasajes"]]
    if len(pasajes) != len(emb):
        return None
    return Libro(clave, nombre, h, meta.get("nombre_pdf", ""), pasajes, emb, meta["stats"], True)


def _guardar_indice(h, nombre_pdf, pasajes, emb, stats):
    os.makedirs(CARPETA_INDICES, exist_ok=True)
    npz, js, parcial = _rutas_indice(h)
    np.savez_compressed(npz, emb=emb.astype(np.float32))
    meta = {"version": VERSION_INDICE, "modelo_embed": MODELO_EMBED, "nombre_pdf": nombre_pdf, "stats": stats,
            "pasajes": [{k: p[k] for k in ("capitulo", "titulo_cap", "pasaje", "pagina", "texto", "problema") if k in p}
                    for p in pasajes]}
    with open(js + ".tmp", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    os.replace(js + ".tmp", js)
    if os.path.exists(parcial):
        os.remove(parcial)


def _embeber_pasajes(h, pasajes, embedder, progreso, lote=16):
    """Embeddings en lotes. Guarda avance en <hash>.parcial.npy para poder reanudar si se corta."""
    _, _, parcial = _rutas_indice(h)
    os.makedirs(CARPETA_INDICES, exist_ok=True)
    partes = []
    hechos = 0
    if os.path.exists(parcial):
        previo = np.load(parcial)
        if 0 < len(previo) <= len(pasajes):
            partes, hechos = [previo], len(previo)
    for i in range(hechos, len(pasajes), lote):
        partes.append(embedder([p["texto"] for p in pasajes[i:i + lote]], "documento"))
        hechos = min(i + lote, len(pasajes))
        if progreso:
            progreso("embeddings", hechos, len(pasajes), f"Embeddings {hechos}/{len(pasajes)}")
        if (i // lote) % 10 == 9:
            np.save(parcial, np.vstack(partes))
    return np.vstack(partes) if partes else np.zeros((0, 1), dtype=np.float32)


def indexar_libro(ruta_pdf, clave, progreso=None, embedder=None, ocr_fn=None, hilos=4, forzar=False):
    """PDF -> Libro indexado. Si ya existe el índice de ese PDF (mismo hash), lo reutiliza sin recalcular.

    progreso(fase, hecho, total, mensaje) con fase en {"texto", "ocr", "embeddings"}.
    """
    embedder = embedder or embed
    h = hash_archivo(ruta_pdf)
    if not forzar:
        libro = cargar_indice(h, clave)
        if libro:
            return libro
    paginas, n_ocr = extraer_paginas(ruta_pdf, h, progreso, hilos, ocr_fn)
    pasajes, caps = construir_pasajes(paginas)
    if not pasajes:
        raise ValueError("No pude sacar texto de este PDF (ni con OCR).")
    emb = _embeber_pasajes(h, pasajes, embedder, progreso)
    stats = {"paginas": len(paginas), "capitulos": len(caps), "lista_capitulos": caps,
             "pasajes": len(pasajes), "paginas_ocr": n_ocr,
             "problemas": max([p.get("problema", 0) for p in pasajes] or [0])}
    _guardar_indice(h, os.path.basename(ruta_pdf), pasajes, emb, stats)
    libro = cargar_indice(h, clave)
    libro.desde_cache = False
    return libro


# ===========================================================================
# 5. FILTRO 1 — ¿la pregunta es de circuitos?
# ===========================================================================
# Términos que, por sí solos, delatan circuitos. Se normalizan (sin tildes, minúsculas).
TERMINOS_FUERTES = [
    "kirchhoff", "thevenin", "norton", "ohm", "ohms", "ohmio", "ohmios", "voltaje", "voltio", "voltios", "volt",
    "volts", "amperio", "amperios", "ampere", "amperes", "vatio", "vatios", "watt", "watts", "circuito",
    "circuitos", "impedancia", "fasor", "fasores", "admitancia", "reactancia", "susceptancia", "capacitor",
    "condensador", "capacitancia", "inductor", "inductancia", "resistor", "resistores", "diodo", "transistor",
    "amplificador operacional", "corriente alterna", "corriente continua", "corriente electrica",
    "tension electrica", "caida de tension", "ley de ohm", "ley de tensiones", "ley de corrientes",
    "milivoltio", "kilovoltio", "miliamperio", "microfaradio", "faradio", "henrio",
]
# Términos que en circuitos son centrales pero también existen en la vida diaria.
TERMINOS_AMBIGUOS = [
    "tension", "corriente", "resistencia", "nodo", "malla", "divisor", "potencia", "fuente", "frecuencia",
    "bobina", "carga", "superposicion", "equivalente", "serie", "paralelo", "paralelos",
]
# Palabras que, junto a un término ambiguo, indican otro tema (tensión arterial, estrés…).
CONTEXTO_AJENO = [
    "arterial", "muscular", "emocional", "emocionales", "estres", "ansiedad", "nervios", "psicologica",
    "social", "laboral", "sangre", "dolor", "rio", "mar", "politica", "economica", "mental", "cuello",
    "espalda", "musculo", "cultural", "superficial", "pareja", "familiar", "presion", "receta", "cocina",
    "carretera", "deporte", "futbol", "musica", "historia", "geografia", "corriente del mar",
    "emocion", "nervioso", "tenso", "relajar", "trabajo", "empresa", "empresas", "pais", "paises", "militar",
    "pescar", "pesca", "golfo", "tesis", "informacion", "gobierno", "mercado", "ejercito", "equipo de futbol",
]
FRASES_ANCLA = [
    "circuito eléctrico con resistencias, fuentes de tensión y corriente",
    "ley de Ohm: tensión, corriente y resistencia",
    "leyes de Kirchhoff de tensiones y de corrientes",
    "teorema de Thévenin y de Norton, equivalente de un circuito",
    "análisis nodal y de mallas de un circuito",
    "divisor de tensión y divisor de corriente",
    "potencia eléctrica en un resistor, en vatios",
    "capacitores e inductores, capacitancia e inductancia",
    "impedancia, reactancia y fasores en corriente alterna",
    "voltaje, amperios y ohmios en un circuito",
    "superposición de fuentes y resistencia equivalente",
    "qué es la tensión eléctrica entre dos nodos",
]
# Frases de OTROS temas: la pregunta debe parecerse más a las anclas de circuitos que a estas.
FRASES_CONTRASTE = [
    "receta de cocina, ingredientes y preparación",
    "deportes: fútbol, baloncesto y campeonatos",
    "historia, geografía y capitales de países",
    "programación de computadores, código y lenguajes",
    "salud, medicina y cuerpo humano",
    "música, cine, arte y literatura",
    "política, economía y sociedad",
    "clima, animales, plantas y naturaleza",
    "matemáticas básicas y cálculo",
]
RE_UNIDADES = re.compile(r"\b\d[\d.,]*\s*(?:[kKmMµμuGn]?(?:Ω|ohm|ohmios?|ohms)|[kKmMµμun]?[VAWFH]|[kKMG]?Hz)(?!\w)")
RE_SIMBOLOS = re.compile(r"\b[RLC]\d{1,2}\b|\bV[sS]\b|\b[VvIiP]\s*=\s*\d|\bR[Tt][Hh]\b|\bV[Tt][Hh]\b")


def _patron_terminos(terminos):
    return re.compile(r"\b(" + "|".join(re.escape(t) for t in sorted(terminos, key=len, reverse=True)) + r")\b")


_PAT_FUERTES = _patron_terminos(TERMINOS_FUERTES)
_PAT_AMBIGUOS = _patron_terminos(TERMINOS_AMBIGUOS)
_PAT_AJENO = _patron_terminos(CONTEXTO_AJENO)


def simbolos_de_circuito(pregunta):
    """Unidades y símbolos típicos del tema (12 V, 4 kΩ, R1, Vs = 12…) que aparecen en el texto."""
    return [m.group(0).strip() for m in RE_UNIDADES.finditer(pregunta)] + \
           [m.group(0) for m in RE_SIMBOLOS.finditer(pregunta)]


_CACHE_ANCLAS = {}


def _embeddings_cacheados(nombre, frases, embedder):
    """Embeddings de una lista fija de frases (caché en memoria y en disco: se calculan una sola vez)."""
    huella = hashlib.sha256((MODELO_EMBED + "|".join(frases)).encode()).hexdigest()[:16]
    clave = (nombre, huella, getattr(embedder, "__name__", "embedder"))
    if clave in _CACHE_ANCLAS:
        return _CACHE_ANCLAS[clave]
    ruta = os.path.join(CARPETA_INDICES, f"{nombre}_{huella}.npy")
    if embedder is embed and os.path.exists(ruta):
        m = np.load(ruta)
    else:
        m = embedder(frases, "consulta")
        if embedder is embed:
            os.makedirs(CARPETA_INDICES, exist_ok=True)
            np.save(ruta, m)
    _CACHE_ANCLAS[clave] = m
    return m


def anclas_embeddings(embedder=None):
    """Embeddings de las frases ancla de circuitos."""
    return _embeddings_cacheados("anclas", FRASES_ANCLA, embedder or embed)


def contraste_embeddings(embedder=None):
    """Embeddings de las frases de contraste (otros temas)."""
    return _embeddings_cacheados("contraste", FRASES_CONTRASTE, embedder or embed)


def evaluar_tematica(pregunta, emb_pregunta=None, emb_anclas=None, emb_contraste=None):
    """FILTRO 1. Devuelve un dict de decisión (aceptada, motivo, términos, similitud…).

    Reglas, en orden (umbrales calibrados con embeddings reales, ver constantes):
      1. Término fuerte o unidad/símbolo de circuitos -> acepta.
      2. Término ambiguo (tensión, nodo…) CON palabras ajenas («tensión arterial») -> hace falta
         similitud >= UMBRAL_TEMA_ESTRICTO con las anclas (en la práctica, se rechaza).
      3. Término ambiguo sin palabras ajenas -> acepta si la similitud >= UMBRAL_AMBIGUO
         (así «resistencia al cambio en una empresa» o «fuente de información» no pasan).
      4. Sin ningún término: acepta solo si la similitud >= UMBRAL_TEMA y además las anclas de
         circuitos le ganan a las de otros temas por MARGEN_CONTRASTE.
    Sin embeddings (Ollama apagado) se decide solo con el vocabulario y se anota.
    """
    n = normalizar(pregunta)
    fuertes = sorted(set(_PAT_FUERTES.findall(n)))
    ambiguos = sorted(set(_PAT_AMBIGUOS.findall(n)))
    ajenos = sorted(set(_PAT_AJENO.findall(n)))
    simbolos = simbolos_de_circuito(pregunta)
    sim, margen = None, None
    if emb_pregunta is not None and emb_anclas is not None:
        sim = float(np.max(emb_anclas @ emb_pregunta))
        if emb_contraste is not None:
            margen = sim - float(np.max(emb_contraste @ emb_pregunta))
    d = {"aceptada": False, "motivo": "", "terminos_fuertes": fuertes, "terminos_ambiguos": ambiguos,
         "contexto_ajeno": ajenos, "simbolos": simbolos, "similitud": sim, "margen": margen, "umbral": None,
         "usa_embeddings": sim is not None, "nota": ""}
    if sim is None:
        d["nota"] = "Ollama no respondió: el filtro 1 usó solo el vocabulario."

    if fuertes or simbolos:
        d.update(aceptada=True, motivo="vocabulario específico de circuitos: " + ", ".join(fuertes + simbolos))
    elif ambiguos and ajenos:                         # ambiguo + contexto ajeno
        d["umbral"] = UMBRAL_TEMA_ESTRICTO
        ok = sim is not None and sim >= UMBRAL_TEMA_ESTRICTO
        d.update(aceptada=ok, motivo=f"«{', '.join(ambiguos)}» junto a «{', '.join(ajenos)}»: "
                 + ("la similitud con circuitos es suficiente" if ok else
                    "no basta el vocabulario; se pidió similitud estricta" +
                    ("" if sim is not None else " (sin Ollama no se pudo medir)")))
    elif ambiguos:
        d["umbral"] = UMBRAL_AMBIGUO
        ok = sim is None or sim >= UMBRAL_AMBIGUO
        d.update(aceptada=ok, motivo=("término de circuitos sin contexto ajeno: " + ", ".join(ambiguos)) if ok else
                 f"«{', '.join(ambiguos)}» pero la pregunta no se parece a circuitos (similitud {sim:.2f} < {UMBRAL_AMBIGUO})")
    else:
        d["umbral"] = UMBRAL_TEMA
        ok = sim is not None and sim >= UMBRAL_TEMA and (margen is None or margen >= MARGEN_CONTRASTE)
        if sim is None:
            motivo = "sin vocabulario de circuitos; y sin Ollama no se pudo medir la similitud"
        elif sim < UMBRAL_TEMA:
            motivo = f"sin vocabulario de circuitos; similitud {sim:.2f} < {UMBRAL_TEMA}"
        elif not ok:
            motivo = (f"sin vocabulario de circuitos; similitud {sim:.2f} pero otro tema se parece más "
                      f"(margen {margen:.2f} < {MARGEN_CONTRASTE})")
        else:
            motivo = f"sin vocabulario de circuitos; similitud {sim:.2f} ≥ {UMBRAL_TEMA} y margen {margen:.2f}"
        d.update(aceptada=ok, motivo=motivo)
    return d


# ===========================================================================
# 6. FILTRO 2 — qué libro(s) usar y búsqueda por habilidades
# ===========================================================================
_CUES_CALCULO = ["calcula", "calcule", "calcular", "resuelve", "resuelva", "resolver", "determina", "determine",
                 "halla", "hallar", "encuentra", "obten", "ejercicio", "problema", "cuanto vale", "cuanto es",
                 "cuanta", "cuanto"]
_CUES_TEORIA = ["que es", "que son", "define", "definicion", "explica", "explique", "ley", "leyes", "teorema",
                "concepto", "para que sirve", "diferencia", "como funciona", "por que", "cuando se aplica",
                "condiciones", "significa"]
_CONCEPTOS = ["thevenin", "norton", "kirchhoff", "ohm", "superposicion", "divisor", "nodal", "mallas", "malla",
              "equivalente"]


def _tiene(cues, n):
    return [c for c in cues if re.search(r"\b" + re.escape(c) + r"\b", n)]


def seleccionar_libros(pregunta, libros, emb_pregunta=None, emb_descripciones=None):
    """FILTRO 2 (parte A): decide teoría, problemas o ambos.

    libros: dict clave -> Libro. emb_descripciones: dict clave -> vector de la descripción (opcional).
    Combina pistas de palabras («calcula…», «qué es…», números con unidades) con la similitud entre
    la pregunta y la DESCRIPCIÓN de cada libro. Solo puede elegir libros que existan en `libros`.
    """
    n = normalizar(pregunta)
    calculo = _tiene(_CUES_CALCULO, n) + simbolos_de_circuito(pregunta)
    teoria = _tiene(_CUES_TEORIA, n)
    conceptos = _tiene(_CONCEPTOS, n)
    sims = {}
    if emb_pregunta is not None and emb_descripciones:
        sims = {k: float(emb_descripciones[k] @ emb_pregunta) for k in emb_descripciones}

    if calculo and (teoria or conceptos):
        eleccion, porque = ["teoria", "problemas"], "pide calcular y además nombra un concepto o ley"
    elif calculo:
        eleccion, porque = ["problemas"], "pide calcular: " + ", ".join(calculo[:3])
    elif teoria:
        eleccion, porque = ["teoria"], "pide una definición o explicación: " + ", ".join(teoria[:3])
    elif len(sims) == 2 and abs(sims["teoria"] - sims["problemas"]) >= 0.03:
        mejor = max(sims, key=sims.get)
        eleccion, porque = [mejor], "las descripciones de los libros: gana " + NOMBRES_LIBRO[mejor]
    else:
        eleccion, porque = ["teoria", "problemas"], "sin pistas claras: se miran los dos libros"
    usables = [k for k in eleccion if k in libros] or list(libros)
    return {"libros": usables, "pedidos": eleccion, "motivo": porque, "pistas_calculo": calculo,
            "pistas_teoria": teoria, "conceptos": conceptos,
            "similitud_descripcion": {NOMBRES_LIBRO[k]: round(v, 3) for k, v in sims.items()}}


def _tema(pregunta):
    return pregunta.strip().strip("¿?¡!. ").strip()


def buscar(pregunta, libros, claves, embedder, k_total=K_TOTAL, umbral=UMBRAL_RESPALDO):
    """FILTRO 2 (parte B): recupera hasta k_total pasajes con las habilidades de cada libro.

    Cada habilidad es una reformulación de la pregunta (concepto, ley, condiciones… /
    enunciado, procedimiento, comprobación). Un pasaje conserva su MEJOR puntuación y la
    habilidad que lo encontró. Con dos libros se reparte mitad y mitad, y si uno no tiene
    suficientes pasajes sobre el umbral, los puestos sobrantes pasan al otro.
    Devuelve (pasajes, falta_respaldo, mejor_puntuacion).
    """
    tema = _tema(pregunta)
    textos, indice = [], []
    for c in claves:
        for nombre, plantilla in HABILIDADES[c]:
            textos.append(plantilla.format(tema=tema))
            indice.append((c, nombre))
    vecs = embedder(textos, "consulta")
    candidatos, mejor_global = {}, 0.0
    for c in claves:
        libro = libros[c]
        cols = [i for i, (cc, _) in enumerate(indice) if cc == c]
        sims = libro.emb @ vecs[cols].T                       # (pasajes, habilidades)
        mejor_hab = sims.argmax(axis=1)
        mejor = sims.max(axis=1)
        mejor_global = max(mejor_global, float(mejor.max())) if len(mejor) else mejor_global
        orden = np.argsort(-mejor)[:k_total * 3]
        candidatos[c] = [dict(libro.pasajes[i], score=float(mejor[i]), skill=indice[cols[mejor_hab[i]]][1],
                              clave=c, etiqueta=etiqueta(libro.pasajes[i]))
                         for i in orden if mejor[i] >= umbral]
    cuota = k_total // len(claves) if claves else 0
    elegidos = {c: candidatos[c][:cuota] for c in claves}
    sobran = k_total - sum(len(v) for v in elegidos.values())
    for c in claves:                                           # reparto del sobrante
        extra = candidatos[c][len(elegidos[c]):len(elegidos[c]) + max(0, sobran)]
        elegidos[c] = elegidos[c] + extra
        sobran -= len(extra)
    pasajes = [p for c in claves for p in elegidos[c]]
    return pasajes, not pasajes, mejor_global


# ===========================================================================
# 7. CAPA 3 — IA con pasajes, y verificación de citas
# ===========================================================================
SYSTEM_BASE = (
    "ROL: eres un tutor de circuitos eléctricos para estudiantes principiantes.\n"
    "REGLAS:\n"
    "1. Responde SIEMPRE en español, con lenguaje claro y sencillo. Sé breve y no repitas la pregunta.\n"
    "2. Si piden teoría, nombra la ley o el teorema aplicable y da la fórmula con sus unidades.\n"
    "3. Si piden calcular, muestra los pasos numerados (Paso 1, Paso 2…), cada uno con sus unidades, y el resultado final.\n"
    "4. Si el mensaje trae un «CÁLCULO VERIFICADO EN PYTHON», sus números son correctos: úsalos tal cual, "
    "explica el procedimiento con ellos y NO calcules otros distintos.\n"
    "5. Si usas pasajes de dos libros, intégralos en una sola explicación coherente."
)
SYSTEM_CON_PASAJES = SYSTEM_BASE + (
    "\n6. Te daré PASAJES numerados con un id entre corchetes: [P1], [P2]… Apóyate SOLO en ellos y cita el id "
    "después de la idea que respalda, por ejemplo: «La tensión se mide en voltios [P2]».\n"
    "7. Nunca inventes capítulos, pasajes, páginas ni ids que no estén en la lista.\n"
    "8. Termina SIEMPRE con una línea final «Fuentes:» que liste los ids que usaste, por ejemplo «Fuentes: [P1], [P3]».\n"
    "9. Si los pasajes no bastan para responder, dilo con claridad en lugar de inventar."
)
SYSTEM_SIN_PASAJES = SYSTEM_BASE + (
    "\n6. IMPORTANTE: no se encontró ningún pasaje de los libros que respalde esta pregunta. Contesta con cuidado "
    "a partir de tu conocimiento general, di al comienzo que esta respuesta NO tiene respaldo en los libros "
    "cargados, y NO cites capítulos, pasajes ni páginas."
)


def construir_prompt(pregunta, pasajes, calculo=None):
    """Devuelve (system, prompt). Los pasajes van como bloques numerados [P1]… con su etiqueta citable.

    calculo: texto del «cálculo verificado en Python» (o None).
    """
    extra = f"\n\n{calculo}" if calculo else ""
    if not pasajes:
        return SYSTEM_SIN_PASAJES, f"{extra.strip()}\n\nPREGUNTA: {pregunta}".strip()
    bloques = "\n\n".join(f"[P{i}] ({p['etiqueta']})\n{p['texto']}" for i, p in enumerate(pasajes, 1))
    return SYSTEM_CON_PASAJES, (f"PASAJES (cita solo estos ids):\n\n{bloques}{extra}\n\n"
                                f"PREGUNTA: {pregunta}\n\nResponde paso a paso y termina con la línea «Fuentes:».")


RE_IDS = re.compile(r"\[\s*(P\d+(?:\s*[,;y]\s*P\d+)*)\s*\]", re.IGNORECASE)
RE_LINEA_FUENTES = re.compile(r"^(\s*\**Fuentes?\**\s*:\s*)(.*)$", re.IGNORECASE | re.MULTILINE)


def resolver_ids(texto, pasajes):
    """Cambia los ids del modelo ([P2], [P1, P3], «Fuentes: P1») por la etiqueta completa del pasaje.

    Un id que no existe se marca «[cita no verificada]». Devuelve (texto, usados, invalidos).
    """
    usados, invalidos = [], []

    def etiqueta_de(id_):
        i = int(id_[1:]) - 1
        if 0 <= i < len(pasajes):
            if pasajes[i]["etiqueta"] not in usados:
                usados.append(pasajes[i]["etiqueta"])
            return f"[{pasajes[i]['etiqueta']}]"
        invalidos.append(id_.upper())
        return _MARCA

    def en_corchetes(m):
        return " ".join(etiqueta_de(x.upper()) for x in re.findall(r"P\d+", m.group(1), re.IGNORECASE))

    texto = RE_IDS.sub(en_corchetes, texto)
    texto = RE_LINEA_FUENTES.sub(
        lambda m: m.group(1) + re.sub(r"\bP\d+\b", lambda x: etiqueta_de(x.group(0).upper()), m.group(2)), texto)
    return texto, usados, invalidos


def bloque_fuentes(pasajes):
    """Lista de fuentes armada con los pasajes recuperados (NO con texto del modelo)."""
    return ("\n\n**Fuentes consultadas** (pasajes recuperados de los libros):\n"
            + "\n".join(f"- {p['etiqueta']}" for p in pasajes))


_MARCA = "[cita no verificada]"
RE_CITA_COMPLETA = re.compile(
    r"\[?\s*(Teor[ií]a|Problemas)\s*[·•|,;-]\s*Cap(?:[ií]tulo|\.)?\s*(\d+)\s*[·•|,;-]\s*Pasaje\s*(\d+)\s*[·•|,;-]\s*"
    r"(?:p[áa]g(?:ina)?s?\.?|p\.)\s*(\d+)\s*\]?", re.IGNORECASE)
RE_CAP = re.compile(r"\bcap(?:[ií]tulo|\.)\s*(\d+)|\bcap\s+(\d+)", re.IGNORECASE)
RE_PASAJE = re.compile(r"\bpasajes?\s*(\d+)", re.IGNORECASE)
RE_PAR = re.compile(r"\bcap(?:[ií]tulo|\.)\s*(\d+)[^.\n\[\]\x00]{0,40}?\b(pasajes?|p[áa]g(?:ina|\.)?)\s*(\d+)", re.IGNORECASE)
RE_PAG = re.compile(r"\bp[áa]g(?:ina|inas|s)?\.?\s*(\d+)|\bp\.\s*(\d+)", re.IGNORECASE)


def verificar_citas(respuesta, pasajes):
    """Compara las citas de la respuesta con los pasajes recuperados.

    Las citas completas deben coincidir EXACTAMENTE (libro, capítulo, pasaje, página) con un pasaje
    dado; las parciales («Cap. 3», «Pasaje 12», «pág. 87») deben existir entre los pasajes dados.
    Las inventadas se marcan con «[cita no verificada]» (la completa se reemplaza).
    Devuelve {"texto", "verificadas", "eliminadas"}.
    """
    permitidos = {(normalizar(p["libro"]), p["capitulo"], p["pasaje"], p["pagina"]) for p in pasajes}
    caps = {p["capitulo"] for p in pasajes}
    pases = {p["pasaje"] for p in pasajes}
    pags = {p["pagina"] for p in pasajes}
    verificadas, eliminadas, guardadas = [], [], []

    def completa(m):
        clave = (normalizar(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)))
        if clave in permitidos:
            verificadas.append(m.group(0))
            guardadas.append(m.group(0))
            return f"\x00{len(guardadas) - 1}\x00"
        eliminadas.append(m.group(0))
        return _MARCA

    texto = RE_CITA_COMPLETA.sub(completa, respuesta)

    pares_pag = {(p["capitulo"], p["pagina"]) for p in pasajes}
    pares_pase = {(p["capitulo"], p["pasaje"]) for p in pasajes}

    def par(m):                       # «Cap. 3 … pág. 51»: la PAREJA debe existir en un mismo pasaje
        cap, tipo, num = int(m.group(1)), m.group(2).lower(), int(m.group(3))
        ok = (cap, num) in (pares_pase if tipo.startswith("pas") else pares_pag)
        if ok:
            verificadas.append(m.group(0))
            guardadas.append(m.group(0))
        else:
            eliminadas.append(m.group(0))
            guardadas.append(f"{m.group(0)} {_MARCA}")
        return f"\x00{len(guardadas) - 1}\x00"

    texto = RE_PAR.sub(par, texto)

    def parcial(valores):
        def f(m):
            num = int(next(g for g in m.groups() if g))
            if num in valores:
                verificadas.append(m.group(0))
                return m.group(0)
            eliminadas.append(m.group(0))
            return f"{m.group(0)} {_MARCA}"
        return f

    texto = RE_CAP.sub(parcial(caps), texto)
    texto = RE_PASAJE.sub(parcial(pases), texto)
    texto = RE_PAG.sub(parcial(pags), texto)
    texto = re.sub(r"\x00(\d+)\x00", lambda m: guardadas[int(m.group(1))], texto)
    return {"texto": texto, "verificadas": verificadas, "eliminadas": eliminadas}


# ===========================================================================
# 8. ORQUESTADOR
# ===========================================================================
def consultar(pregunta, libros, modelo, descripciones=None, umbral=UMBRAL_RESPALDO, k_total=K_TOTAL,
              embedder=None, generador=None):
    """Responde una pregunta paso a paso. Es un GENERADOR de eventos (dicts) para que la página
    muestre cada etapa con su cronómetro:

        {"evento": "etapa_ini", "etapa": "filtro" | "busqueda" | "espera" | "generacion"}
        {"evento": "etapa_fin", "etapa": ..., "segundos": float, "detalle": str}
        {"evento": "token", "texto": str}          (trozos de la respuesta de la IA)
        {"evento": "fin", "resultado": {...}}      (siempre el último)

    libros: dict clave -> Libro. descripciones: dict clave -> texto editable por el usuario.
    embedder/generador se pueden reemplazar (pruebas sin Ollama).
    El resultado trae: respuesta, respuesta_cruda, pasajes, fuentes, filtro1, filtro2, falta_respaldo,
    llm_llamado, citas, tiempos, notas.
    """
    embedder = embedder or embed
    generador = generador or generar_stream
    descripciones = descripciones or {}
    tiempos, notas = {}, []
    res = {"pregunta": pregunta, "modelo": modelo, "respuesta": "", "respuesta_cruda": "", "pasajes": [],
           "fuentes": [], "filtro1": None, "filtro2": None, "falta_respaldo": False, "llm_llamado": False,
           "calculo": None, "fuentes_agregadas": False,
           "citas": {"verificadas": [], "eliminadas": []}, "tiempos": tiempos, "notas": notas}

    # ---- Filtro 1 -----------------------------------------------------------
    yield {"evento": "etapa_ini", "etapa": "filtro"}
    t0 = time.perf_counter()
    emb_q, emb_anclas, emb_contraste = None, None, None
    try:
        emb_q = embedder([pregunta], "consulta")[0]
        emb_anclas = _embeddings_cacheados("anclas", FRASES_ANCLA, embedder)
        emb_contraste = _embeddings_cacheados("contraste", FRASES_CONTRASTE, embedder)
    except OllamaNoDisponible:
        emb_q = emb_anclas = emb_contraste = None
        notas.append("Ollama no respondió: el filtro temático usó solo vocabulario.")
    f1 = evaluar_tematica(pregunta, emb_q, emb_anclas, emb_contraste)
    res["filtro1"] = f1
    tiempos["filtro"] = time.perf_counter() - t0
    yield {"evento": "etapa_fin", "etapa": "filtro", "segundos": tiempos["filtro"],
           "detalle": ("Pasa: " if f1["aceptada"] else "Rechazada: ") + f1["motivo"]}
    if not f1["aceptada"]:
        res["respuesta"] = res["respuesta_cruda"] = RESPUESTA_FUERA_TEMA
        yield {"evento": "fin", "resultado": res}
        return

    # ---- Filtro 2 -----------------------------------------------------------
    yield {"evento": "etapa_ini", "etapa": "busqueda"}
    t0 = time.perf_counter()
    emb_desc = None
    if emb_q is not None and descripciones:
        try:
            claves_d = [k for k in libros if descripciones.get(k)]
            vs = embedder([descripciones[k] for k in claves_d], "consulta")
            emb_desc = {k: v for k, v in zip(claves_d, vs)}
        except OllamaNoDisponible:
            emb_desc = None
    f2 = seleccionar_libros(pregunta, libros, emb_q, emb_desc)
    res["filtro2"] = f2
    pasajes, falta, mejor = ([], True, 0.0)
    if f2["libros"]:
        pasajes, falta, mejor = buscar(pregunta, libros, f2["libros"], embedder, k_total, umbral)
    res.update(pasajes=pasajes, falta_respaldo=falta, fuentes=[p["etiqueta"] for p in pasajes])
    f2["mejor_puntuacion"] = mejor
    f2["umbral"] = umbral
    tiempos["busqueda"] = time.perf_counter() - t0
    yield {"evento": "etapa_fin", "etapa": "busqueda", "segundos": tiempos["busqueda"],
           "detalle": (f"{len(pasajes)} pasaje(s) de " + " y ".join(NOMBRES_LIBRO[k] for k in f2["libros"]))
           if pasajes else f"Sin respaldo en los libros (mejor similitud {mejor:.2f} < {umbral})"}

    # ---- Capa 3: IA ---------------------------------------------------------
    calculo = calculos.divisor_thevenin(pregunta)         # cálculo verificado en Python (solo si aplica)
    res["calculo"] = calculo
    system, prompt = construir_prompt(pregunta, pasajes, calculo["texto"] if calculo else None)
    res["llm_llamado"] = True
    yield {"evento": "etapa_ini", "etapa": "espera"}
    t0 = time.perf_counter()
    partes, primero = [], True
    for trozo in generador(modelo, system, prompt):
        if primero:
            primero = False
            tiempos["espera"] = time.perf_counter() - t0
            yield {"evento": "etapa_fin", "etapa": "espera", "segundos": tiempos["espera"], "detalle": modelo}
            yield {"evento": "etapa_ini", "etapa": "generacion"}
            t0 = time.perf_counter()
        partes.append(trozo)
        yield {"evento": "token", "texto": trozo}
    if primero:                                       # el modelo no dijo nada
        tiempos["espera"] = time.perf_counter() - t0
        yield {"evento": "etapa_fin", "etapa": "espera", "segundos": tiempos["espera"], "detalle": modelo}
    else:
        tiempos["generacion"] = time.perf_counter() - t0
        yield {"evento": "etapa_fin", "etapa": "generacion", "segundos": tiempos["generacion"],
               "detalle": f"{len(''.join(partes))} caracteres"}
    cruda = "".join(partes).strip()
    texto, _, ids_malos = resolver_ids(cruda, pasajes)          # [P2] -> etiqueta completa del pasaje
    ver = verificar_citas(texto, pasajes)
    texto, verificadas, eliminadas = ver["texto"], ver["verificadas"], ver["eliminadas"] + ids_malos
    if pasajes and not verificadas:                              # el modelo no citó nada válido: fuentes deterministas
        texto += bloque_fuentes(pasajes)
        res["fuentes_agregadas"] = True
    res.update(respuesta_cruda=cruda, respuesta=texto, citas={"verificadas": verificadas, "eliminadas": eliminadas})
    yield {"evento": "fin", "resultado": res}
