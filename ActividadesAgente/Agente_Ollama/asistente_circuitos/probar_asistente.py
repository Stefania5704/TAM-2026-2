"""
Prueba por consola del asistente de circuitos (sin Streamlit).

    python asistente_circuitos/probar_asistente.py                      # usa tus PDFs de Descargas si existen
    python asistente_circuitos/probar_asistente.py --teoria A.pdf --problemas B.pdf --modelo llama3.2:1b
    python asistente_circuitos/probar_asistente.py --solo-filtros       # solo los dos filtros (no llama a la IA)
    python asistente_circuitos/probar_asistente.py --estricto           # un error del modelo pequeño es fallo (no aviso)
    python asistente_circuitos/probar_asistente.py --medir-frio         # además mide la espera con el modelo frío y caliente

Qué hace: (1) prepara los índices (si ya existen en asistente_circuitos/indices/, los reutiliza y NO repite
el OCR), (2) lanza 3 preguntas de prueba, (3) imprime respuesta, pasajes y tiempos por etapa, y
(4) comprueba: la pregunta fuera de tema responde EXACTAMENTE «No tengo datos de esa información» sin llamar
a la IA, y el equivalente de Thévenin del divisor da Vth = 8 V y Rth ≈ 2,67 kΩ (calculado aquí con Python;
lo que diga el modelo se informa aparte, con honestidad), y (5) mide el filtro 1 con un conjunto etiquetado de
preguntas de circuitos y ajenas (sección «Filtros»: imprime la distribución real de similitudes).
Libros por defecto: teoría = «Fundamentos de Circuitos Electricos.pdf» (Descargas) si existe, si no LibroCircuitos.pdf;
problemas = LibroEjerciciosCircuitos.pdf; si faltan, PDFs de prueba generados.
"""
import argparse
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from asistente_circuitos import asistente as A  # noqa: E402
from asistente_circuitos import calculos  # noqa: E402

PREGUNTA_1 = "qué es tensión"
PREGUNTA_2 = "Calcula el equivalente de Thévenin visto desde R2 de un divisor con Vs = 12 V, R1 = 4 kΩ y R2 = 8 kΩ"
PREGUNTA_3 = "¿cuál es la capital de Francia?"

avisos, fallos = [], []


def comprobar(condicion, mensaje, estricto_solo=False):
    """Registra un fallo (o un aviso si solo importa con --estricto)."""
    print(("  [ok] " if condicion else ("  [AVISO] " if estricto_solo else "  [FALLO] ")) + mensaje)
    if not condicion:
        (avisos if estricto_solo else fallos).append(mensaje)


def rutas_por_defecto(args):
    hallados = A.pdfs_en_descargas()
    prueba = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pdfs_prueba")

    def elegir(clave):
        v = A.pdf_por_defecto(clave, hallados)
        return hallados[v] if v else None

    teoria = args.teoria or elegir("teoria")
    problemas = args.problemas or elegir("problemas")
    if not teoria or not problemas:
        if not os.path.exists(os.path.join(prueba, "teoria_prueba.pdf")):
            from asistente_circuitos import crear_pdfs_prueba
            os.makedirs(prueba, exist_ok=True)
            crear_pdfs_prueba.crear_pdf(os.path.join(prueba, "teoria_prueba.pdf"),
                                        crear_pdfs_prueba.TEORIA, crear_pdfs_prueba.RASTER_TEORIA)
            crear_pdfs_prueba.crear_pdf(os.path.join(prueba, "problemas_prueba.pdf"),
                                        crear_pdfs_prueba.PROBLEMAS, crear_pdfs_prueba.RASTER_PROBLEMAS)
        teoria = teoria or os.path.join(prueba, "teoria_prueba.pdf")
        problemas = problemas or os.path.join(prueba, "problemas_prueba.pdf")
    return teoria, problemas


def progreso_consola(fase, hecho, total, mensaje=""):
    print(f"\r    {fase}: {hecho}/{total} {mensaje[:40]:<40}", end="", flush=True)
    if hecho >= total:
        print()


def imprimir_resumen(libro):
    s = libro.stats
    origen = "índice ya existente (sin recalcular)" if libro.desde_cache else "índice creado ahora"
    print(f"  {libro.nombre}: {libro.nombre_pdf} -> {s['paginas']} páginas, {s['capitulos']} capítulos, "
          f"{s['pasajes']} pasajes, {s['paginas_ocr']} páginas con OCR"
          + (f", {s['problemas']} problemas numerados" if s.get("problemas") else "") + f" — {origen}")
    inicio = {}
    for p in libro.pasajes:
        if p["capitulo"] > 0:
            inicio[p["capitulo"]] = min(inicio.get(p["capitulo"], 10 ** 6), p["pagina"])
    if s["capitulos"]:
        print("    capítulo:página de inicio -> " + ", ".join(f"{c}:{pg}" for c, pg in sorted(inicio.items())))
    else:
        print("    (sin capítulos: libro de problemas numerados; las citas usan «Cap. 1» y cada pasaje conoce su problema)")


def preparar_ollama(solo_filtros, modelo):
    """Devuelve (hay_ollama, hay_embeddings, modelo_elegido). Sale con mensaje claro si hace falta."""
    if not A.ollama_disponible():
        print("Ollama no responde. Enciéndelo con:  ollama serve   (o: sudo systemctl start ollama)")
        if not solo_filtros:
            sys.exit(2)
        return False, False, None
    modelos = A.listar_modelos()
    hay_emb = A.embeddings_instalado()
    if not hay_emb:
        print(f"Falta el modelo de embeddings:  ollama pull {A.MODELO_EMBED}")
        if not solo_filtros:
            sys.exit(2)
    elegido = modelo or A.modelo_por_defecto(modelos)
    if not elegido and not solo_filtros:
        print("No hay ningún modelo de chat instalado:  ollama pull qwen2.5:1.5b   (o llama3.2:1b)")
        sys.exit(2)
    return True, hay_emb, elegido


# Conjunto etiquetado para calibrar el filtro 1 (esperado True = pregunta de circuitos).
CASOS_TEMA = [(q, True) for q in [
    "qué es tensión", "qué es un nodo", "ley de Ohm", "qué es una malla", "teorema de Norton",
    "calcula la corriente en R1", "calcula la corriente que circula por R1 si Vs = 10 V y R1 = 2 kΩ",
    "cómo se aplica la ley de Kirchhoff de corrientes", "qué es un divisor de tensión",
    "para qué sirve el teorema de superposición", "cómo calculo la resistencia equivalente de dos resistencias en paralelo",
    "qué es la potencia eléctrica", "diferencia entre corriente alterna y continua", "qué es un capacitor",
    "cómo funciona un inductor", "qué es la impedancia", "análisis de mallas paso a paso", "qué es un circuito RC",
    "explica el teorema de Thévenin", "qué es la resistencia eléctrica", "qué es una fuente de corriente",
    "cuánto vale la potencia disipada por una resistencia de 100 Ω con 5 V", "qué es un amplificador operacional",
    "condiciones para aplicar análisis nodal", "qué es un fasor", "tensión", "corriente eléctrica",
    "resistencias en serie", "qué es una fuente de tensión", "cómo se mide la corriente en un circuito"]] + \
    [(q, False) for q in [
    "¿cuál es la capital de Francia?", "receta de tortilla de patatas", "quién ganó el mundial de fútbol de 2014",
    "historia del imperio romano", "cómo programar un bucle for en Python", "cómo bajar la tensión arterial",
    "tensión muscular en el cuello", "cómo manejar la tensión emocional", "qué es la corriente del Golfo en el mar",
    "quién escribió Don Quijote", "cómo se calcula la derivada de x al cuadrado", "qué tiempo hará mañana",
    "cómo cuidar a un perro", "dame consejos para dormir mejor", "qué es la fotosíntesis",
    "cómo hacer una página web con HTML", "cuál es el mejor equipo de baloncesto", "resistencia al cambio en una empresa",
    "carga de trabajo del equipo", "la potencia militar de un país", "fuente de información confiable para una tesis",
    "cuántos habitantes tiene Colombia", "traduce hello al español", "qué es la inflación",
    "cuál es la mejor película del año", "cómo se hace una tabla en Excel", "frecuencia cardíaca normal",
    "cómo entreno para correr un maratón", "capital de Colombia", "qué es una malla de pescar"]]


def probar_filtros(hay_emb):
    """Filtro 1 con el conjunto etiquetado (CASOS_TEMA), distribución real de similitudes, y filtro 2 (pistas)."""
    print("\n== Filtros (sin llamar a la IA) ==")
    anclas = contraste = None
    if hay_emb:
        anclas, contraste = A.anclas_embeddings(), A.contraste_embeddings()
        t0 = time.perf_counter()
        qs = A.embed([q for q, _ in CASOS_TEMA], "consulta")
        print(f"  ({len(CASOS_TEMA)} preguntas embebidas en {time.perf_counter() - t0:.1f} s)")
    else:
        qs = [None] * len(CASOS_TEMA)
        print("  (sin embeddings: el filtro 1 usa solo el vocabulario)")
    aciertos, fallos_caso = 0, []
    sims = {True: [], False: []}
    for (q, esperado), eq in zip(CASOS_TEMA, qs):
        d = A.evaluar_tematica(q, eq, anclas, contraste)
        if d["similitud"] is not None:
            sims[esperado].append((d["similitud"], q))
        ok = d["aceptada"] == esperado
        aciertos += ok
        sim = f"{d['similitud']:.2f}" if d["similitud"] is not None else "—"
        mar = f" margen {d['margen']:+.2f}" if d["margen"] is not None else ""
        print(f"  {'ok ' if ok else 'MAL'} esperado {'PASA   ' if esperado else 'RECHAZA'} -> "
              f"{'PASA   ' if d['aceptada'] else 'RECHAZA'} sim {sim}{mar}  «{q[:55]}»")
        if not ok:
            fallos_caso.append(q)
    n = len(CASOS_TEMA)
    print(f"  Exactitud del filtro 1: {aciertos}/{n} = {100 * aciertos / n:.0f} %")
    if hay_emb:
        print(f"  Similitud con anclas (sin umbrales): circuitos mín {min(sims[True])[0]:.3f} «{min(sims[True])[1]}», "
              f"máx {max(sims[True])[0]:.3f}; ajenas mín {min(sims[False])[0]:.3f}, máx {max(sims[False])[0]:.3f} "
              f"«{max(sims[False])[1]}»")
        print(f"  Umbrales: tema {A.UMBRAL_TEMA}, estricto {A.UMBRAL_TEMA_ESTRICTO}, ambiguo {A.UMBRAL_AMBIGUO}, "
              f"margen {A.MARGEN_CONTRASTE}")
    comprobar(aciertos == n, f"filtro 1: {n} preguntas etiquetadas, todas bien clasificadas"
              + (f" (fallan: {fallos_caso})" if fallos_caso else ""))
    sel = A.seleccionar_libros
    falsos = {"teoria": None, "problemas": None}
    comprobar(sel(PREGUNTA_1, falsos)["libros"] == ["teoria"], "filtro 2: «qué es tensión» -> solo Teoría")
    comprobar(sel(PREGUNTA_2, falsos)["libros"] == ["teoria", "problemas"],
              "filtro 2: Thévenin numérico -> Teoría y Problemas")


def contenido_thevenin(texto):
    """¿La respuesta menciona 8 V y ~2,67 kΩ?"""
    ocho = re.search(r"(?<![\d.,])8(?:[.,]0+)?\s*(?:V\b|voltios?)", texto) is not None
    rth = re.search(r"2[.,]6(?:6|7)\d*\s*(?:k|kΩ|kohm|kilo)|2[.,]6(?:6|7)\d*\s*(?:Ω|ohm)|\b266[67]\b", texto,
                    re.IGNORECASE) is not None
    return ocho, rth


def correr(pregunta, libros, modelo, umbral, contador, descripciones=None):
    print(f"\n>>> {pregunta}")
    gen = A.generar_stream

    def generador_contado(*a):
        contador["llamadas"] += 1
        return gen(*a)

    resultado, en_tokens = None, False
    for ev in A.consultar(pregunta, libros, modelo, descripciones, umbral=umbral, generador=generador_contado):
        if ev["evento"] == "etapa_ini":
            print(f"  · {ev['etapa']}…", flush=True)
        elif ev["evento"] == "etapa_fin":
            print(f"  ✓ {ev['etapa']}: {ev['segundos']:.2f} s — {ev['detalle']}")
        elif ev["evento"] == "token":
            if not en_tokens:
                print("  Respuesta (en directo):\n  ", end="")
                en_tokens = True
            print(ev["texto"], end="", flush=True)
        elif ev["evento"] == "fin":
            resultado = ev["resultado"]
    if en_tokens:
        print()
    r = resultado
    print(f"  Filtro 1: {'pasa' if r['filtro1']['aceptada'] else 'rechaza'} — {r['filtro1']['motivo']}"
          + (f" (similitud {r['filtro1']['similitud']:.2f})" if r["filtro1"]["similitud"] is not None else ""))
    if r["filtro2"]:
        print(f"  Filtro 2: libros {r['filtro2']['libros']} — {r['filtro2']['motivo']}; "
              f"mejor similitud {r['filtro2']['mejor_puntuacion']:.2f} (umbral {umbral})")
    for p in r["pasajes"]:
        print(f"    {p['score']:.2f}  {p['skill']:<28} {p['etiqueta']}")
    if r["calculo"]:
        print("  Cálculo verificado en Python: " + r["calculo"]["resumen"])
    if r["llm_llamado"]:
        print(f"  Citas verificadas: {r['citas']['verificadas']}  eliminadas: {r['citas']['eliminadas']}"
              + ("  (se añadió el bloque «Fuentes consultadas»)" if r["fuentes_agregadas"] else ""))
        print("  Respuesta final:\n  " + r["respuesta"].replace("\n", "\n  "))
    else:
        print("  Respuesta final: " + r["respuesta"])
    print("  Tiempos: " + ", ".join(f"{k} {v:.2f} s" for k, v in r["tiempos"].items()))
    return r


def preparar_libros(args):
    teoria, problemas = rutas_por_defecto(args)
    print(f"Teoría:    {teoria}\nProblemas: {problemas}\n\n== Índices ==")
    libros = {}
    for clave, ruta in (("teoria", teoria), ("problemas", problemas)):
        print(f"  Preparando {A.NOMBRES_LIBRO[clave]}…")
        t0 = time.perf_counter()
        try:
            libros[clave] = A.indexar_libro(ruta, clave, progreso_consola, hilos=args.hilos)
        except A.OCRNoDisponible as e:
            print("  " + str(e))
            sys.exit(2)
        libros[clave].descripcion = A.DESCRIPCION_TEORIA if clave == "teoria" else A.DESCRIPCION_PROBLEMAS
        imprimir_resumen(libros[clave])
        print(f"    tiempo: {time.perf_counter() - t0:.1f} s")
    return libros


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teoria", help="PDF del libro de teoría")
    ap.add_argument("--problemas", help="PDF del libro de problemas resueltos")
    ap.add_argument("--modelo", help="modelo de chat de Ollama (por defecto qwen2.5:1.5b o llama3.2:1b)")
    ap.add_argument("--umbral", type=float, default=A.UMBRAL_RESPALDO, help="similitud mínima de un pasaje")
    ap.add_argument("--hilos", type=int, default=4, help="páginas de OCR en paralelo")
    ap.add_argument("--solo-filtros", action="store_true", help="solo prueba los filtros (no indexa ni usa la IA)")
    ap.add_argument("--estricto", action="store_true", help="si el modelo falla el cálculo de Thévenin, fallar")
    ap.add_argument("--medir-frio", action="store_true", help="mide la espera con el modelo descargado (frío) y cargado (caliente)")
    args = ap.parse_args()

    hay_ollama, hay_emb, modelo = preparar_ollama(args.solo_filtros, args.modelo)
    try:
        ejecutar(args, hay_emb, modelo)
    except A.OllamaNoDisponible as e:            # mensaje corto, sin traceback
        print(f"\n[ERROR] {e.mensaje} Prueba:  " + "  |  ".join(e.comandos))
        sys.exit(2)

    print("\nResumen:", "TODO BIEN" if not fallos else f"{len(fallos)} fallo(s)",
          f"| {len(avisos)} aviso(s) del modelo (no es un error del código)" if avisos else "")
    for f in fallos:
        print("  fallo:", f)
    for a in avisos:
        print("  aviso:", a)
    sys.exit(1 if fallos else 0)


def ejecutar(args, hay_emb, modelo):
    if args.solo_filtros:
        probar_filtros(hay_emb)
        return
    print(f"Modelo de chat: {modelo}")
    libros = preparar_libros(args)
    desc = {k: l.descripcion for k, l in libros.items()}
    print("\n== Preguntas ==")
    t0 = time.perf_counter()
    pre = A.precalentar(modelo)
    print(f"  (precalentar modelos en memoria: {pre:.1f} s; keep_alive {A.KEEP_ALIVE})")
    contador = {"llamadas": 0}

    # --- 1. teoría ---------------------------------------------------------------------------
    r1 = correr(PREGUNTA_1, libros, modelo, args.umbral, contador, desc)
    comprobar(r1["filtro1"]["aceptada"] and bool(r1["respuesta"]), "«qué es tensión» pasa el filtro y obtiene respuesta")
    comprobar(bool(r1["pasajes"]) and all(p["libro"] == "Teoría" for p in r1["pasajes"]),
              "«qué es tensión»: se usaron pasajes del libro de Teoría")
    comprobar(bool(r1["citas"]["verificadas"]) or "Fuentes consultadas" in r1["respuesta"],
              "«qué es tensión»: la respuesta trae citas verificadas o el bloque de fuentes")

    # --- 2. Thévenin ---------------------------------------------------------------------------
    calc = calculos.divisor_thevenin(PREGUNTA_2)
    vth, rth = calc["resultado"]["Vth"], calc["resultado"]["Rth"]
    print(f"\n(Python) Vth = {vth:.3f} V, Rth = {rth:.1f} ohm = {rth / 1000:.3f} kohm")
    print("(Python) " + calc["interpretacion"])
    print(f"(Python) lectura literal alternativa (R2 retirada): Vth = {calc['alternativa']['Vth']:.1f} V, "
          f"Rth = {calc['alternativa']['Rth'] / 1000:.1f} kohm")
    comprobar(abs(vth - 8) < 1e-9 and abs(rth / 1000 - 2.6667) < 1e-3, "Python: Vth = 8 V y Rth = 2,667 kΩ (divisor visto en la salida)")
    antes = contador["llamadas"]
    r2 = correr(PREGUNTA_2, libros, modelo, args.umbral, contador, desc)
    comprobar(contador["llamadas"] == antes + 1, "Thévenin: la IA se llamó una vez")
    comprobar(bool(r2["calculo"]) and abs(r2["calculo"]["resultado"]["Vth"] - 8) < 1e-9,
              "Thévenin: la interfaz recibe el «cálculo verificado en Python» (Vth = 8 V)")
    ocho, r_th = contenido_thevenin(r2["respuesta"])
    print(f"  Lo que dijo el modelo: {'SÍ' if ocho else 'NO'} menciona 8 V; {'SÍ' if r_th else 'NO'} menciona 2,67 kΩ")
    comprobar(ocho, f"la respuesta del modelo {'contiene' if ocho else 'NO contiene'} Vth = 8 V", estricto_solo=not args.estricto)
    comprobar(r_th, f"la respuesta del modelo {'contiene' if r_th else 'NO contiene'} Rth ≈ 2,67 kΩ",
              estricto_solo=not args.estricto)

    # --- 3. fuera de tema ----------------------------------------------------------------------
    antes = contador["llamadas"]
    r3 = correr(PREGUNTA_3, libros, modelo, args.umbral, contador, desc)
    comprobar(r3["respuesta"] == A.RESPUESTA_FUERA_TEMA, "fuera de tema: respuesta EXACTA «No tengo datos de esa información»")
    comprobar(contador["llamadas"] == antes and not r3["llm_llamado"], "fuera de tema: NO se llamó a la IA")
    print(f"\nTiempo de las 3 preguntas (modelos ya calientes): {time.perf_counter() - t0:.1f} s")

    if args.medir_frio:
        print("\n== Espera: modelo frío vs caliente ==")
        A.descargar_modelo(modelo)
        time.sleep(3)
        frio = correr(PREGUNTA_1, libros, modelo, args.umbral, contador, desc)["tiempos"]
        caliente = correr(PREGUNTA_1, libros, modelo, args.umbral, contador, desc)["tiempos"]
        print(f"  espera FRÍO {frio['espera']:.1f} s  vs  CALIENTE {caliente['espera']:.1f} s "
              f"(generación {frio.get('generacion', 0):.1f} s vs {caliente.get('generacion', 0):.1f} s)")
    probar_filtros(hay_emb)


if __name__ == "__main__":
    main()
