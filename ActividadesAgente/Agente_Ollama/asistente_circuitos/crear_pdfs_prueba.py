"""
Crea dos PDFs pequeños de prueba en asistente_circuitos/pdfs_prueba/:

    teoria_prueba.pdf      3 capítulos de teoría (tensión, Ohm, Kirchhoff, Thévenin…)
    problemas_prueba.pdf   3 capítulos de problemas resueltos (enunciado, procedimiento, comprobación)

Una página de cada PDF es una IMAGEN de texto con un poco de ruido (como un escaneo), para
probar el OCR. Uso:  python asistente_circuitos/crear_pdfs_prueba.py
"""
import io
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfgen import canvas

AQUI = os.path.dirname(os.path.abspath(__file__))
SALIDA = os.path.join(AQUI, "pdfs_prueba")
FUENTE_TTF = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

# Cada página es una lista de bloques ("h" = encabezado, "t" = título, "p" = párrafo).
TEORIA = [
    # --- Preliminares (capítulo 0) ---
    [("t", "Fundamentos de circuitos eléctricos (libro de prueba)"),
     ("p", "Este libro de prueba resume los conceptos básicos del análisis de circuitos. Sirve para "
           "comprobar que el asistente encuentra capítulos, pasajes y páginas. Los números de página "
           "citados son los del archivo PDF."),
     ("p", "Contenido: capítulo 1, conceptos básicos (tensión, corriente, resistencia y potencia); "
           "capítulo 2, leyes de Ohm y de Kirchhoff; capítulo 3, teoremas de circuitos (superposición, "
           "Thévenin y Norton).")],
    # --- Capítulo 1 ---
    [("h", "CAPÍTULO 1"), ("t", "Conceptos básicos"),
     ("p", "La tensión eléctrica, también llamada voltaje, es la diferencia de potencial entre dos puntos "
           "de un circuito. Se mide en voltios (V). Analogía: la tensión es como la diferencia de altura "
           "entre dos depósitos de agua; cuanto mayor es la altura, más ganas tiene el agua de bajar."),
     ("p", "La corriente eléctrica es la cantidad de carga que pasa por un punto en cada segundo. Se mide "
           "en amperios (A). Siguiendo la analogía del agua, la corriente es el caudal que circula por la "
           "tubería. Un amperio equivale a un culombio de carga por segundo."),
     ("p", "La resistencia eléctrica mide cuánto se opone un material al paso de la corriente. Se mide en "
           "ohmios. Una resistencia grande es como una tubería muy angosta: deja pasar poca corriente. "
           "Un resistor es el componente que se fabrica para tener un valor de resistencia conocido.")],
    [("p", "La potencia eléctrica es la rapidez con que un elemento consume o entrega energía. Se mide en "
           "vatios (W) y se calcula como P = V · I, es decir, tensión por corriente. Un resistor convierte "
           "esa potencia en calor, por lo que también vale P = I² · R y P = V² / R."),
     ("p", "Un nodo es un punto donde se unen dos o más elementos del circuito. Una malla es cualquier "
           "camino cerrado que se puede recorrer sin pasar dos veces por el mismo nodo. Conocer los nodos y "
           "las mallas es necesario para aplicar las leyes de Kirchhoff."),
     ("p", "Una fuente de tensión ideal mantiene una tensión fija entre sus terminales sin importar la "
           "corriente. Una fuente de corriente ideal entrega una corriente fija sin importar la tensión.")],
    # --- Capítulo 2 ---
    [("h", "CAPÍTULO 2"), ("t", "Leyes de Ohm y de Kirchhoff"),
     ("p", "Ley de Ohm: la tensión entre los extremos de un resistor es proporcional a la corriente que lo "
           "atraviesa, V = I · R. Condición de aplicación: el material es óhmico, es decir, su resistencia "
           "no cambia con la tensión ni con la corriente (a temperatura constante)."),
     ("p", "Ley de Kirchhoff de las corrientes (LCK): la suma de las corrientes que entran a un nodo es "
           "igual a la suma de las que salen. Analogía: en una unión de tuberías no se acumula agua, todo "
           "lo que entra sale."),
     ("p", "Ley de Kirchhoff de las tensiones (LTK): la suma algebraica de las tensiones alrededor de una "
           "malla cerrada es cero. Analogía: si subes y bajas una montaña y regresas al punto de partida, "
           "la suma de las subidas y bajadas es cero.")],
    [("p", "Divisor de tensión: dos resistores R1 y R2 en serie conectados a una fuente Vs reparten la "
           "tensión. La tensión sobre R2 es V2 = Vs · R2 / (R1 + R2). Condición de aplicación: la carga "
           "conectada en la salida no debe consumir corriente apreciable, o hay que tenerla en cuenta."),
     ("p", "Resistencias en serie se suman: R = R1 + R2. En paralelo, el inverso de la resistencia "
           "equivalente es la suma de los inversos: 1/R = 1/R1 + 1/R2. Para dos resistores en paralelo, "
           "R = R1 · R2 / (R1 + R2)."),
     ("p", "Divisor de corriente: en dos resistores en paralelo, la corriente se reparte de forma "
           "inversamente proporcional a su resistencia; por el resistor más pequeño pasa más corriente.")],
    # --- Capítulo 3 ---
    [("h", "CAPÍTULO 3"), ("t", "Teoremas de circuitos"),
     ("p", "Teorema de superposición: en un circuito lineal con varias fuentes, la respuesta total es la "
           "suma de las respuestas a cada fuente por separado, apagando las demás. Para apagar una fuente "
           "de tensión se la reemplaza por un cortocircuito; una fuente de corriente se reemplaza por un "
           "circuito abierto. Condición: solo vale para circuitos lineales, y no sirve para calcular "
           "potencia directamente."),
     ("p", "Los teoremas de Thévenin y de Norton permiten reemplazar una parte compleja de un circuito por "
           "algo muy simple, como cambiar un mapa enorme por una sola flecha que dice cómo llegar.")],
    [("t", "Teorema de Thévenin"),
     ("p", "Teorema de Thévenin: cualquier circuito lineal visto desde dos terminales equivale a una fuente "
           "de tensión Vth en serie con una resistencia Rth. Vth es la tensión en circuito abierto entre "
           "los terminales. Rth es la resistencia vista desde los terminales con las fuentes independientes "
           "apagadas (tensiones en cortocircuito, corrientes en circuito abierto)."),
     ("p", "Condiciones de aplicación: el circuito debe ser lineal; la carga se retira para calcular Vth y "
           "Rth y se vuelve a conectar al equivalente. Ejemplo: un divisor con Vs, R1 y R2 visto desde el "
           "nodo de salida tiene Vth = Vs · R2 / (R1 + R2) y Rth = R1 en paralelo con R2.")],
    [("t", "Teorema de Norton"),
     ("p", "Teorema de Norton: el mismo circuito lineal equivale a una fuente de corriente IN en paralelo "
           "con la resistencia RN. Se cumple RN = Rth e IN = Vth / Rth. La corriente de Norton es la "
           "corriente de cortocircuito entre los terminales. Condición: el circuito debe ser lineal y "
           "tener un equivalente de Thévenin con Rth distinta de cero.")],
]
RASTER_TEORIA = {7}     # índice (desde 0) de la página que se dibuja como imagen escaneada

PROBLEMAS = [
    [("t", "Problemas resueltos de circuitos (libro de prueba)"),
     ("p", "Cada problema trae tres partes: enunciado, procedimiento paso a paso y comprobación del "
           "resultado. Los números de página citados son los del archivo PDF.")],
    # --- Capítulo 1 ---
    [("h", "CAPÍTULO 1"), ("t", "Ley de Ohm y potencia"),
     ("p", "Problema 1.1. Enunciado: por un resistor de 2 kohm circula una corriente de 5 mA. Calcula la "
           "tensión entre sus terminales y la potencia que disipa."),
     ("p", "Procedimiento: se usa la ley de Ohm, V = I · R = 0,005 A · 2000 ohm = 10 V. La potencia es "
           "P = V · I = 10 V · 0,005 A = 0,05 W, es decir, 50 mW."),
     ("p", "Comprobación: con P = I² · R = (0,005)² · 2000 = 0,05 W, el mismo valor. Los dos caminos "
           "coinciden, así que el resultado es correcto.")],
    [("p", "Problema 1.2. Enunciado: una fuente de 9 V alimenta dos resistores en serie, R1 = 1 kohm y "
           "R2 = 2 kohm. Halla la corriente del circuito."),
     ("p", "Procedimiento: la resistencia total es R = 1 kohm + 2 kohm = 3 kohm. La corriente es "
           "I = V / R = 9 V / 3000 ohm = 3 mA."),
     ("p", "Comprobación: la tensión sobre R1 es 3 V y sobre R2 es 6 V; juntas suman 9 V, igual que la "
           "fuente.")],
    # --- Capítulo 2 ---
    [("h", "CAPÍTULO 2"), ("t", "Leyes de Kirchhoff"),
     ("p", "Problema 2.1. Enunciado: a un nodo llegan 5 A y 3 A, y sale una corriente I1 hacia una rama. "
           "Además sale otra corriente I2 = 2 A. Determina I1."),
     ("p", "Procedimiento: por la ley de Kirchhoff de las corrientes, lo que entra es igual a lo que sale: "
           "5 A + 3 A = I1 + 2 A, entonces I1 = 6 A."),
     ("p", "Comprobación: entran 8 A y salen 6 A + 2 A = 8 A. El nodo queda balanceado.")],
    [("p", "Problema 2.2. Enunciado: en una malla con una fuente de 12 V y tres resistores en serie de "
           "1 ohm, 2 ohm y 3 ohm, calcula la caída de tensión en cada resistor."),
     ("p", "Procedimiento: R = 6 ohm e I = 12 V / 6 ohm = 2 A. Las caídas son 2 V, 4 V y 6 V."),
     ("p", "Comprobación: por la ley de Kirchhoff de las tensiones, 2 V + 4 V + 6 V = 12 V, que es la "
           "tensión de la fuente.")],
    # --- Capítulo 3 ---
    [("h", "CAPÍTULO 3"), ("t", "Equivalentes de Thévenin"),
     ("p", "Problema 3.1. Enunciado: un divisor de tensión tiene una fuente Vs = 12 V, R1 = 4 kohm y "
           "R2 = 8 kohm, con R2 conectada a tierra. Calcula el equivalente de Thévenin visto desde el "
           "nodo de salida, donde se conectaría la carga."),
     ("p", "Procedimiento: la tensión de Thévenin es la tensión en circuito abierto, "
           "Vth = Vs · R2 / (R1 + R2) = 12 V · 8 / 12 = 8 V. Para la resistencia se apaga la fuente "
           "(cortocircuito) y quedan R1 y R2 en paralelo: Rth = (4 kohm · 8 kohm) / (4 kohm + 8 kohm) "
           "= 2,67 kohm.")],
    [("p", "Comprobación del problema 3.1: si se conecta una carga de 2,67 kohm al equivalente, la "
           "tensión de la carga debe ser la mitad de Vth, es decir, 4 V. Con el divisor original y la "
           "misma carga el resultado es igual, así que el equivalente (8 V en serie con 2,67 kohm) es "
           "correcto.")],
    [("t", "Problema 3.2 y su solución"),
     ("p", "Problema 3.2. Enunciado: una fuente de 10 V con un resistor de 1 kohm en serie alimenta "
           "una carga RL. Halla el equivalente de Norton visto desde la carga."),
     ("p", "Procedimiento: Vth = 10 V y Rth = 1 kohm, entonces RN = 1 kohm e IN = 10 V / 1 kohm = 10 mA. "
           "Comprobación: IN · RN = 10 V, que coincide con Vth.")],
]
RASTER_PROBLEMAS = {7}  # el Problema 3.2 se dibuja como imagen escaneada


def _fuente(tam):
    try:
        return ImageFont.truetype(FUENTE_TTF, tam)
    except OSError:
        return ImageFont.load_default(size=tam)


def _pagina_como_imagen(bloques, semilla):
    """Dibuja los bloques de texto sobre una imagen y le agrega ruido leve (aspecto de escaneo)."""
    ancho, alto = 1240, 1754                       # A4 a ~150 dpi
    img = Image.new("L", (ancho, alto), 250)
    d = ImageDraw.Draw(img)
    y = 120
    for estilo, texto in bloques:
        f = _fuente(46 if estilo in ("h", "t") else 30)
        lineas = []
        for parrafo in texto.split("\n"):
            palabras, actual = parrafo.split(), ""
            for w in palabras:
                prueba = (actual + " " + w).strip()
                if d.textlength(prueba, font=f) <= ancho - 220:
                    actual = prueba
                else:
                    lineas.append(actual)
                    actual = w
            lineas.append(actual)
        for l in lineas:
            d.text((110, y), l, font=f, fill=20)
            y += int(f.size * 1.5)
        y += 28
    rng = np.random.default_rng(semilla)
    arr = np.asarray(img, dtype=np.float32) + rng.normal(0, 7, (alto, ancho))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _pagina_vectorial(c, bloques):
    ancho, alto = A4
    y = alto - 70
    for estilo, texto in bloques:
        nombre, tam = ("Helvetica-Bold", 18) if estilo in ("h", "t") else ("Helvetica", 11)
        c.setFont(nombre, tam)
        for linea in simpleSplit(texto, nombre, tam, ancho - 120):
            c.drawString(60, y, linea)
            y -= tam * 1.45
        y -= 12


def crear_pdf(ruta, paginas, raster):
    c = canvas.Canvas(ruta, pagesize=A4)
    for i, bloques in enumerate(paginas):
        if i in raster:
            buf = io.BytesIO()
            _pagina_como_imagen(bloques, semilla=i).save(buf, format="JPEG", quality=70)
            buf.seek(0)
            c.drawImage(ImageReader(buf), 0, 0, width=A4[0], height=A4[1])
        else:
            _pagina_vectorial(c, bloques)
        c.showPage()
    c.save()


if __name__ == "__main__":
    os.makedirs(SALIDA, exist_ok=True)
    crear_pdf(os.path.join(SALIDA, "teoria_prueba.pdf"), TEORIA, RASTER_TEORIA)
    crear_pdf(os.path.join(SALIDA, "problemas_prueba.pdf"), PROBLEMAS, RASTER_PROBLEMAS)
    print("PDFs de prueba creados en", SALIDA)
