"""
Calculadora de apoyo (opcional y pequeña): verifica en Python el equivalente de Thévenin de un divisor.

Por qué existe: un modelo de 1.5B parámetros sabe explicar la teoría pero falla en aritmética. Esta
función NO responde por el modelo: calcula con fórmulas generales (no hay respuestas guardadas), y su
resultado se le entrega al modelo como «cálculo verificado» dentro del prompt y se muestra en la página
como «Cálculo verificado en Python». El proyecto sigue siendo RAG + IA: los pasajes de los libros y el
modelo redactan la explicación; esto solo evita que un error de aritmética llegue al estudiante.

Solo actúa si la pregunta menciona Thévenin y trae Vs, R1 y R2 con valores (p. ej. «Vs = 12 V, R1 = 4 kΩ»).
"""
import re
import unicodedata

_PREFIJOS = {"": 1.0, "k": 1e3, "K": 1e3, "M": 1e6, "m": 1e-3, "µ": 1e-6, "μ": 1e-6, "u": 1e-6}
_RE_ASIGNACION = re.compile(
    r"\b(?P<nombre>[A-Za-z][A-Za-z]{0,2}\d?)\s*=\s*(?P<num>\d+(?:[.,]\d+)?)\s*"
    r"(?P<pref>[kKMmµμu]?)\s*(?P<unidad>Ω|ohm(?:ios?|s)?\b|V\b|v\b|A\b)?")
_NOMBRES_FUENTE = ("vs", "vcc", "vin", "vg", "e", "v", "vf")


def _norm(texto):
    s = unicodedata.normalize("NFD", texto.lower())
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def extraer_valores(texto):
    """{nombre en minúsculas: valor en unidades SI}. Entiende «R1 = 4 kΩ», «Vs = 12 V», «R2 = 8k», «5 mA»."""
    valores = {}
    for m in _RE_ASIGNACION.finditer(texto):
        nombre = m.group("nombre").lower()
        unidad, pref = m.group("unidad"), m.group("pref")
        if unidad is None and not (nombre.startswith("r") and pref in ("k", "K", "M")):
            continue                                  # «R1 = 4» sin unidad: ambiguo, se ignora
        valores[nombre] = float(m.group("num").replace(",", ".")) * _PREFIJOS[pref]
    return valores


def _fmt(v, unidad):
    """Número con coma decimal y prefijo razonable: 2666.67 Ω -> «2,667 kΩ»."""
    if unidad == "Ω" and abs(v) >= 1e3:
        v, unidad = v / 1e3, "kΩ"
    txt = f"{v:.3f}".rstrip("0").rstrip(".")
    return f"{txt.replace('.', ',')} {unidad}"


def divisor_thevenin(pregunta):
    """Equivalente de Thévenin de un divisor de tensión (Vs, R1 en serie, R2 a tierra).

    Devuelve None si la pregunta no es de ese tipo. Si lo es, un dict con las entradas, el resultado
    principal, la lectura alternativa, la interpretación explícita y un texto listo para el prompt.

    Ambigüedad: «visto desde R2» se puede leer de dos maneras y aquí se dicen las dos:
      - principal (la habitual en los libros): los bornes son la salida del divisor, el nodo entre R1 y R2,
        con R2 como parte del circuito que se reemplaza -> Vth = Vs·R2/(R1+R2), Rth = R1‖R2.
      - literal: R2 es la carga y se retira -> Vth = Vs, Rth = R1.
    """
    if "thevenin" not in _norm(pregunta):
        return None
    v = extraer_valores(pregunta)
    vs = next((v[n] for n in _NOMBRES_FUENTE if n in v), None)
    r1, r2 = v.get("r1"), v.get("r2")
    if vs is None or not r1 or not r2:
        return None
    vth, rth = vs * r2 / (r1 + r2), r1 * r2 / (r1 + r2)
    alt = {"Vth": vs, "Rth": r1}
    interpretacion = ("Divisor de tensión: Vs en serie con R1; R2 va del nodo de salida a tierra. «Visto desde R2» se "
                      "interpreta como los bornes de salida del divisor (el nodo entre R1 y R2), con R2 dentro del "
                      "circuito que se reemplaza.")
    texto = (
        "CÁLCULO VERIFICADO EN PYTHON (están bien; úsalos tal cual y no los recalcules):\n"
        f"- Interpretación: {interpretacion}\n"
        f"- Vth = Vs·R2/(R1+R2) = {_fmt(vs, 'V')}·{_fmt(r2, 'Ω')}/({_fmt(r1, 'Ω')}+{_fmt(r2, 'Ω')}) = {_fmt(vth, 'V')}\n"
        f"- Rth = R1‖R2 = R1·R2/(R1+R2) = {_fmt(rth, 'Ω')}\n"
        f"- Lectura alternativa (si R2 se retira como carga): Vth = Vs = {_fmt(alt['Vth'], 'V')} y "
        f"Rth = R1 = {_fmt(alt['Rth'], 'Ω')}."
    )
    return {"tipo": "divisor_thevenin", "entradas": {"Vs": vs, "R1": r1, "R2": r2},
            "interpretacion": interpretacion, "resultado": {"Vth": vth, "Rth": rth},
            "alternativa": alt, "texto": texto,
            "resumen": f"Vth = {_fmt(vth, 'V')}, Rth = {_fmt(rth, 'Ω')} (divisor visto en los bornes de salida)"}
