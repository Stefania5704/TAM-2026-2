# Proyecto final TAM: MNIST, regresión, series de tiempo y asistente de circuitos

Proyecto completo de la materia en una sola app de Streamlit ("Atelier neuronal"), con cuatro partes:

1. **MNIST**: clasificar dígitos escritos a mano (red densa y red convolucional), con caja para dibujar.
2. **Regresión**: ajustar una recta, un coseno y un seno.
3. **Series de tiempo**: pronosticar con DNN, SimpleRNN, LSTM y GRU, con un laboratorio interactivo.
4. **Asistente de circuitos**: preguntas sobre circuitos respondidas con RAG (dos libros en PDF) y un modelo local de Ollama. **Necesita instalar Ollama**; los pasos están en la sección [Asistente de circuitos](#asistente-de-circuitos-proyecto-final). Las otras tres partes funcionan sin Ollama.

> **Esta carpeta contiene la versión más completa.** Hay carpetas hermanas con versiones anteriores: `MNIST_CNN_Filtros` (solo MNIST) y `MNIST_CNN_Filtros_Regularizacion` (MNIST + regresión). La comparación con la original:
>
> | | `MNIST_CNN_Filtros` (original) | Esta versión |
> |---|---|---|
> | Contenido | Solo MNIST: red densa contra red convolucional | MNIST, regresión (recta, coseno y seno) **y series de tiempo** (pronóstico con DNN, SimpleRNN, LSTM y GRU), más una página de resumen |
> | Red convolucional | 3 capas de filtros (16, 32 y 64), unos 55 000 parámetros | La del cuaderno: 2 capas (32 y 64 filtros), 50 186 parámetros, sin `conv_3` |
> | Duración del entrenamiento | 6 épocas fijas | **EarlyStopping** (paciencia 3, máximo 30 épocas): se detiene sola cuando la validación deja de mejorar |
> | Normalización | Siempre normalizada | Compara la red densa **con y sin normalizar** los píxeles |
> | Sobreajuste | No se trata | Guía para leer las curvas de entrenamiento y validación, y marca de la época donde paró EarlyStopping |
> | Estructura de la app | Una sola página con 5 pestañas | Menú de páginas (`st.navigation`): Clasificación MNIST, Regresión, Series de tiempo y Resumen |
> | Partición de los datos | Aleatoria | En las series se muestra la partición del cuaderno (con **fuga de datos**) y una versión **cronológica** corregida |
>
> Si solo quieres ver cómo "miran" un dígito la red densa y la convolucional, la carpeta original basta. Esta versión agrega las técnicas para entrenar mejor (EarlyStopping y normalización), lleva las redes a problemas de regresión y las aplica a series de tiempo.

Aplicación en Streamlit con tres secciones y un resumen, cada página con sus propios controles en la barra lateral:

- **Inicio**: presenta el proyecto: tres temas (clasificar, ajustar una función, pronosticar), una sola herramienta (redes neuronales), y qué cambia en cada uno (entrada, salida, pérdida).
- **Clasificación MNIST**: cómo dos redes "miran" un dígito escrito a mano. Incluye una **caja de dibujo** (fuente «Dibujar», la de por defecto): dibujas, pulsas **Enviar** y las redes analizan tu dígito; **Borrar** limpia la caja. Requiere `streamlit-drawable-canvas`.
- **Regresión**: una neurona que aprende una recta, y una red que intenta aprender un coseno o un seno (selector de señal).
- **Series de tiempo**: pronóstico de un coseno y de una serie con tendencia, estacionalidad y ruido, con ventanas de 1 000 puntos para predecir 200.
- **Resumen de modelos**: tabla con todos los modelos entrenados y lo aprendido.
- **Proyecto final: asistente de circuitos**: preguntas sobre circuitos respondidas con dos libros en PDF (teoría y problemas resueltos) y una IA local (Ollama). Ver la sección [Asistente de circuitos](#asistente-de-circuitos-proyecto-final).

## Asistente de circuitos (proyecto final)

Página «Asistente de circuitos» (sección *Proyecto final*). No usa tool-calling: busca pasajes en los libros y se los entrega al modelo junto con la pregunta (idea del cuaderno `Agentes_local_TAM1`: Ollama local, embeddings `nomic-embed-text`, pasajes de ~1 000 caracteres con solape de 150, k = 4).

**Tres capas, en orden, para cada pregunta**

1. **Filtro temático.** Vocabulario de circuitos (tensión, Ohm, Kirchhoff, Thévenin, nodo, 4 kΩ, R1, Vs = 12 V…) más la similitud de la pregunta con frases ancla sobre circuitos. Los términos ambiguos («tensión») pasan solos, salvo que vayan con contexto ajeno («tensión arterial», «estrés»): entonces se exige una similitud más estricta. Si no es del tema responde exactamente «No tengo datos de esa información» **sin llamar a la IA**. Si Ollama está apagado, decide solo con el vocabulario y lo avisa.
2. **Selección y búsqueda.** Con las descripciones editables de los libros y pistas de texto («calcula», «qué es», números con unidades) decide teoría, problemas o ambos, y recupera hasta 4 pasajes (2 + 2 si son ambos; el sobrante pasa al otro libro). Cada libro tiene tres «habilidades», que son reformulaciones de la pregunta: Teoría → conceptos, leyes, condiciones; Problemas → enunciado, procedimiento, comprobación. Cada pasaje queda etiquetado con la habilidad que lo encontró. Si ninguno llega a la similitud mínima (0,50), la IA recibe la orden de avisar que no hay respaldo en los libros.
3. **Respuesta con IA.** Siempre se envía a Ollama la pregunta completa y los pasajes. Después un verificador compara las citas («Teoría · Cap. 3 · Pasaje 12 · pág. 87») con los pasajes recuperados y marca las inventadas con «[cita no verificada]».

Los números de página son los del PDF (la primera hoja es la página 1), no los impresos en el libro.

**Limitaciones conocidas.** Los libros en PDF no se incluyen en el repositorio (cada quien usa su copia legal); solo van dos PDFs pequeños de prueba. Con `qwen2.5:1.5b` la búsqueda y las citas funcionan, pero el modelo pequeño puede equivocarse en los cálculos (por ejemplo, el equivalente de Thévenin): por eso la página muestra aparte un «Cálculo verificado en Python». Un modelo más grande (como `qwen2.5:3b`) probablemente responde mejor, aunque tarda más en CPU. La primera consulta tarda entre 30 y 45 s mientras Ollama carga el modelo.

**Libros recomendados** (usa copias legales). Teoría: *Fundamentos de circuitos eléctricos* (Alexander y Sadiku) o *Análisis de circuitos en ingeniería* (Hayt, Kemmerly y Durbin). Problemas: *Circuitos eléctricos* de la serie Schaum (Nahvi y Edminister).

**Instalación (una sola vez, con sudo)**

```bash
curl -fsSL https://ollama.com/install.sh | sh          # Ollama (o la descarga de https://ollama.com/download)
ollama pull qwen2.5:1.5b                               # modelo de chat (alternativa más liviana: llama3.2:1b)
ollama pull nomic-embed-text                           # modelo de embeddings
sudo apt install tesseract-ocr tesseract-ocr-spa poppler-utils   # OCR para PDFs escaneados
pip install -r requirements.txt
```

Si Ollama no está encendido: `ollama serve` o `sudo systemctl start ollama`.

**Cómo usar la página.** Sube cada PDF o elige uno de la carpeta Descargas, ajusta las descripciones si quieres, elige el modelo y pulsa **Preparar índices** (solo la primera vez por PDF: las páginas escaneadas se leen con OCR, unos segundos por página, y todo queda en `asistente_circuitos/indices/`; el siguiente arranque reutiliza el índice). Luego escribe en el chat o usa los tres botones de prueba. Bajo cada respuesta hay secciones desplegables con los pasajes, lo que decidió cada filtro, las citas y las fuentes.

**Prueba por consola** (sin abrir la página):

```bash
python asistente_circuitos/crear_pdfs_prueba.py        # (opcional) regenera los PDFs pequeños de prueba
python asistente_circuitos/probar_asistente.py --solo-filtros   # solo los filtros; no necesita Ollama
python asistente_circuitos/probar_asistente.py --teoria A.pdf --problemas B.pdf --modelo qwen2.5:1.5b
```

Sin `--teoria`/`--problemas` usa `~/Downloads/Fundamentos de Circuitos Electricos.pdf` (si no está, `LibroCircuitos.pdf`) y `~/Downloads/LibroEjerciciosCircuitos.pdf` si existen (¡el OCR de un libro escaneado puede tardar muchos minutos la primera vez!) y, si no, los PDFs de `asistente_circuitos/pdfs_prueba/`. Comprueba que la pregunta fuera de tema responde exactamente «No tengo datos de esa información» sin llamar a la IA, y que el equivalente de Thévenin del divisor (Vs = 12 V, R1 = 4 kΩ, R2 = 8 kΩ) da Vth = 8 V y Rth ≈ 2,67 kΩ calculado con Python; si el modelo pequeño se equivoca lo informa como aviso (con `--estricto`, como fallo).

## Redes de MNIST

- **Red densa** (la de la clase): 784 → 64 → 64 → 10 (55 050 parámetros).
- **Red convolucional** (igual a la del cuaderno `scratchpad_4.ipynb`, 50 186 parámetros):

  ```
  Input 28×28×1 → conv_1 (32 filtros 3×3, ReLU, same) → pool_1 (2×2)   → 14×14×32
                → conv_2 (64 filtros 3×3, ReLU, same) → pool_2 (2×2)   →  7×7×64
                → aplanar (3136) → salida (Dense 10, softmax)
  ```

  Sin tercera capa convolucional y sin Dropout.
- **Red densa sin normalizar** (píxeles 0-255, como en el cuaderno), solo para comparar con la normalizada.

Las tres se entrenan con **EarlyStopping** (monitor `val_loss`, paciencia 3, `restore_best_weights=True`, máximo 30 épocas) y 6 000 imágenes de validación. La app muestra cuántas épocas usó cada una.

## Redes de regresión

- **Recta** `y = m·x + b`: una neurona sin activación (2 parámetros). Controles: pendiente, intercepto y ruido.
- **Coseno** (2 Hz, `t` entre −2 y 2 s): se reproduce la red del cuaderno (3 capas de 10 neuronas SELU, 100 épocas), que **falla**, y se comparan versiones mejoradas. Controles: frecuencia, neuronas, capas, activación y un botón **Entrenar** (el resultado se guarda en `st.session_state`).
- **Seno** (misma página, selector «Señal»): la red del cuaderno, 15-20-14 con tanh (659 parámetros, 20 épocas). El código escrito del cuaderno dice 15-2-39, pero el resumen ejecutado muestra 15-20-14; se usó la ejecutada y la página explica la diferencia.

## Redes de series de tiempo

Cuatro modelos, con la misma arquitectura del cuaderno `Parte4TAM.ipynb`: **DNN** (Dense 64 ReLU → 64 ReLU → 200), **SimpleRNN(32)**, **LSTM(32)** y **GRU(32)**, cada uno con una capa `Dense(200)` de salida. Adam, MSE, métrica MAE, 15 épocas, lotes de 32. Ventana de entrada `w = 1000` puntos y horizonte `p = 200`.

- **Pronóstico del coseno** (4 Hz, `fs = 10 000`): predicción directa y autoregresiva.
- **Serie compleja** (40 000 puntos): `0,0005·t + sen(2π·0,05·t) + 0,5·cos(2π·0,1·t) + ruido N(0; 0,15)`, semilla 42. El MSE mínimo alcanzable es la varianza del ruido, `0,15² = 0,0225`.
- **Corrección de la fuga de datos**: en el ventaneo del cuaderno la ventana de prueba `k` es idéntica a la de entrenamiento `k+1` (se verifica con numpy en la app). Cada señal se entrena dos veces, **versión del cuaderno** y **versión corregida** (partición cronológica 70/10/20 sin ventanas que crucen entre tramos, serie estandarizada con la media y desviación del entrenamiento, EarlyStopping con paciencia 3), y la app las muestra lado a lado.

Las redes de series precomputadas se entrenan **una sola vez** con `entrenar_series.py`; la app lee los archivos de `modelos/series/` (SimpleRNN, LSTM y GRU siempre salen de ahí).

**Laboratorio en vivo** (arriba de las dos páginas de series, con los controles dentro de la página, no en la barra lateral). La señal se regenera al instante (solo numpy) al mover la pendiente, las frecuencias y amplitudes, el ruido σ o la semilla. Con `w`, `p`, las épocas y los pasos autoregresivos, el botón **Entrenar DNN** entrena una DNN en vivo (partición cronológica 70/10/20, EarlyStopping con paciencia 3, `restore_best_weights=True`; unos 5 a 15 s en una VM de 4 núcleos) y muestra MSE, MAE, la gráfica 2 × 2 y la comparación con el piso del ruido σ². El interruptor **Quitar la tendencia antes de modelar** resta una recta ajustada solo con el entrenamiento, modela el residuo, se la vuelve a sumar al pronóstico y muestra lado a lado el error con y sin la corrección. La opción **Entrenar también las recurrentes (lento)** usa una ventana más corta, muestra el tiempo estimado antes de correr y solo entrena al pulsar su propio botón. Los resultados se guardan en `st.session_state` según los valores de los controles: nada se reentrena al mover un control, y si lo mostrado ya no corresponde a los controles aparece el aviso «Los controles cambiaron; pulsa Entrenar DNN para actualizar».

## Qué se puede ver en la app

| Sección / página | Contenido |
|---|---|
| **Clasificación MNIST** → Predicción | El dígito que predice cada red y sus 10 probabilidades (softmax). |
| → Red densa | El dígito aplanado en 784 valores, las activaciones de las capas ocultas y los pesos de cada neurona vistos como imagen 28 × 28, con el cálculo de una neurona paso a paso. |
| → Red convolucional, capa por capa | Para cada capa convolucional (`conv_1` y `conv_2`): los filtros aprendidos, los mapas de características con tu dígito, la salida del pooling y el cálculo de un píxel hecho a mano y comparado con Keras. |
| → Laboratorio de filtros | Filtros clásicos (Sobel, Laplaciano, desenfoque…) o uno escrito por ti, y el filtro aprendido por `conv_1` que más se le parece. |
| → Comparación | Exactitud, épocas usadas, curvas de entrenamiento y validación con la época donde paró EarlyStopping, comparación sin normalizar contra normalizada, cómo detectar sobreajuste, matrices de confusión y dígitos que la densa falla. |
| **Regresión** → Regresión lineal | Datos contra predicción, curva MSE de entrenamiento y validación, y `m` y `b` aprendidos contra los reales. |
| → Regresión: coseno y seno | Selector de señal. La red del cuaderno falla (y por qué), recetas mejoradas comparadas con números, y un laboratorio para entrenar tu propia red. |
| **Series de tiempo** → Pronóstico del coseno | Qué es el ventaneo (w y p), los cuatro modelos, resultados, gráfica 2 × 2 (predicción directa y autoregresiva, con selector de ventana) y la corrección de la fuga de datos. Arriba, un laboratorio en vivo (genera la señal y entrena una DNN). Las explicaciones largas están en secciones desplegables. |
| → Serie compleja | La señal y sus tres componentes, el ventaneo, los cuatro modelos, el piso del ruido, por qué la DNN gana, la fuga de datos con su versión corregida y la comparación con el coseno. |
| **Balance** → Resumen de modelos | Tabla con parámetros, exactitud o error en prueba y épocas usadas de todos los modelos (MNIST, regresión y series). |

El dígito puede venir de la caja de dibujo, del conjunto de prueba de MNIST, de la carpeta `mis_imagenes/`, de una imagen subida o de la cámara. Las fotos reales pasan por `preprocesamiento.py` para quedar en el formato MNIST.

## Archivos

```
MNIST_Regresion_SeriesTiempo/
├── app.py                 portero: carga el estilo y define las páginas (st.navigation)
├── paginas/
│   ├── inicio.py              página de inicio (presentación del proyecto)
│   ├── mnist.py               clasificación MNIST (caja de dibujo + 5 pestañas)
│   ├── regresion_lineal.py    regresión de una recta
│   ├── regresion_coseno.py    regresión de un coseno o un seno (selector de señal)
│   ├── pronostico_coseno.py   series de tiempo: pronóstico del coseno con ventanas
│   ├── series_tiempo.py       series de tiempo: serie compleja y comparación
│   ├── resumen.py             tabla de todos los modelos
│   └── asistente_circuitos.py asistente de circuitos (proyecto final)
├── asistente_circuitos/
│   ├── asistente.py           TODA la lógica del asistente (sin Streamlit): Ollama, PDF/OCR, índices, filtros, citas
│   ├── probar_asistente.py    prueba por consola (--solo-filtros, --estricto)
│   ├── crear_pdfs_prueba.py   genera los dos PDFs pequeños de prueba (uno con una página escaneada)
│   ├── pdfs_prueba/           PDFs de prueba (se suben a git)
│   ├── indices/               (se llena solo) embeddings, pasajes y caché de OCR; ignorada por git
│   └── subidos/               (se llena solo) PDFs subidos desde la página; ignorada por git
├── comun.py               rutas, formatos de número y carga de resultados
├── entrenar_modelos.py    entrena MNIST (3 redes) y la regresión, y guarda todo en modelos/
├── regresion.py           datos, redes y entrenamiento de la regresión
├── regresion_resumen.py   deja los resultados de regresión listos para metricas.json (y entrena el seno)
├── series.py              datos, ventaneo, modelos y predicción autoregresiva de las series
├── entrenar_series.py     entrena las series una vez y guarda modelos, métricas y predicciones
├── series_ui.py           tablas, curvas, gráfica 2×2, diagramas y el laboratorio en vivo de las páginas de series
├── series_vivo.py         (sin Streamlit) genera la señal con tus valores y entrena la DNN en vivo
├── visualizaciones.py     funciones de dibujo, curvas y la convolución hecha con numpy
├── preprocesamiento.py    convierte una foto real al formato MNIST
├── estilo.css             tipografías y colores de la página
├── .streamlit/config.toml colores base y servidor (address 0.0.0.0 para abrir desde Windows)
├── ejemplos/              10 dígitos de ejemplo
├── mis_imagenes/          pon aquí tus propias fotos
├── modelos/               (se llena al entrenar; las series quedan en modelos/series/)
├── requirements.txt
└── GUIA.md                instrucciones paso a paso para la VM
```

## Uso rápido

```bash
pip install -r requirements.txt
python entrenar_modelos.py      # una sola vez (MNIST + regresión)
python entrenar_series.py       # una sola vez (series de tiempo y seno; unos 15 min en una VM de 4 núcleos)
streamlit run app.py            # http://localhost:8501
```

Opciones útiles de `entrenar_modelos.py`: `--epocas 5` (más rápido, para probar) y `--sin-regresion` (solo MNIST). Opciones de `entrenar_series.py`: `--solo seno|coseno|compleja` (entrena solo una parte) y `--ventanas-ar N` (cuántas ventanas de prueba llevan predicción autoregresiva; por defecto 10).

Los pasos detallados están en [GUIA.md](GUIA.md).
