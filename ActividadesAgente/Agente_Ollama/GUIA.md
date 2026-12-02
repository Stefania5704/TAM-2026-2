# Guía paso a paso (VM Ubuntu)

Esta guía te lleva desde el archivo `.zip` hasta la app funcionando en `localhost:8501` y la carpeta subida a GitHub. Haz los pasos en orden; cada uno dice qué hace cada comando.

> **Analogía general.** Piensa en tres "cajones" distintos:
> 1. `~/proyecto_mnist` es tu proyecto anterior (no lo tocamos, solo usamos su entorno virtual).
> 2. `~/proyecto_mnist_cnn` es el **taller** de esta tarea: aquí entrenas y pruebas.
> 3. `~/TAM-2026-2/ActividadesAgente/MNIST_Regresion_SeriesTiempo` es la **vitrina**: la copia que se entrega en GitHub. Es una carpeta nueva; las versiones anteriores (`MNIST_CNN_Filtros` y `MNIST_CNN_Filtros_Regularizacion`) se dejan intactas.

---

## Paso 1. Descargar el proyecto dentro de la VM

1. Dentro de la VM abre Firefox, entra a claude.ai, abre este mismo chat y descarga `MNIST_CNN_Filtros.zip`.
2. Abre una terminal (`Ctrl + Alt + T`) y busca dónde quedó:

```bash
ls ~/Descargas ~/Downloads
```

- `ls` lista lo que hay en una carpeta. Le damos las dos porque, según el idioma de Ubuntu, la carpeta se llama `Descargas` o `Downloads`. Una de las dos mostrará un error de "no existe"; es normal.

## Paso 2. Crear la carpeta del taller y descomprimir

```bash
cd ~
python3 -m zipfile -e ~/Descargas/MNIST_CNN_Filtros.zip ~/
mv ~/MNIST_CNN_Filtros ~/proyecto_mnist_cnn
cd ~/proyecto_mnist_cnn
ls -a
```

- `cd ~` te lleva a tu carpeta personal (`/home/vboxuser`). La `~` es un atajo para esa carpeta.
- `python3 -m zipfile -e ARCHIVO DESTINO` descomprime el zip usando Python (así no dependes de que `unzip` esté instalado). Si tu zip quedó en `~/Downloads`, cambia `Descargas` por `Downloads`.
- `mv ORIGEN DESTINO` mueve o **renombra**. Aquí renombra la carpeta a `proyecto_mnist_cnn`, separada de tu proyecto anterior.
- `ls -a` lista todo, incluso lo oculto (lo que empieza por punto). Deberías ver `.streamlit`, `app.py`, `entrenar_modelos.py`, etc.

## Paso 3. Activar el entorno virtual que ya tienes

No hace falta instalar TensorFlow otra vez: reutilizamos el `.venv` de tu proyecto anterior, que ya lo tiene.

```bash
source ~/proyecto_mnist/.venv/bin/activate
pip install matplotlib "altair>=5" scikit-learn
```

- `source .../activate` "enciende" el entorno virtual. Es como entrar a un cuarto donde están guardadas tus librerías de Python (TensorFlow, Streamlit…). Sabrás que funcionó porque la línea de la terminal empieza con `(.venv)`.
- `pip install matplotlib "altair>=5" scikit-learn` agrega las librerías que usa esta app: dos de gráficas y `scikit-learn`, que sirve para partir los datos de regresión en 80 % entrenamiento y 20 % prueba. Si alguna ya estaba, pip solo dirá "Requirement already satisfied".
- La app necesita un Streamlit reciente (por el menú de páginas `st.navigation` y el parámetro `width="stretch"`). Si el tuyo es más viejo: `pip install --upgrade streamlit`.

> Cada vez que abras una terminal nueva tendrás que repetir el `source`. El entorno no queda encendido para siempre.

## Paso 4. Entrenar las redes (una sola vez)

```bash
cd ~/proyecto_mnist_cnn
python entrenar_modelos.py
```

- Entrena, en este orden: la red densa **sin normalizar**, la red densa normalizada, la red convolucional (la del cuaderno: 32 y 64 filtros, 50 186 parámetros) y, al final, las redes de regresión (la recta y tres versiones del coseno). En la VM puede tardar entre 15 y 30 minutos.
- Cada red de MNIST usa **EarlyStopping**: tiene un máximo de 30 épocas, pero se detiene sola cuando la pérdida de validación lleva 3 épocas sin mejorar, y se queda con los mejores pesos. Analogía: estudias con simulacros y paras cuando dejan de mejorar. Por eso cada red puede usar un número distinto de épocas.
- Verás por cada época algo como `accuracy: 0.98 - val_accuracy: 0.98`. Es la nota de la red en cada vuelta al conjunto de datos.
- Al final imprime la exactitud y las épocas de cada red y crea los archivos de `modelos/`.
- Si tienes afán: `python entrenar_modelos.py --epocas 5` (más rápido, un poco menos preciso) o `--sin-regresion` (solo MNIST).

### Paso 4b. Entrenar las series de tiempo (otra vez, una sola vez; unos 15 minutos)

```bash
python entrenar_series.py
```

- Es un script **aparte** porque las redes recurrentes (SimpleRNN, LSTM y GRU) leen ventanas de 1 000 puntos y son lentas. Analogía: es como hornear el pan la noche anterior; la app (la panadería) solo lo saca del estante y no hornea nada mientras atiende.
- Entrena el seno de la clase y, para las dos señales (el coseno de 4 Hz y la serie compleja), los 4 modelos (DNN, SimpleRNN, LSTM y GRU) en dos versiones: la del cuaderno y la corregida (sin fuga de datos). En total 16 modelos de series.
- Guarda en `modelos/series/` los modelos (`.keras`), las métricas (`resultados.json`) y las predicciones, incluidas las autoregresivas (`predicciones.npz`). La app **solo lee** esos archivos.
- Para repetir solo una parte: `python entrenar_series.py --solo seno` (segundos), `--solo coseno` o `--solo compleja`.

### Paso 4c. Preparar el asistente de circuitos (opcional; proyecto final)

Esta página usa una IA que corre **en tu computador** (Ollama), así que hay que instalarla una vez. Los tres primeros comandos llevan `sudo`: pídele a quien administre la VM o hazlos tú.

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5:1.5b
ollama pull nomic-embed-text
sudo apt install tesseract-ocr tesseract-ocr-spa poppler-utils
source ~/proyecto_mnist/.venv/bin/activate
pip install -r requirements.txt
```

- `ollama` es el programa que ejecuta modelos de lenguaje localmente (analogía: el tutor que vive en tu VM). `ollama pull` descarga un modelo: `qwen2.5:1.5b` conversa (si va lento prueba `llama3.2:1b`) y `nomic-embed-text` convierte textos en números para poder buscar los más parecidos.
- `tesseract-ocr` + `tesseract-ocr-spa` leen el texto de páginas escaneadas (imágenes) en español y `poppler-utils` convierte cada página del PDF en imagen. Sin ellos funcionan los PDFs con texto, pero no los escaneados.
- Si Ollama no está encendido: `ollama serve` (o `sudo systemctl start ollama`). Para ver qué modelos tienes: `ollama list`.
- Para probar sin la página: `python asistente_circuitos/probar_asistente.py --solo-filtros` (no necesita Ollama) o, con Ollama, `python asistente_circuitos/probar_asistente.py --teoria TU_LIBRO.pdf --problemas TUS_EJERCICIOS.pdf`.

**Usar la página «Asistente de circuitos»** (menú de la izquierda, sección *Proyecto final*):

1. Cada libro tiene su caja: **LIBRO 1 — TEORÍA** y **LIBRO 2 — PROBLEMAS RESUELTOS**. Sube el PDF o elígelo de la carpeta Descargas. La descripción de cada libro se puede editar: el asistente la usa para decidir en cuál buscar.
2. Elige el modelo de Ollama y pulsa **Preparar índices**. La primera vez parte cada libro en pasajes y calcula sus embeddings (los escaneados tardan más por el OCR; la página muestra una estimación). Queda guardado en `asistente_circuitos/indices/`: la próxima vez dice «índice ya existente» y no repite nada.
3. Escribe una pregunta o usa los botones de prueba. La respuesta pasa por tres capas: filtro temático, selección y búsqueda, e IA. Debajo de cada respuesta hay secciones desplegables con los pasajes usados, lo que decidió cada filtro, las citas verificadas y las fuentes.
4. Libros recomendados (copias legales): teoría, *Fundamentos de circuitos eléctricos* de Alexander y Sadiku o *Análisis de circuitos en ingeniería* de Hayt, Kemmerly y Durbin; problemas, *Circuitos eléctricos* de la serie Schaum (Nahvi y Edminister).

Las páginas citadas son las del PDF (la primera hoja es la 1), que pueden diferir del número impreso en el libro.

## Paso 5. Abrir la app en vivo

```bash
streamlit run app.py
```

- Streamlit levanta un pequeño servidor web en tu VM. Abre Firefox en `http://localhost:8501` (normalmente se abre solo).
- `localhost` significa "este mismo computador"; `8501` es la "puerta" por donde Streamlit atiende.
- Mientras la app esté abierta, la terminal queda ocupada. Para apagarla: `Ctrl + C` en la terminal.
- Si cambias algo en el código, guarda el archivo y en la página pulsa **Rerun** (arriba a la derecha) o la tecla `R`.

**La app abre en una página de *Inicio*** que explica el proyecto completo (clasificar, ajustar una función, pronosticar) con enlaces a cada sección. En *Clasificación MNIST* la opción por defecto es **Dibujar**: traza un número en la caja negra y pulsa **Enviar** (las redes solo analizan al enviar, no mientras dibujas); **Borrar** limpia la caja sin cambiar el último dígito enviado. Si instalas el proyecto desde cero, `pip install -r requirements.txt` ya incluye `streamlit-drawable-canvas`.

**La app tiene cuatro zonas** (menú de la barra lateral): *Clasificación MNIST*, *Regresión* (recta, y coseno o seno con un selector «Señal»), *Series de tiempo* (pronóstico del coseno y serie compleja) y *Resumen de modelos*. La barra lateral cambia según la página: el selector de dígito solo aparece en MNIST, y los controles de pendiente, ruido o frecuencia solo aparecen en las páginas de regresión. En regresión, mover un control **no** entrena: hay que pulsar **Entrenar**. En *Series de tiempo* los modelos guardados (`entrenar_series.py`) solo se leen, y puedes escoger con un deslizador qué ventana de prueba mirar. Además, arriba de cada página hay un **laboratorio en vivo** (sus controles están en la página, no en la barra lateral): al mover la pendiente, las frecuencias, las amplitudes, el ruido σ o la semilla, la señal se redibuja al instante y no se entrena nada. Para entrenar pulsa **Entrenar DNN** (unos 5 a 15 segundos): usa los valores de `w`, `p`, épocas y pasos autoregresivos, y muestra el MSE, el MAE, la gráfica 2 × 2 y cuántas veces el piso del ruido (σ²) es el error. El interruptor **Quitar la tendencia antes de modelar** entrena también la versión sin corregir y las compara lado a lado. **Entrenar también las recurrentes (lento)** muestra el tiempo estimado y entrena SimpleRNN, LSTM y GRU (con ventana corta) solo al pulsar su botón. Si cambias un control después de entrenar, aparece «Los controles cambiaron; pulsa Entrenar DNN para actualizar»; volver a unos valores ya entrenados los muestra sin reentrenar. Las explicaciones largas están en secciones desplegables (ábrelas con un clic).

**Recorrido sugerido:** en *Clasificación MNIST* elige un dígito, mira la pestaña *Predicción*, luego *Red convolucional, capa por capa* y cambia entre Capa 1 y Capa 2. En *Comparación* mira la línea vertical donde paró EarlyStopping y la comparación sin normalizar contra normalizada. Después abre *Regresión lineal* y *Regresión: coseno y seno* (prueba el selector de señal), sigue con *Pronóstico del coseno* y *Serie compleja* (mira la sección de la fuga de datos y la comparación final) y termina en *Resumen de modelos*. Para tus fotos, guárdalas en `~/proyecto_mnist_cnn/mis_imagenes/` y elige *Carpeta del proyecto* (útil porque el botón de subir de Firefox no funcionaba en la VM).

## Paso 6. Crear la subcarpeta en el repositorio y subirla a GitHub

Abre **otra** terminal (la primera está ocupada con Streamlit) y copia el taller a la vitrina:

```bash
cd ~/TAM-2026-2
git pull
mkdir -p ActividadesAgente/MNIST_Regresion_SeriesTiempo
cp -r ~/proyecto_mnist_cnn/. ActividadesAgente/MNIST_Regresion_SeriesTiempo/
git status
```

- `git pull` trae los últimos cambios de GitHub, para que tu copia local esté al día antes de agregar algo.
- `mkdir -p` crea la carpeta (y no se queja si ya existe).
- `cp -r ORIGEN/. DESTINO/` copia **todo** el contenido, incluidos los archivos ocultos como `.streamlit` y `.gitignore`. El `/.` al final significa "lo que hay adentro".
- `git status` muestra qué archivos son nuevos. Debe aparecer `ActividadesAgente/MNIST_Regresion_SeriesTiempo/` en rojo (nuevo, aún sin guardar en git). Las carpetas `__pycache__` no aparecen porque el `.gitignore` las excluye. Si copiaste también `.venv` o `mnist.npz` (no deberían subirse), bórralos de la copia antes del `git add`.

Ahora guarda y sube:

```bash
git add ActividadesAgente/MNIST_Regresion_SeriesTiempo
git commit -m "feat: agrega app de MNIST, regresión y series de tiempo"
git push
```

- `git add` pone los archivos "en la caja" para el próximo guardado.
- `git commit -m "..."` cierra la caja con una etiqueta (el mensaje). Es una foto del proyecto en ese momento.
- `git push` envía esa foto a GitHub. Al recargar la página del repositorio verás la nueva carpeta junto a las anteriores (`MNIST_Reconocedor`, `MNIST_CNN_Filtros` y `MNIST_CNN_Filtros_Regularizacion`), que no se tocan.

Los modelos entrenados (`modelos/*.keras` y `modelos/series/`) se suben también, así quien clone el repositorio puede abrir la app sin entrenar.

---

## Si algo falla

| Mensaje | Qué significa y qué hacer |
|---|---|
| `No module named 'matplotlib'` | El entorno virtual no está activo o falta instalar: repite el paso 3. |
| La app dice "Falta entrenar las redes" | No existe `modelos/`: corre el paso 4 desde `~/proyecto_mnist_cnn`. |
| La app dice "Falta entrenar las series de tiempo" | No existe `modelos/series/`: corre el paso 4b (`python entrenar_series.py`). |
| En *Regresión* no aparece la opción «seno» | El seno lo guarda `entrenar_series.py`: corre el paso 4b o, para solo el seno, `python entrenar_series.py --solo seno`. |
| `TypeError ... unexpected keyword argument 'width'` o `module 'streamlit' has no attribute 'navigation'` | Tu Streamlit es antiguo: `pip install --upgrade streamlit`. |
| `No module named 'sklearn'` | Falta `scikit-learn`: `pip install scikit-learn`. |
| "Los resultados guardados son de una versión anterior" | Los archivos de `modelos/` se hicieron con la versión vieja del proyecto. Vuelve a correr `python entrenar_modelos.py`. |
| El asistente dice «Ollama no está encendido» | Corre `ollama serve` (o `sudo systemctl start ollama`) y pulsa «Volver a comprobar Ollama». |
| El asistente dice que falta un modelo | `ollama pull nomic-embed-text` y `ollama pull qwen2.5:1.5b` (o `llama3.2:1b`). |
| «No encuentro tesseract» o falta el idioma español | `sudo apt install tesseract-ocr tesseract-ocr-spa poppler-utils`. |
| `Port 8501 is already in use` | Ya hay otra app abierta (por ejemplo la anterior). Ciérrala con `Ctrl + C` o usa `streamlit run app.py --server.port 8502`. |
| `git push` pide usuario y contraseña | Usa el mismo método con el que subiste `MNIST_Reconocedor` (token de GitHub o la sesión de Claude Code). |
| Las letras de la página se ven distintas a las de la captura | Las tipografías se descargan de Google Fonts; sin internet se usa una de respaldo. Todo lo demás funciona igual. |
