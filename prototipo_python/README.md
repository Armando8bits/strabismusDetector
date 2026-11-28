# strabismusDetector: prototipo en Python

Detector de estrabismo (prototipo de **cribado**) que usa la cámara web. Mide la posición del iris de cada ojo con MediaPipe FaceMesh, estima si hay desviación ocular y deja un informe de cada sesión (CSV, imágenes y gráfica).

> **Aviso:** no es un dispositivo médico ni un diagnóstico. El resultado es una ayuda previa a la revisión por un profesional. Todo valor en grados o dioptrías prismáticas es una **estimación**.

Este documento describe la versión de escritorio (Python). Hay también una [versión para Android hecha en Flutter](../flutter_app/README.md).

## Índice

1. [Cómo funciona](#cómo-funciona)
2. [Requisitos e instalación](#requisitos-e-instalación)
3. [Uso](#uso)
4. [Funcionalidades](#funcionalidades)
5. [Resultados de cada sesión](#resultados-de-cada-sesión)
6. [Configuración](#configuración-configjson)
7. [Estructura del proyecto](#estructura-del-proyecto)
8. [Pruebas](#pruebas)
9. [Limitaciones y problemas frecuentes](#limitaciones-y-problemas-frecuentes)

## Cómo funciona

### Medición

- Se detecta el **iris** (landmarks 468-477 de FaceMesh con `refine_landmarks=True`) y se mide su posición dentro de cada ojo, no la altura de los párpados.
- Las posiciones se expresan en **milímetros**, usando el diámetro del iris (~11.7 mm, casi constante entre personas) como regla. No dependen de la distancia a la cámara ni de la resolución.
- Los ejes se rotan según la línea de los pómulos, así que inclinar la cabeza no altera la medida.
- Convención por ojo: `h` = desplazamiento **nasal (+) / temporal (−)**; `v` = **arriba (+)**.
- **Vergencia** = `h_od + h_oi`. Vale ~0 en cualquier mirada conjugada (da igual hacia dónde mire el sujeto), es positiva si hay convergencia (endo) y negativa si hay divergencia (exo).
- **Disparidad vertical** = `v_od − v_oi`. También vale ~0 en versiones.
- Si la vergencia o la disparidad superan los umbrales, se marca una **tropía** (desviación manifiesta, con los dos ojos abiertos).
- El **ojo probable** es el que más se aleja de la mirada conjugada. Es una suposición: solo el cover test lo confirma.
- Conversión de mm a grados y dioptrías prismáticas (Δ): se modela el globo ocular como una esfera de ~11 mm de radio (`grados = asin(mm / 11)`, `Δ = 100·tan(grados)`).

### Umbrales por defecto

| Umbral | Valor | Significado |
|--------|-------|-------------|
| `horizontal_mm` | 1.0 mm | Vergencia a partir de la cual hay desviación horizontal (≈ 5° ≈ 9 Δ) |
| `vertical_mm` | 0.8 mm | Disparidad vertical a partir de la cual hay desviación vertical |
| `refijacion_mm` | 0.7 mm | Movimiento de refijación que cuenta como movimiento en el cover test |
| `apertura_min` | 0.18 | Apertura palpebral / ancho del ojo; por debajo se considera parpadeo |
| `giro_max` | 0.20 | Asimetría nariz-pómulos tolerada antes de descartar por cabeza girada |

### Frames que se descartan

Un frame no genera medición (y la línea de información muestra el motivo entre corchetes) si:

| Motivo | Causa |
|--------|-------|
| `sin cara` | MediaPipe no detecta ninguna cara |
| `cabeza girada` | La asimetría nariz-pómulos supera `giro_max` |
| `cara no válida` | Los pómulos coinciden en un punto (landmarks degenerados) |
| `parpadeo / ojos no visibles` | Ningún ojo supera `apertura_min`, o el iris queda fuera de la abertura (landmarks poco fiables) |
| `iris inconsistentes` | El diámetro del iris difiere más de un 25 % entre ambos ojos |
| `sin iris` | Los landmarks no incluyen el iris (falta `refine_landmarks=True`) |

Si solo un ojo es válido, el frame da una medida parcial (sirve para el cover test, no para la vergencia).

## Requisitos e instalación

- Python 3.9 – 3.12
- Cámara web
- Windows, Linux o macOS (el sonido de aviso usa `winsound` en Windows y la campana de la terminal en el resto)

Todos los comandos de este documento se ejecutan desde la carpeta `prototipo_python/`.

```bash
cd prototipo_python
pip install -r requirements.txt
```

`mediapipe` se fija en la serie 0.10.21 porque el código usa `mp.solutions`, y `protobuf` por debajo de la 5 por compatibilidad con esa versión.

## Uso

```bash
python strabismusD.py [--paciente COD] [--camara N] [--sin-ventana] [--sin-calibracion] [--config RUTA]
```

| Opción | Efecto |
|--------|--------|
| `--paciente COD` | Añade el código al nombre de la carpeta de la sesión (usa un código, no el nombre real) |
| `--camara N` | Índice de la cámara (por defecto, el de `config.json`) |
| `--sin-ventana` | Vigila y guarda sin abrir ventana (`Ctrl+C` para salir) |
| `--sin-calibracion` | Ignora `calibracion.json` y usa los umbrales de `config.json` |
| `--config RUTA` | Usa otro archivo de configuración |

La ventana es redimensionable y muestra la imagen en espejo, pero se mide sin espejar, de modo que **OD** y **OI** corresponden al paciente (el OD del paciente queda a la derecha de la pantalla, como indican las etiquetas).

### Teclas

| Tecla | Acción |
|-------|--------|
| `m` | Medición binocular de 5 s (detecta tropía manifiesta) |
| `c` | Prueba de cobertura guiada (elegir ojo con `o` = OD / `i` = OI; avanzar fases con `ESPACIO`) |
| `k` | Calibrar el ruido del montaje (3 s, el sujeto fija la cámara); se guarda en `calibracion.json` |
| `s` | Guardar el estado actual en vivo (con o sin desviación); solo en el modo en vivo, no durante una prueba |
| `ESC` | Cancelar la prueba en curso |
| `q` | Salir (o cerrar la ventana con la X) |

Las teclas solo funcionan con la ventana enfocada. Con la ventana de otra aplicación (por ejemplo, un videojuego) en primer plano, el monitor en vivo sigue funcionando y guardando.

## Funcionalidades

### Monitor en vivo

Siempre activo mientras no haya una prueba en curso. Cada frame con medición de **ambos ojos** se evalúa con la **mediana de los últimos 20 de esos frames** (`ventana_vivo`), lo que suaviza el ruido. La barra superior muestra la vergencia y la disparidad vertical actuales.

**Las mediciones caducan:** si pasa más de **1 segundo** sin medir ambos ojos (sin cara, cabeza girada, un ojo no visible), se borran las guardadas y la cuenta empieza de nuevo. La barra muestra `--` hasta reunir 10 mediciones nuevas. Los frames sin medición, como un parpadeo, ni suman ni reinician la cuenta.

Para evitar falsos positivos por ruido o parpadeos, una desviación solo se considera un evento si se **sostiene durante 12 mediciones seguidas** (`frames_persistencia`). En ese momento se guarda una captura (origen `automatico_desviacion`), se imprime en la consola y suena un aviso. Mientras la desviación continúe, no se vuelve a guardar, aunque se deje de ver la cara un rato: solo una medición normal la da por terminada.

### Medición binocular (`m`)

Mide 5 s con ambos ojos abiertos (se descartan los primeros 0.7 s) y evalúa la mediana. Pide al paciente que mire a la cámara. Si hay desviación, la guarda (origen `medicion_m`); si faltan datos válidos, informa de "datos insuficientes".

### Prueba de cobertura (`c`)

Distingue **tropía** (desviación manifiesta) de **foria** (desviación latente que solo aparece al tapar un ojo). Es guiada, en tres fases:

1. Elige el ojo a cubrir con `o` (OD, derecho del paciente) o `i` (OI).
2. **Fase 1/3** (3 s): ambos ojos abiertos, el paciente mira un punto fijo.
3. **Fase 2/3** (2.5 s): se cubre el ojo elegido con una paleta, sin tocar la cara, y se pulsa `ESPACIO`.
4. **Fase 3/3**: se retira la cubierta y se pulsa `ESPACIO` en ese momento; el paciente no mueve la mirada.

Lógica del resultado:

- Si al tapar un ojo el **otro** se mueve para fijar, ese otro estaba desviado: **tropía**.
- Si hay desviación manifiesta pero tapar no mueve al otro, el desviado es el tapado.
- Si no hay tropía pero el ojo tapado se mueve para refijar al destaparlo: **foria** (la desviación latente es opuesta a ese movimiento).
- Si nada supera el umbral de refijación: sin desviación significativa.

El texto indica el tipo (endo/exo, hiper/hipo) y la magnitud en mm, grados y Δ. `ESC` cancela la prueba en cualquier fase.

### Calibración (`k`)

El sujeto fija la cámara 3 s (se descartan los primeros 0.5 s) y se mide el **ruido** de la vergencia. Los umbrales pasan a ser `max(umbral de config.json, 4 × ruido)`: **solo suben, nunca bajan**, para no ocultar un estrabismo real.

- Se guarda en `calibracion.json` y se **carga sola al arrancar**, también con `--sin-ventana`.
- Se copia además en la carpeta de la sesión.
- Para repetirla con otro paciente, pulsa `k` de nuevo. Con `--sin-calibracion` se parte de los umbrales de `config.json`.
- Si los ojos se ven poco, la calibración falla y se pide repetirla.

### Guardado de capturas

Una captura son **dos imágenes** (la marcada, con los iris dibujados y los textos, y la limpia, sin dibujos, para examinarla) más una fila en `registro.csv`. Se guarda cuando:

| Origen (`origen` en el CSV) | Cuándo |
|-----------------------------|--------|
| `automatico_desviacion` | El monitor en vivo detecta una desviación sostenida |
| `automatico_normalizado` | La medición vuelve a la normalidad tras una desviación guardada |
| `manual` | Se pulsa `s` |
| `medicion_m` | Una medición `m` termina con desviación |
| `cover_c` | Un cover test termina con tropía o foria |

**Casos sin desviación:** para no llenar el registro, no se guardan de forma continua. Solo se guarda **uno** cuando, después de haber guardado una desviación, la medición vuelve a la normalidad de forma sostenida (`tipo = ninguna`). Hasta que haya otra desviación no se guarda ninguno más. Con `s` se puede guardar en cualquier momento el estado actual, con o sin desviación; si en el último segundo no se han medido ambos ojos, queda como `insuficiente`.

### Avisos

- **Montaje:** en pantalla (naranja, abajo a la izquierda, como `Montaje: ...`) cuando el encuadre, la distancia o la postura pueden degradar la medición:

  | Aviso | Cuándo aparece |
  |-------|----------------|
  | `muy lejos` | El ancho de la cara es menos del 18 % del ancho de la imagen |
  | `muy cerca` | La cara ocupa más del 75 % del ancho |
  | `cara descentrada` | El centro de la cara está muy separado del centro de la imagen |
  | `cabeza inclinada` | Inclinación de más de 20° |
  | `cabeza girada` | La nariz está claramente más cerca de un pómulo que del otro |
  | `iris muy pequeno (acerquese)` | El iris mide menos de 9 píxeles: la medida en mm deja de ser fiable |

  Junto a la vergencia se muestra una distancia estimada a la cámara (`~NN cm`), orientativa: depende de `fov_horizontal_grados`. Estos umbrales son valores razonables sin ajustar a una cámara concreta.
- **Sin ver la cara:** si pasan `segundos_sin_vista` (3 s) sin cara o con la cabeza girada, aparece `NO SE VE LA CARA hace N s`, suena un aviso y el tramo queda en `incidencias.csv`. Los parpadeos cortos no cuentan.
- **Sonido:** un aviso discreto al guardar una desviación (más suave al guardar el caso normal) y al perder de vista la cara. Se desactiva con `"sonido": false`.
- **Frame descartado:** la línea de información muestra el motivo entre corchetes (ver la tabla de descartes).

Con `--sin-ventana` los avisos de montaje no se ven; solo quedan en la columna `aviso_montaje` de cada captura.

### Modo sin ventana (`--sin-ventana`)

```bash
python strabismusD.py --sin-ventana --paciente P01
```

Pensado para vigilar mientras el paciente hace otra cosa (por ejemplo, jugar). No abre ventana: solo vigila con la cámara y guarda desviaciones. No hay teclas (no se puede usar `s`, `m`, `c` ni `k`), así que conviene calibrar antes en el modo normal: la calibración guardada se carga sola. Se sale con `Ctrl+C`.

### Cerrar y minimizar

- **Minimizar** no cierra la app: sigue detectando y guardando. Si al minimizar la detección se ralentiza (modo de eficiencia de Windows 11), usa `--sin-ventana`.
- **Cerrar con la X, `q` o `Ctrl+C`** termina el programa, libera la cámara y **genera el informe final** (resumen, incidencias y gráfica). Con un segundo `Ctrl+C` durante ese proceso, el informe se pierde; espera al mensaje `Gráfica: ...`.
- Matar el proceso desde el administrador de tareas no genera informe final; el `registro.csv` sí existe, porque se escribe en cada captura.

## Resultados de cada sesión

Cada ejecución crea su propia carpeta, `estrabismo_AAAAMMDD_HHMMSS[_COD]/`, dentro de `resultados/` (configurable con `carpeta_resultados`), así que varios pacientes el mismo día no se mezclan:

```
estrabismo_AAAAMMDD_HHMMSS_P01/
├── estrabismo # N a_HHMMSS_mmm_marcada.png   con marcas y textos
├── estrabismo # N a_HHMMSS_mmm_limpia.png    sin dibujos, para examinarla
├── calibracion.json    copia de la calibración, si se hizo con k
└── Informe/
    ├── registro.csv        una fila por captura
    ├── resumen.csv         totales de la sesión
    ├── incidencias.csv     tramos sin ver la cara (si los hubo)
    └── grafica_vergencia.png
```

Los CSV usan `;` como separador y codificación `utf-8-sig`: se abren directamente en Excel con acentos y columnas correctos.

### `registro.csv`

Una fila por captura.

| Columna | Contenido |
|---------|-----------|
| `numero`, `fecha`, `hora` | Contador de la sesión, fecha y hora con milisegundos |
| `origen` | Qué provocó la captura (ver la tabla de guardado) |
| `tipo` | `tropia`, `foria`, `ninguna` o `insuficiente` |
| `ojo` | Ojo desviado (`od`/`oi`); vacío si no se pudo determinar |
| `desv_horizontal_mm` / `_grados` / `_dp` | Desviación horizontal; negativa = exo, positiva = endo |
| `desv_vertical_mm` / `_grados` / `_dp` | Desviación vertical; positiva = hiper, negativa = hipo |
| `vergencia_mm`, `disparidad_vertical_mm` | Medidas en bruto de la evaluación binocular |
| `distancia_est_cm`, `iris_px` | Distancia estimada a la cámara y diámetro del iris en píxeles |
| `aviso_montaje` | Avisos de montaje activos en ese momento |
| `descripcion` | Texto completo del resultado |
| `umbral_horizontal_mm`, `umbral_vertical_mm`, `umbral_refijacion_mm` | Umbrales usados |
| `imagen_marcada`, `imagen_limpia` | Rutas de las imágenes, relativas al CSV (`../...`) |

### `resumen.csv`

Dos columnas (`clave;valor`), escrito al cerrar:

| Clave | Contenido |
|-------|-----------|
| `sesion_inicio`, `sesion_fin`, `duracion_s`, `paciente` | Datos de la sesión |
| `frames_total`, `frames_con_cara_pct`, `frames_validos_pct` | Calidad de la señal |
| `frames_evaluados_en_vivo`, `frames_con_desviacion_pct` | Fracción del monitor en vivo con desviación (solo cuentan los frames con medición nueva de ambos ojos) |
| `desviacion_media_mm`, `desviacion_max_mm` | Magnitud de las desviaciones detectadas |
| `capturas_total`, `capturas_<tipo>`, `capturas_<tipo>_<ojo>`, `capturas_manuales` | Capturas guardadas por tipo y por ojo |
| `distancia_mediana_est_cm` | Distancia mediana estimada |
| `sin_vista_incidencias`, `sin_vista_segundos` | Pérdidas de vista |
| `frames_descartados[<motivo>]` | Frames descartados por cada motivo |
| `calibrado`, `umbral_*` | Si había calibración y umbrales usados |

Sirve, sobre todo, para medir el ruido sin guardar fotos de más: si `frames_con_desviacion_pct` es alto en una persona sin estrabismo, el montaje necesita ajuste.

### `incidencias.csv`

Un tramo por fila (`inicio_s`, `fin_s`, `duracion_s`, `motivo`) en los que no se vio la cara, o estaba girada, durante al menos `segundos_sin_vista`. Los tiempos son segundos desde el inicio de la sesión.

### `grafica_vergencia.png`

Vergencia (azul) y disparidad vertical (naranja) en el tiempo, con:

- la **zona normal** (±`horizontal_mm`) sombreada en verde;
- los **tramos sin ver la cara** en gris;
- una línea vertical por cada **captura guardada** (roja: desviación, verde: normalizado);
- un **corte en las líneas** cuando pasa más de 1 segundo sin medir ambos ojos.

Muestra si la desviación es constante, intermitente o un sesgo del montaje. Solo se genera si hubo mediciones válidas en el monitor en vivo.

### CSV abierto en Excel

Si un CSV está abierto en Excel, Windows lo bloquea. Las imágenes se guardan igualmente y las filas quedan en cola hasta el siguiente guardado (se reintenta también al cerrar). Consulta los CSV en una copia mientras la app corre.

## Configuración (`config.json`)

### Cómo configurarlo

1. Abre [config.json](config.json), en la carpeta del prototipo, con cualquier editor de texto.
2. Cambia solo los valores que necesites. Puedes borrar las claves que no quieras tocar: se usan los valores por defecto.
3. Guarda el archivo y **vuelve a abrir la app**. La configuración se lee solo al arrancar, no mientras corre.

Ejemplo mínimo (cámara externa, sin sonido, resultados en otra unidad):

```json
{
  "camara": 1,
  "sonido": false,
  "carpeta_resultados": "D:/estrabismo/resultados"
}
```

Ejemplo más estricto en la detección (tarda más en saltar, menos falsos positivos):

```json
{
  "frames_persistencia": 20,
  "umbrales": { "horizontal_mm": 1.5 }
}
```

Reglas del formato:

- Es JSON estricto: comillas dobles, **sin comentarios** y **sin coma al final** del último elemento.
- Los booleanos se escriben en minúscula: `true` / `false`.
- En las rutas de Windows usa `/` (por ejemplo `"D:/datos"`) o `\\` doble (`"D:\\datos"`), nunca una sola `\`.
- `resolucion` debe ser una lista de dos números: `[ancho, alto]`.
- Los números enteros (`camara`, `ventana_vivo`, `frames_persistencia`) no deben llevar decimales.
- En `umbrales` puedes indicar solo los que cambies; el resto conserva su valor por defecto.

Qué pasa si hay un error:

- Si el archivo no existe, se usan todos los valores por defecto.
- Si el JSON está mal escrito, la app lo avisa en la consola (`config.json inválido ...`) y usa los valores por defecto.
- Si una clave tiene un tipo incorrecto (por ejemplo `"sonido": "no"`) o no existe, esa clave se ignora y se usa el valor por defecto.
- Si un número está **fuera del rango válido** (ver la tabla de claves), la app lo avisa en la consola y usa el valor por defecto de esa clave.

Orden de prioridad, de mayor a menor:

1. **Opciones de la línea de comandos** (`--camara`, `--config`, `--sin-calibracion`...).
2. **`calibracion.json`**, si existe: sustituye a los `umbrales` de `config.json`. Si quieres que valgan los de `config.json`, usa `--sin-calibracion` o borra `calibracion.json`.
3. **`config.json`**.
4. Valores por defecto del programa.

Para usar varias configuraciones (por ejemplo, una por cámara o por sala) guarda copias con otro nombre y elige una al arrancar:

```bash
python strabismusD.py --config config_sala2.json
```

Los umbrales de `config.json` son además la **base de la calibración**: `k` los sube si el ruido lo exige, pero nunca los baja por debajo de ellos.

### Claves

Los valores que falten o sean inválidos se sustituyen por los de por defecto.

| Clave | Por defecto | Rango válido | Significado |
|-------|-------------|--------------|-------------|
| `camara` | `0` | entero 0 – 20 | Índice de la cámara (se puede sobrescribir con `--camara`) |
| `resolucion` | `[1280, 960]` | enteros 160 – 8192 | Resolución pedida a la cámara (si no la admite, usa otra) |
| `fov_horizontal_grados` | `65.0` | 20 – 150 | Campo de visión horizontal, para estimar la distancia |
| `ventana_vivo` | `20` | entero 4 – 300 | Frames para la mediana del monitor en vivo |
| `frames_persistencia` | `12` | entero 1 – 600 | Mediciones seguidas para marcar un evento |
| `duracion_ruido_s` | `3.0` | 1 – 60 | Duración de la calibración (`k`) |
| `duracion_medicion_s` | `5.0` | 1 – 60 | Duración de la medición (`m`) |
| `segundos_sin_vista` | `3.0` | 0.5 – 600 | Segundos sin ver la cara antes de avisar |
| `sonido` | `true` | `true` / `false` | Avisos sonoros |
| `carpeta_resultados` | `"resultados"` | texto no vacío | Dónde se crean las sesiones (relativa a la carpeta del prototipo o ruta absoluta) |
| `umbrales.horizontal_mm` | `1.0` | 0.1 – 20 | Vergencia que cuenta como desviación horizontal |
| `umbrales.vertical_mm` | `0.8` | 0.1 – 20 | Disparidad vertical que cuenta como desviación |
| `umbrales.refijacion_mm` | `0.7` | 0.1 – 20 | Movimiento de refijación en el cover test |
| `umbrales.apertura_min` | `0.18` | 0.01 – 0.9 | Apertura palpebral mínima (por debajo, parpadeo) |
| `umbrales.giro_max` | `0.20` | 0.01 – 0.9 | Asimetría nariz-pómulos tolerada |

El `calibracion.json` también se comprueba: si tiene valores fuera de rango se ignora.

## Estructura del proyecto

```
prototipo_python/
├── strabismusD.py        punto de entrada (python strabismusD.py)
├── config.json           configuración
├── calibracion.json      calibración guardada (se genera con k; no se versiona)
├── requirements.txt
├── pytest.ini
├── strabismus/           código
│   ├── app.py            interfaz, cámara y opciones de línea de comandos
│   ├── sesion.py         máquina de estados (pruebas, monitor en vivo, eventos)
│   ├── analisis.py       medición, análisis y chequeo de montaje (sin cámara)
│   ├── informe.py        capturas, CSV, resumen, incidencias y gráfica
│   └── config.py         lectura de config.json y calibración
├── tests/                pruebas automáticas (pytest)
├── docs/                 plan de pruebas manuales
└── resultados/           una carpeta por sesión (no se versiona)
```

`analisis.py`, `sesion.py`, `informe.py` y `config.py` no dependen de la cámara ni de MediaPipe, por lo que se prueban con datos sintéticos. Solo `app.py` usa OpenCV y MediaPipe.

## Pruebas

```bash
pytest
```

Incluyen una prueba de extremo a extremo (`tests/test_app.py`) que ejecuta la app completa con una cámara y un MediaPipe simulados, y una prueba con entradas aleatorias de la máquina de estados. Cubren la medición (mm, invariancia a la inclinación y a la distancia, parpadeo, cabeza girada), el cover test, la calibración, el chequeo de montaje, la configuración, la lógica de eventos (un solo caso normal tras una desviación, `s`, pérdidas de vista) y la escritura de CSV, resumen y gráfica.

Para comprobar la app con la cámara real (lo que `pytest` no cubre) hay un plan de pruebas manuales en [docs/casos_de_prueba.md](docs/casos_de_prueba.md).

## Limitaciones y problemas frecuentes

- **Es un cribado:** no distingue por sí solo una desviación real de un sesgo del montaje. Si una persona sin estrabismo da detecciones, calibra con `k` y revisa los avisos de montaje y `resumen.csv`.
- **Resolución:** si la cámara no admite la pedida, usa otra (por ejemplo 1280x720); no afecta a la medición, que se expresa en mm.
- **`AttributeError: 'MessageFactory' object has no attribute 'GetPrototype'`:** protobuf demasiado nuevo para mediapipe. Ejecuta `pip install "protobuf>=4.25.3,<5"`.
- **Mensajes `INFO`/`W0000` de MediaPipe:** son logs internos; se silencian con `GLOG_minloglevel`. Si alguno sigue saliendo, lo escribe código nativo.
- **Cámara ocupada:** si otra aplicación usa la cámara, prueba con `--camara N`.

## Licencia

Ver [LICENSE](../LICENSE).
