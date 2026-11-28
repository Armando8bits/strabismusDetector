# Casos de prueba manuales

Plan de pruebas con **cámara real y una persona**. Complementa las pruebas automáticas (`pytest`), que cubren la lógica con datos sintéticos pero no la cámara, la iluminación, la ventana ni el comportamiento de Windows.

> Es un cribado: estas pruebas verifican que la app mide y registra de forma coherente, no que diagnostique.

## Cómo usar este documento

- Ejecuta cada caso, anota el resultado en la columna **Res.** (`OK` / `FALLA` / `N/A`) y las observaciones en **Notas**.
- Cada sesión crea su carpeta en `resultados/`; revisa ahí los archivos cuando el caso lo pida.
- Para identificar cada ejecución usa un código: `python strabismusD.py --paciente CP-07`.
- Los comandos se ejecutan desde la carpeta `prototipo_python/`.
- Antes de empezar: `pip install -r requirements.txt` y `pytest` en verde.

### Material

- Un voluntario **sin estrabismo conocido** (control) y, si es posible, otro con estrabismo diagnosticado.
- Una paleta o cartulina para el cover test.
- Buena luz frontal, cámara a la altura de los ojos, 40–70 cm.
- Opcional: una segunda cámara y unas gafas.

---

## 1. Arranque y cierre

| ID | Pasos | Resultado esperado | Res. | Notas |
|----|-------|--------------------|------|-------|
| A-01 | `python strabismusD.py` | Se abre la ventana con la imagen en espejo, las etiquetas OI (izquierda) y OD (derecha) y el aviso de cribado. La consola muestra la resolución, si hay calibración y la carpeta de la sesión | | |
| A-02 | `python strabismusD.py --camara 9` (índice inexistente) | Mensaje `No se pudo abrir la cámara 9...` y el programa termina sin error ni cuelgue | | |
| A-03 | Cerrar con la **X** de la ventana | El programa termina, la luz de la cámara se apaga y la consola muestra `Resumen: ...` y `Gráfica: ...` (si hubo datos) | | |
| A-04 | Pulsar `q` | Igual que A-03 | | |
| A-05 | En la consola, `Ctrl+C` | Igual que A-03; no queda ningún proceso de Python en el administrador de tareas | | |
| A-06 | **Minimizar** la ventana 30 s y restaurarla | La app sigue abierta; durante la minimización siguen apareciendo mensajes en la consola si se provoca una desviación (ver B-03) | | |
| A-07 | Minimizar y comprobar el rendimiento 2 min (modo de eficiencia de Windows 11) | La detección no se ralentiza de forma apreciable. Si lo hace, anotarlo: se recomienda `--sin-ventana` | | |
| A-08 | Dos `Ctrl+C` seguidos durante el informe final | Se interrumpe el informe; no hay error grave. Anotar qué archivos quedaron | | |
| A-09 | Arrancar dos veces seguidas en menos de un segundo | Dos carpetas distintas (la segunda con sufijo `_2`) | | |

## 2. Encuadre y avisos de montaje

Sujeto de control, buena luz. Los avisos salen en naranja, abajo a la izquierda, como `Montaje: ...`.

| ID | Pasos | Resultado esperado | Res. | Notas |
|----|-------|--------------------|------|-------|
| M-01 | Cara centrada a 50 cm, mirando a la cámara | Sin avisos de montaje; se muestra `~NN cm` coherente con la distancia real (anotar error) | | |
| M-02 | Alejarse hasta unos 150 cm | Aparece `muy lejos` y/o `iris muy pequeno (acerquese)` | | |
| M-03 | Acercarse mucho (15–20 cm) | Aparece `muy cerca` | | |
| M-04 | Desplazarse hacia un borde de la imagen | Aparece `cara descentrada` | | |
| M-05 | Inclinar la cabeza unos 30° (oreja al hombro) | Aparece `cabeza inclinada`; la vergencia mostrada **no cambia** de forma notable | | |
| M-06 | Girar la cabeza hacia un lado (~25°) | Aparece `cabeza girada` y la línea de información muestra `[cabeza girada]` | | |
| M-07 | Volver a la posición correcta | Los avisos desaparecen | | |
| M-08 | Anotar a qué distancia y ángulo aparece cada aviso | Sirve para ajustar los umbrales (18 %, 75 %, 20°, 9 px) a esta cámara | | |

## 3. Monitor en vivo

| ID | Pasos | Resultado esperado | Res. | Notas |
|----|-------|--------------------|------|-------|
| V-01 | Control mirando a la cámara 60 s | Vergencia y vertical cercanas a 0 (anotar el rango observado). **Sin capturas** guardadas | | |
| V-02 | Control mirando a puntos lejanos: izquierda, derecha, arriba, abajo (5 s cada uno) | La vergencia sigue ~0 (la mirada conjugada no es desviación). Sin capturas | | |
| V-03 | Control con **ojos cruzados** voluntariamente (bizquear) durante 3 s | Se detecta una desviación con vergencia positiva (`endotropía`); se guarda una captura de origen `automatico_desviacion` y suena un aviso | | |
| V-04 | Mantener los ojos cruzados 10 s más | **No** se guardan capturas adicionales mientras la desviación continúa | | |
| V-05 | Volver a mirar normal y esperar 5 s | Se guarda **una** captura `automatico_normalizado` (tipo `ninguna`) y suena un aviso suave | | |
| V-06 | Seguir mirando normal 30 s | No se guardan más capturas | | |
| V-07 | Bizquear de nuevo | Se vuelve a detectar y guardar (nuevo ciclo) | | |
| V-08 | Parpadear de forma normal 20 veces | No se genera ninguna captura | | |
| V-09 | Pulsar `s` en modo en vivo, sin desviación | Se guarda una captura `manual` con tipo `ninguna` y la vergencia en el CSV | | |
| V-10 | Con una persona con estrabismo conocido: mirar a la cámara 30 s | Se detecta la desviación; anotar tipo, ojo probable y magnitud frente al diagnóstico | | |
| V-11 | Bizquear un instante (menos de lo necesario para detectar) y salir de plano | **No** se guarda ninguna captura estando fuera de plano; la vergencia pasa a `--` en 1 s | | |
| V-12 | Salir de plano 5 s y pulsar `s` | Captura `manual` de tipo `insuficiente`, sin valores de desviación | | |
| V-13 | Con una desviación ya guardada, salir de plano 5 s y volver bizqueando | No se guarda una captura nueva hasta que antes se mida normal | | |

## 4. Medición binocular (`m`)

| ID | Pasos | Resultado esperado | Res. | Notas |
|----|-------|--------------------|------|-------|
| B-01 | Pulsar `m`, mirar a la cámara 5 s | Barra de progreso; al terminar, resultado en la barra superior y en la consola. Para un control: `NINGUNA` | | |
| B-02 | Pulsar `m` con los ojos cruzados | Resultado `TROPIA` (endo); se guarda una captura de origen `medicion_m` | | |
| B-03 | Pulsar `m` y tapar la cara con la mano | Resultado `INSUFICIENTE` (datos insuficientes); no se guarda captura | | |
| B-04 | Pulsar `m` y `ESC` a mitad | Mensaje `Cancelado.`; no se guarda nada y el monitor en vivo vuelve limpio | | |
| B-05 | Pulsar `m` durante otra prueba en curso | Se ignora | | |

## 5. Prueba de cobertura (`c`)

Con la paleta; sin tocar la cara.

| ID | Pasos | Resultado esperado | Res. | Notas |
|----|-------|--------------------|------|-------|
| C-01 | `c`, `o` (cubrir OD), fase 1 mirando un punto fijo | Mensaje `Fase 1/3` y progreso de 3 s | | |
| C-02 | Cubrir OD y pulsar `ESPACIO` | `Fase 2/3` durante 2.5 s | | |
| C-03 | Retirar la cubierta y pulsar `ESPACIO` en ese momento | `Fase 3/3`; al terminar, resultado `NINGUNA` en un control | | |
| C-04 | Repetir cubriendo OI (`i`) | Resultado coherente con C-03 | | |
| C-05 | Persona con tropía conocida | Resultado `TROPIA`; el ojo desviado coincide con el real | | |
| C-06 | Persona con foria conocida (si está disponible) | Resultado `FORIA` con el tipo (exo/endo) esperado | | |
| C-07 | Pulsar `ESC` en cada fase | Cancela y vuelve al modo en vivo | | |
| C-08 | Moverse mucho o apartar la mirada durante la prueba | Resultado `INSUFICIENTE` o dudoso; anotar | | |
| C-09 | Pulsar `s` durante el cover test | Se ignora (solo funciona en modo en vivo) | | |
| C-10 | Si la prueba termina con desviación | Se guarda una captura de origen `cover_c` | | |

## 6. Calibración (`k`)

| ID | Pasos | Resultado esperado | Res. | Notas |
|----|-------|--------------------|------|-------|
| K-01 | Borrar `calibracion.json`, arrancar | La consola dice `Sin calibración guardada...` | | |
| K-02 | Pulsar `k`, fijar la cámara 3 s sin mover la cabeza | Mensaje `Ruido X mm -> umbral horizontal ...`; se crea `calibracion.json` y una copia en la carpeta de la sesión | | |
| K-03 | Cerrar y volver a abrir | La consola dice `Calibración cargada...` con los mismos umbrales | | |
| K-04 | Abrir con `--sin-calibracion` | Se usan los umbrales de `config.json` (consola sin calibración) | | |
| K-05 | Calibrar con la cara tapada o muy lejos | `Calibracion fallida: ojos poco visibles. Repita (k).`; no se modifica `calibracion.json` | | |
| K-06 | Calibrar en un montaje ruidoso (poca luz) | El umbral **sube** respecto a `config.json`; nunca baja | | |
| K-07 | Tras calibrar, repetir V-01 y V-03 | Menos ruido en V-01 y sigue detectándose V-03 | | |
| K-08 | Cambiar de persona y repetir `k` | La calibración se actualiza; la copia de la sesión nueva tiene los valores nuevos | | |

## 7. Pérdida de vista

| ID | Pasos | Resultado esperado | Res. | Notas |
|----|-------|--------------------|------|-------|
| S-01 | Tapar la cámara o salir de plano 2 s y volver | Sin aviso (menos de 3 s) y sin incidencia | | |
| S-02 | Salir de plano 6 s | A los 3 s: texto `NO SE VE LA CARA hace N s`, consola con `Aviso:` y sonido (una sola vez) | | |
| S-03 | Volver | El aviso desaparece; al cerrar, `incidencias.csv` tiene una fila con ~6 s y motivo `sin cara` | | |
| S-04 | Girar la cabeza mucho 5 s | Igual que S-02 con motivo `cabeza girada` | | |
| S-05 | Tras S-02, comprobar `resumen.csv` | `sin_vista_incidencias` = 1 y `sin_vista_segundos` ≈ duración | | |

## 8. Archivos generados

Tras una sesión con al menos una desviación y su normalización (V-03 a V-05).

| ID | Comprobación | Resultado esperado | Res. | Notas |
|----|--------------|--------------------|------|-------|
| F-01 | Carpeta `resultados/estrabismo_AAAAMMDD_HHMMSS_COD/` | Existe; el código del paciente está en el nombre | | |
| F-02 | Imágenes de la captura | Para cada captura hay `_marcada.png` (con iris verdes y textos) y `_limpia.png` (sin dibujos), con la misma posición | | |
| F-03 | `Informe/registro.csv` abierto en Excel | Se ve bien (acentos y columnas separadas); una fila por captura con `origen` correcto | | |
| F-04 | Rutas de imagen del CSV | `../estrabismo # N ...png` apunta a archivos que existen | | |
| F-05 | Signos | Exotropía con `desv_horizontal_mm` negativa, endotropía positiva; grados y Δ con el mismo signo | | |
| F-06 | `Informe/resumen.csv` | Totales coherentes con las capturas; `frames_con_cara_pct` y `frames_validos_pct` razonables | | |
| F-07 | `Informe/grafica_vergencia.png` | Muestra la vergencia en el tiempo, la zona normal, las capturas (líneas) y los tramos sin cara (gris) | | |
| F-08 | Abrir `registro.csv` en Excel y provocar una captura | Aviso `No se pudo escribir registro.csv`; las imágenes se guardan; al cerrar Excel, la fila pendiente se escribe en el siguiente guardado | | |
| F-09 | Dos pacientes seguidos el mismo día | Dos carpetas separadas; ningún archivo mezclado | | |
| F-10 | Sesión sin ninguna medición válida (cámara tapada todo el tiempo) | Cierra sin error; no hay gráfica; `resumen.csv` con `frames_con_cara_pct` = 0 | | |

## 9. Modo sin ventana

| ID | Pasos | Resultado esperado | Res. | Notas |
|----|-------|--------------------|------|-------|
| W-01 | `python strabismusD.py --sin-ventana --paciente CP-08` | No se abre ventana; la consola dice `Modo sin ventana...`; la luz de la cámara se enciende | | |
| W-02 | Provocar una desviación (V-03) | Se guarda la captura y la consola lo indica | | |
| W-03 | Abrir un juego a pantalla completa con el monitor corriendo 5 min | La app sigue guardando; anotar si el juego o la app se ralentizan | | |
| W-04 | `Ctrl+C` | Termina, libera la cámara y genera el informe | | |
| W-05 | Con una calibración guardada | Se carga sola (consola) | | |
| W-06 | Pulsar `s` o `m` en este modo | No hay efecto (no hay teclado de la app) | | |
| W-07 | Comprobar la columna `aviso_montaje` de las capturas | Refleja el estado del montaje en ese momento | | |

## 10. Configuración

| ID | Pasos | Resultado esperado | Res. | Notas |
|----|-------|--------------------|------|-------|
| G-01 | `"sonido": false` y arrancar | Ningún sonido en las capturas ni en las pérdidas de vista | | |
| G-02 | `"frames_persistencia": 30` | La detección tarda más en saltar en V-03 | | |
| G-03 | `"carpeta_resultados": "D:/prueba"` | Las sesiones se crean ahí | | |
| G-04 | `"fov_horizontal_grados": 0` | Mensaje `config: valor inválido ...`; se usa 65 | | |
| G-05 | JSON mal escrito (coma sobrante) | Mensaje `config.json inválido ...` y se usan los valores por defecto | | |
| G-06 | Borrar `config.json` | Arranca con los valores por defecto | | |
| G-07 | `--config otra.json` | Usa ese archivo | | |
| G-08 | `"umbrales": {"horizontal_mm": 0.3}` | Más sensible: aparecen más detecciones en V-01 (anotar cuántas) | | |
| G-09 | `"resolucion": [640, 480]` | La consola muestra esa resolución y la medición sigue siendo coherente (comparar con M-01) | | |

## 11. Condiciones adversas (falsos positivos)

Con el sujeto de control. Anotar si aparecen capturas de desviación **que no deberían**.

| ID | Condición | Resultado esperado | Res. | Notas |
|----|-----------|--------------------|------|-------|
| N-01 | Poca luz | Más descartes; sin capturas falsas, o la calibración sube los umbrales | | |
| N-02 | Contraluz (ventana detrás) | Aviso de iris pequeño o muchos descartes; sin capturas falsas | | |
| N-03 | Gafas sin reflejos | Mismo resultado que sin gafas | | |
| N-04 | Gafas con reflejos fuertes | Anotar el efecto | | |
| N-05 | Cámara descentrada respecto a la pantalla que mira el sujeto | Anotar la vergencia media; si es sistemática, es un sesgo del montaje | | |
| N-06 | Mirar a la cámara a 25 cm (muy cerca, convergiendo) | Puede aparecer endotropía por convergencia natural; anotar | | |
| N-07 | Mirar un punto muy lejano fuera de la cámara | Puede aparecer divergencia leve; anotar | | |
| N-08 | Sesión larga (30 min) con el sujeto mirando una pantalla | Revisar `resumen.csv` y la gráfica: si hay muchas detecciones, el montaje o los umbrales necesitan ajuste | | |
| N-09 | Dos personas en cuadro | Se mide una sola cara; anotar cuál y si cambia de forma errática | | |

## 12. Interfaz

| ID | Pasos | Resultado esperado | Res. | Notas |
|----|-------|--------------------|------|-------|
| U-01 | Redimensionar la ventana | La imagen se escala; los textos siguen legibles | | |
| U-02 | Comprobar las etiquetas OI/OD | OI a la izquierda y OD a la derecha en pantalla; al taparte el ojo derecho del paciente, la medición lo trata como OD | | |
| U-03 | Mensajes largos (resultado de cover test) | El texto no se sale de la barra superior de forma ilegible | | |
| U-04 | Revisar los acentos y símbolos en pantalla | Se muestran sin caracteres raros (la barra usa texto sin acentos) | | |

---

## Registro de ejecución

| Campo | Valor |
|-------|-------|
| Fecha | |
| Probador | |
| Versión / commit | |
| Sistema operativo | |
| Cámara y resolución | |
| Distancia e iluminación | |
| Casos con FALLA | |
| Observaciones generales | |

## Qué cubren las pruebas automáticas

Para no repetirlo a mano, `pytest` ya verifica con datos sintéticos: la medición en mm (independiente de la distancia y la inclinación), el descarte por parpadeo y cabeza girada, la lógica del cover test, la calibración, los avisos de montaje, la validación de configuración, la lógica de eventos (un solo caso normal tras una desviación), las pérdidas de vista, la escritura de CSV, resumen y gráfica, y una sesión completa con cámara simulada.
