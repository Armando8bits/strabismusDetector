# Detector de Estrabismo (Flutter, Android)

Versión para teléfono del [prototipo en Python](../prototipo_python/README.md). Mide la posición del iris de cada ojo con MediaPipe FaceMesh, estima si hay desviación ocular y deja un informe de cada sesión.

> **Aviso:** no es un dispositivo médico ni un diagnóstico. Todo valor en grados o dioptrías prismáticas es una **estimación**.

La medición, los umbrales, el cover test, la calibración y los archivos de salida son los descritos en el [README del prototipo](../prototipo_python/README.md#cómo-funciona). Aquí solo se explica lo que cambia en el teléfono.

## Requisitos e instalación

- Flutter 3.38 o posterior y el SDK de Android.
- Teléfono con Android 7.0 (API 24) o posterior, de 64 bits (`arm64-v8a`), o un emulador `x86_64`. Los teléfonos de 32 bits no están soportados.

```bash
cd flutter_app
flutter pub get
flutter run                                   # en el teléfono conectado
flutter build apk --release --target-platform android-arm64   # APK para instalar
```

Para preparar el teléfono (depuración por USB), siga [CONFIGURAR_TELEFONO.md](CONFIGURAR_TELEFONO.md).

No use `--split-per-abi`: choca con el filtro de arquitecturas de `android/app/build.gradle.kts`. La primera compilación tarda varios minutos y Gradle descarga el NDK que pide el plugin de MediaPipe. El APK de release se firma con las claves de depuración: antes de distribuir la app hay que configurar una firma propia.

### Probar en el emulador con la webcam del equipo

Para abrirlo (o volver a abrirlo), en PowerShell:

```powershell
& "$env:LOCALAPPDATA\Android\Sdk\emulator\emulator.exe" -avd Medium_Phone_API_36.1 -camera-front webcam0
```

Cuando termine de arrancar, en otra terminal, desde la raíz del proyecto:

```powershell
cd flutter_app
flutter run --release -d emulator-5554
```

`Medium_Phone_API_36.1` es el nombre del emulador de este equipo; `emulator.exe -list-avds` muestra los disponibles y `-webcam-list` las webcams detectadas. Cierre antes cualquier programa que use la webcam, incluida la versión Python.

Limitación del emulador (comprobada con la versión 36.3.10 y una webcam 16:9): con la resolución 720p o 1080p solo llega a Android el **lado izquierdo** de la imagen de la webcam (del 0 al 45 % de su ancho), así que una persona centrada queda fuera de cuadro. La app de cámara de Android muestra el mismo recorte. En **Ajustes**, elija **480p**: llega más ancho (del 6 al 70 %), todavía algo descentrado. Sirve para probar las funciones, no para ajustar umbrales.

## Uso

1. En la pantalla inicial: código de paciente (opcional), cámara frontal o trasera, y si se usa la calibración guardada.
2. **Iniciar sesión** y conceder el permiso de cámara. El monitor en vivo empieza solo.
3. Usar los botones. La **X** (o *atrás*) termina la sesión y abre el informe.

| Escritorio | Teléfono |
|------------|----------|
| `m` | **Medir** |
| `c`, luego `o` / `i` | **Cover test**, luego **Cubrir OD** / **Cubrir OI** |
| `ESPACIO` | **Ya cubrí** y **Retirada** |
| `k` | **Calibrar** |
| `s` | **Guardar** |
| `ESC` | **Cancelar** |
| `q` | **X** |
| `--paciente` | Campo *Código de paciente* |
| `--camara` | Selector frontal / trasera |
| `--sin-calibracion` | Interruptor *Usar calibración guardada* |
| `--sin-ventana` | Botón de la luna: **modo vigilancia** |
| `config.json` | Pantalla **Ajustes** |

- **Cámara frontal:** la persona se examina frente a la pantalla. La vista está en espejo (OD del paciente a la derecha).
- **Cámara trasera:** el examinador apunta al paciente. Sin espejo (OD del paciente a la izquierda).
- En ambos casos se mide sin espejar y cada iris lleva su etiqueta **OD** / **OI**. Para el cover test conviene un soporte, porque hay que sujetar la paleta y tocar la pantalla.

### Modo vigilancia

Atenúa la pantalla y muestra solo el número de capturas. Sigue detectando, guardando y avisando; se vuelve tocando la pantalla.

A diferencia de `--sin-ventana`, **la app debe seguir en primer plano**: si se minimiza o se bloquea el teléfono, Android quita la cámara. La prueba en curso se cancela, se escribe un informe provisional y la sesión continúa al volver.

Si la cámara deja de entregar imágenes sin dar error, la app la reinicia sola; tras tres intentos sin éxito avisa y ofrece **Reintentar**.

## Resultados

Cada sesión crea la misma carpeta y los mismos archivos que la versión Python (`registro.csv`, `resumen.csv`, `incidencias.csv`, `grafica_vergencia.png` y las imágenes marcada y limpia).

- Se guardan en el **almacenamiento privado** de la app: no aparecen en la galería y Android no los copia a la nube.
- Se ven en **Sesiones guardadas** y se exportan como ZIP con el botón de compartir.
- **Al desinstalar la app se borran.** Exporte lo que quiera conservar.
- El ZIP exportado queda también en la caché de la app hasta que Android la limpie.

## Diferencias en los ajustes

| Clave | En el teléfono |
|-------|----------------|
| `camara` | `camara_frontal` (sí / no) |
| `resolucion` | 480p, 720p (por defecto) o 1080p |
| `carpeta_resultados` | No existe |
| `fov_horizontal_grados` | Campo de visión del **lado largo** del sensor; en vertical es el alto de la imagen |

## Estructura

```
lib/
├── core/         Dart puro, sin cámara ni interfaz (equivale a ../prototipo_python/strabismus/*.py)
│   ├── analisis.dart      medición, cover test, calibración y montaje
│   ├── sesion.dart        máquina de estados
│   ├── estadisticas.dart  contadores de la sesión
│   ├── informe.dart       capturas, CSV y resumen
│   ├── config.dart        configuración y calibración
│   ├── csv.dart
│   └── vigilante.dart     detecta la cámara congelada
├── camara/       cámara + MediaPipe (en un isolate) y conversión de imagen
├── dibujo/       marcas, PNG de las capturas y gráfica
├── plataforma/   sonido y pantalla (ver MainActivity.kt)
└── ui/           pantallas
```

## Pruebas

```bash
flutter test
```

`test/paridad_test.dart` comprueba que Dart decide lo mismo que Python con las mismas entradas (caras sintéticas y sesiones completas). **Si cambia `prototipo_python/strabismus/analisis.py` o `sesion.py`**, regenere los datos y aplique el mismo cambio en Dart:

```bash
python tool/generar_paridad.py
```

Lo que las pruebas automáticas no cubren (cámara real, iluminación, encuadre) se verifica a mano.

### Pruebas manuales en el teléfono

Prepare el teléfono ([CONFIGURAR_TELEFONO.md](CONFIGURAR_TELEFONO.md)) y colóquelo en un soporte, en vertical, a la altura de los ojos, a unos 40–50 cm y con luz de frente. Use la cámara frontal e **Iniciar sesión**. Anote en **Res.** `OK`, `FALLA` o `N/A`.

| # | Prueba | Resultado esperado | Res. | Notas |
|---|--------|--------------------|------|-------|
| 1 | Mirar a la cámara | La cara se ve completa y centrada, con los puntos verdes sobre los iris | | |
| 2 | Revisar las etiquetas | **OD** sobre el ojo derecho del paciente, que en la vista en espejo queda a la derecha | | |
| 3 | Pulsar **Calibrar** y fijar la cámara 3 s | Un mensaje con el ruido y los umbrales | | |
| 4 | Mirar normal 30 s | Vergencia estable y sin capturas. **Anotar entre qué valores oscila** | | |
| 5 | Bizquear 3 s y volver a mirar normal | Una captura por la desviación y otra al normalizarse | | |
| 6 | Salir de cuadro 5 s y pulsar **Guardar** | La vergencia muestra `--` y se guarda una captura `insuficiente` | | |
| 7 | **Cover test** | Se completan las tres fases y aparece un resultado | | |
| 8 | Pulsar la **X** | El informe con las capturas, la gráfica y el resumen | | |

La prueba 4 indica el ruido real de la cámara del teléfono y si los umbrales actuales sirven. El [plan de pruebas](../prototipo_python/docs/casos_de_prueba.md) de la versión de escritorio tiene casos más detallados.

Al terminar, vuelva a activar el **Bloqueador automático** y apague la **depuración por USB**.

## Limitaciones

- **Falta validar con personas en un teléfono real.** Los umbrales vienen de la versión de escritorio; las distancias, el ángulo y el ruido de una cámara de teléfono son distintos. Calibre y compare antes de confiar en las detecciones.
- Las medidas no son idénticas a las de Python sobre la misma imagen: en una foto de prueba de baja resolución los iris difirieron hasta 1,8 px (unas décimas de mm).
- La ventana en vivo (20) y la persistencia (12) se cuentan en frames: en un teléfono lento la detección tarda más.
- Pensada para teléfono en vertical.
- Solo Android. `core/` es portable, pero iOS necesitaría adaptar la entrada de cámara (BGRA) y las funciones nativas.
