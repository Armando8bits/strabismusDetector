# strabismusDetector

Detector de estrabismo (prototipo de **cribado**). Mide la posición del iris de cada ojo con MediaPipe FaceMesh, estima si hay desviación ocular y deja un informe de cada sesión.

> **Aviso:** no es un dispositivo médico ni un diagnóstico. El resultado es una ayuda previa a la revisión por un profesional.

## Proyectos

| Carpeta | Qué es | Documentación |
|---------|--------|---------------|
| [flutter_app/](flutter_app/) | App para Android (Flutter) | [README](flutter_app/README.md) · [configurar el teléfono](flutter_app/CONFIGURAR_TELEFONO.md) |
| [prototipo_python/](prototipo_python/) | Prototipo de escritorio con cámara web (Python) | [README](prototipo_python/README.md) · [pruebas manuales](prototipo_python/docs/casos_de_prueba.md) |

## Inicio rápido

App (con el teléfono conectado):

```bash
cd flutter_app
flutter run --release
```

Prototipo:

```bash
cd prototipo_python
pip install -r requirements.txt
python strabismusD.py
```

## Relación entre ambos

El prototipo Python es la referencia de la lógica de medición. Si cambia `analisis.py` o `sesion.py`, hay que aplicar el mismo cambio en la app y regenerar los datos de comparación (ver [Pruebas](flutter_app/README.md#pruebas)).

## Licencia

Ver [LICENSE](LICENSE).
