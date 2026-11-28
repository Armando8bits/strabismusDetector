/// Conversión de un frame NV21 de la cámara a RGBA derecho (para las capturas).
library;

import 'dart:typed_data';

class ImagenRgba {
  const ImagenRgba(this.pixeles, this.ancho, this.alto);

  final Uint8List pixeles;
  final int ancho, alto;
}

/// `rotacion` es el giro horario (0, 90, 180, 270) que deja la imagen derecha y
/// `espejo` la refleja después, en el mismo orden que usa la inferencia.
ImagenRgba nv21ARgba({
  required Uint8List y,
  required Uint8List vu,
  required int ancho,
  required int alto,
  int? pasoY,
  int? pasoVu,
  int rotacion = 0,
  bool espejo = false,
}) {
  final py = pasoY ?? ancho, pvu = pasoVu ?? ancho;
  final girada = rotacion == 90 || rotacion == 270;
  final anchoSal = girada ? alto : ancho, altoSal = girada ? ancho : alto;
  final out = Uint8List(anchoSal * altoSal * 4);
  var o = 0;
  for (var fila = 0; fila < altoSal; fila++) {
    for (var col = 0; col < anchoSal; col++) {
      final xr = espejo ? anchoSal - 1 - col : col;
      final int x, yy;
      switch (rotacion) {
        case 90:
          x = fila;
          yy = alto - 1 - xr;
        case 180:
          x = ancho - 1 - xr;
          yy = alto - 1 - fila;
        case 270:
          x = ancho - 1 - fila;
          yy = xr;
        default:
          x = xr;
          yy = fila;
      }
      // YUV de rango completo (cámara de Android), coeficientes en punto fijo 16.16
      final lum = y[yy * py + x];
      final i = (yy >> 1) * pvu + (x & ~1);
      final v = vu[i] - 128, u = vu[i + 1] - 128;
      out[o++] = _byte(lum + ((91881 * v) >> 16));
      out[o++] = _byte(lum - ((22554 * u + 46802 * v) >> 16));
      out[o++] = _byte(lum + ((116130 * u) >> 16));
      out[o++] = 255;
    }
  }
  return ImagenRgba(out, anchoSal, altoSal);
}

int _byte(int v) => v < 0 ? 0 : (v > 255 ? 255 : v);
