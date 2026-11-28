// Cara sintética para las pruebas (equivale a `cara()` de prototipo_python/tests/test_analisis.py).
import 'dart:math' as math;

import 'package:strabismus_detector/core/analisis.dart';

const int ancho = 1280, alto = 960;
const double pxMm = 4.0; // píxeles por mm en la cara sintética

/// Landmarks normalizados. h nasal+, v arriba+, en mm.
List<Punto> cara({
  double hOd = 0,
  double hOi = 0,
  double vOd = 0,
  double vOi = 0,
  double roll = 0,
  double yawNariz = 0,
  double aperturaMm = 10,
  double aperturaOi = -1,
  double escala = 1,
}) {
  final mm = List<(double, double)>.filled(totalLandmarks, (0, 0));
  mm[bordeOd] = (-70, 0);
  mm[bordeOi] = (70, 0);
  mm[nariz] = (yawNariz, 20);
  for (final ojo in Ojo.values) {
    final o = ojo.indices;
    final esOd = ojo == Ojo.od;
    final cx = esOd ? -31.0 : 31.0;
    final apertura = !esOd && aperturaOi >= 0 ? aperturaOi : aperturaMm;
    mm[o.externo] = (cx + (esOd ? -12 : 12), 0);
    mm[o.interno] = (cx + (esOd ? 12 : -12), 0);
    mm[o.sup] = (cx, -apertura / 2);
    mm[o.inf] = (cx, apertura / 2);
    final ix = cx + (esOd ? 1 : -1) * (esOd ? hOd : hOi);
    final iy = -(esOd ? vOd : vOi);
    mm[o.iris] = (ix, iy);
    const r = irisMm / 2;
    const desfases = [(r, 0.0), (0.0, -r), (-r, 0.0), (0.0, r)];
    for (var k = 0; k < 4; k++) {
      mm[o.anillo[k]] = (ix + desfases[k].$1, iy + desfases[k].$2);
    }
  }
  final c = math.cos(roll), s = math.sin(roll);
  return [
    for (final (x, y) in mm)
      (
        x: ((x * c - y * s) * escala * pxMm + ancho / 2) / ancho,
        y: ((x * s + y * c) * escala * pxMm + alto / 2) / alto,
      )
  ];
}
