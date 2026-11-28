import 'dart:math' as math;

import 'package:flutter_test/flutter_test.dart';
import 'package:strabismus_detector/core/analisis.dart';

import 'cara_sintetica.dart';

Muestra muestra(List<Punto> lm) {
  final m = medir(lm, ancho, alto, 0);
  expect(m.muestra, isNotNull, reason: m.motivo);
  return m.muestra!;
}

Resumen repetir(Muestra m, [int n = 10]) => resumir(List.filled(n, m))!;

Resumen r(Par? od, Par? oi) => repetir(Muestra(0, od, oi), 20);

const Par cero = (h: 0.0, v: 0.0);
const _vacio = Resumen();

void main() {
  test('ortotropía mide cero', () {
    final m = muestra(cara());
    expect(m.vergencia, closeTo(0, 1e-6));
    expect(m.disparidadVertical, closeTo(0, 1e-6));
  });

  test('mide en mm independientemente de la distancia', () {
    expect(muestra(cara(hOi: 2)).oi!.h, closeTo(2, 1e-6));
    expect(muestra(cara(hOi: 2, escala: 0.5)).oi!.h, closeTo(2, 1e-6));
  });

  for (final grados in [0, 10, 25, -30]) {
    test('invariante a inclinar la cabeza $grados°', () {
      final m = muestra(cara(hOd: 0.5, hOi: 2.5, vOd: 0.3, vOi: -0.4, roll: grados * math.pi / 180));
      expect(m.od!.h, closeTo(0.5, 1e-6));
      expect(m.oi!.h, closeTo(2.5, 1e-6));
      expect(m.od!.v, closeTo(0.3, 1e-6));
      expect(m.oi!.v, closeTo(-0.4, 1e-6));
    });
  }

  test('la mirada conjugada no es desviación', () {
    final m = muestra(cara(hOd: -3, hOi: 3));
    expect(m.vergencia, closeTo(0, 1e-6));
    expect(evaluarBinocular(repetir(m)).tipo, TipoHallazgo.ninguna);
    expect(muestra(cara(vOd: 2, vOi: 2)).disparidadVertical, closeTo(0, 1e-6));
  });

  test('endotropía, exotropía e hipertropía', () {
    final eso = evaluarBinocular(repetir(muestra(cara(hOi: 2.5))));
    expect((eso.tipo, eso.ojo, eso.devHMm > 0), (TipoHallazgo.tropia, Ojo.oi, true));
    expect(eso.texto, contains('endotropía'));
    final exo = evaluarBinocular(repetir(muestra(cara(hOd: -2.5))));
    expect((exo.ojo, exo.devHMm < 0), (Ojo.od, true));
    expect(exo.texto, contains('exotropía'));
    final hiper = evaluarBinocular(repetir(muestra(cara(vOi: 1.5))));
    expect((hiper.ojo, hiper.devVMm > 0), (Ojo.oi, true));
  });

  test('descartes: parpadeo, cabeza girada, sin iris', () {
    expect(medir(cara(aperturaMm: 1), ancho, alto, 0).motivo, contains('parpadeo'));
    expect(medir(cara(yawNariz: 30), ancho, alto, 0).motivo, 'cabeza girada');
    expect(medir(cara().sublist(0, 468), ancho, alto, 0).motivo, 'sin iris');
  });

  test('un solo ojo válido da muestra parcial', () {
    final m = muestra(cara(hOd: 1, aperturaOi: 0));
    expect(m.oi, isNull);
    expect(m.od!.h, closeTo(1, 1e-6));
  });

  test('la calibración sube los umbrales pero nunca los baja', () {
    final ruidosas = [for (var i = 0; i < 200; i++) Muestra(0, (h: (i % 5 - 2) * 0.4, v: 0), cero)];
    expect(calibrarRuido(resumir(ruidosas)!).horizontalMm, greaterThan(umbralesDefecto.horizontalMm));
    expect(calibrarRuido(r(cero, cero)).horizontalMm, umbralesDefecto.horizontalMm);
  });

  test('acumulador', () {
    final a = Acumulador(10, 2, 0.5);
    for (final t in [9.9, 10.2, 10.6, 11.9, 12.1]) {
      a.agregar(Muestra(t, cero, cero));
    }
    expect(a.muestras.length, 2);
    expect(a.terminado(12), isTrue);
    expect(a.terminado(11), isFalse);
  });

  test('cover: ortoforia', () {
    final h = analizarCover(Ojo.od, r(cero, cero), r(null, cero), r(cero, null), r(cero, null));
    expect(h.tipo, TipoHallazgo.ninguna);
  });

  test('cover: la tropía mueve el otro ojo, o es el tapado', () {
    const eso = (h: 2.5, v: 0.0);
    final otro = analizarCover(Ojo.od, r(cero, eso), r(null, cero), r(cero, null), r(cero, null));
    expect((otro.tipo, otro.ojo, otro.devHMm > 0), (TipoHallazgo.tropia, Ojo.oi, true));
    final tapado = analizarCover(Ojo.oi, r(cero, eso), r(cero, null), r(null, eso), r(null, eso));
    expect((tapado.tipo, tapado.ojo), (TipoHallazgo.tropia, Ojo.oi));
  });

  test('cover: foria', () {
    final exo = analizarCover(
        Ojo.od, r(cero, cero), r(null, cero), r((h: -2, v: 0), null), r(cero, null));
    expect((exo.tipo, exo.ojo, exo.devHMm < 0), (TipoHallazgo.foria, Ojo.od, true));
    expect(exo.texto, contains('exoforia'));
    final hiper = analizarCover(
        Ojo.od, r(cero, cero), r(null, cero), r((h: 0, v: 1.5), null), r(cero, null));
    expect(hiper.texto, contains('hiperforia'));
  });

  test('cover: datos insuficientes', () {
    final h = analizarCover(Ojo.od, r(cero, cero), r(null, cero), _vacio, r(cero, null));
    expect(h.tipo, TipoHallazgo.insuficiente);
  });

  test('magnitudes', () {
    expect(mmAGrados(1), closeTo(5.2, 0.2));
    expect(mmADioptrias(1), closeTo(9.1, 0.5));
  });

  test('montaje: avisos', () {
    expect(chequeoMontaje(cara(), ancho, alto).avisos, isEmpty);
    expect(chequeoMontaje(cara(escala: 0.15), ancho, alto).avisos, contains('muy lejos'));
    expect(chequeoMontaje(cara(roll: math.pi / 6), ancho, alto).avisos, contains('cabeza inclinada'));
    expect(chequeoMontaje(cara(yawNariz: 15), ancho, alto).avisos, contains('cabeza girada'));
    final movida = [for (final p in cara()) (x: p.x + 0.35, y: p.y)];
    expect(chequeoMontaje(movida, ancho, alto).avisos, contains('cara descentrada'));
  });

  test('la distancia usa el lado largo (teléfono en vertical)', () {
    // la misma cara en píxeles dentro de una imagen apaisada y de su versión vertical
    final apaisada = chequeoMontaje(cara(), ancho, alto);
    final vertical = [
      for (final p in cara())
        (x: (p.x * ancho - (ancho - alto) / 2) / alto, y: (p.y * alto + (ancho - alto) / 2) / ancho)
    ];
    expect(chequeoMontaje(vertical, alto, ancho).distanciaCm, closeTo(apaisada.distanciaCm!, 1e-9));
  });
}
