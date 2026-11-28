// La versión Dart debe decidir lo mismo que la Python con las mismas entradas.
// Datos: python tool/generar_paridad.py
import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:strabismus_detector/core/analisis.dart';
import 'package:strabismus_detector/core/sesion.dart';

Par? _par(Object? v) {
  if (v == null) return null;
  final l = v as List;
  return (h: (l[0] as num).toDouble(), v: (l[1] as num).toDouble());
}

Matcher _cerca(Object? v) => closeTo((v as num).toDouble(), 1e-8);

String _sinAcentos(String s) => s.replaceAll('ñ', 'n').replaceAll('é', 'e');

const _modos = {
  'vivo': Modo.vivo,
  'ruido': Modo.ruido,
  'binocular': Modo.binocular,
  'cover_elegir': Modo.coverElegir,
  'cover_basal': Modo.coverBasal,
  'cover_espera_cubrir': Modo.coverEsperaCubrir,
  'cover_cubierto': Modo.coverCubierto,
  'cover_espera_retiro': Modo.coverEsperaRetiro,
  'cover_recuperacion': Modo.coverRecuperacion,
};

void main() {
  final datos = jsonDecode(File('test/datos/paridad.json').readAsStringSync()) as Map<String, dynamic>;
  final ancho = datos['ancho'] as int, alto = datos['alto'] as int;

  test('medición y chequeo de montaje', () {
    final casos = datos['caras'] as List;
    for (var n = 0; n < casos.length; n++) {
      final c = casos[n] as Map<String, dynamic>;
      final lm = List<Punto>.filled(totalLandmarks, (x: 0.0, y: 0.0));
      (c['lm'] as Map<String, dynamic>).forEach((i, v) {
        lm[int.parse(i)] = (x: (v[0] as num).toDouble(), y: (v[1] as num).toDouble());
      });

      final m = medir(lm, ancho, alto, 0);
      expect(m.motivo, c['motivo'], reason: 'caso $n');
      for (final (obtenido, esperado) in [(m.muestra?.od, _par(c['od'])), (m.muestra?.oi, _par(c['oi']))]) {
        expect(obtenido == null, esperado == null, reason: 'caso $n');
        if (obtenido != null) {
          expect(obtenido.h, _cerca(esperado!.h), reason: 'caso $n');
          expect(obtenido.v, _cerca(esperado.v), reason: 'caso $n');
        }
      }

      final mo = chequeoMontaje(lm, ancho, alto);
      expect(mo.avisos.map(_sinAcentos).toList(), c['avisos'], reason: 'caso $n');
      expect(mo.irisPx!, _cerca(c['iris_px']));
      expect(mo.distanciaCm!, _cerca(c['distancia_cm']));
    }
  });

  final sesiones = datos['sesiones'] as List;
  for (var s = 0; s < sesiones.length; s++) {
    test('sesión completa $s', () {
      final caso = sesiones[s] as Map<String, dynamic>;
      final ses = Sesion();
      final capturas = <Map<String, Object?>>[];
      final pasos = caso['pasos'] as List;
      var t = 0.0;
      for (var n = 0; n < pasos.length; n++) {
        final p = pasos[n] as Map<String, dynamic>;
        t = (p['t'] as num).toDouble();
        switch (p['tecla']) {
          case 'm':
            ses.medirBinocular(t);
          case 'c':
            ses.iniciarCover();
          case 'k':
            ses.calibrar(t);
          case 's':
            ses.guardarManual(t);
          case 'esc':
            ses.cancelar();
          case 'o':
            ses.elegirOjo(Ojo.od, t);
          case 'i':
            ses.elegirOjo(Ojo.oi, t);
          case ' ':
            ses.continuar(t);
        }
        final od = _par(p['od']), oi = _par(p['oi']);
        ses.procesar(od == null && oi == null ? null : Muestra(t, od, oi), t, p['motivo'] as String);
        expect(ses.modo, _modos[p['modo']], reason: 'frame $n');
        if (ses.pendiente != null) {
          final h = ses.ultimo!;
          capturas.add({
            'frame': n,
            'origen': ses.pendiente,
            'tipo': h.tipo.name,
            'ojo': h.ojo?.name,
            'dev_h': h.devHMm,
            'dev_v': h.devVMm,
            'texto': h.texto,
          });
          ses.pendiente = null;
        }
      }

      final esperadas = caso['capturas'] as List;
      expect(capturas.length, esperadas.length);
      for (var i = 0; i < esperadas.length; i++) {
        final e = esperadas[i] as Map<String, dynamic>, o = capturas[i];
        for (final k in ['frame', 'origen', 'tipo', 'ojo']) {
          expect(o[k], e[k], reason: 'captura $i, $k');
        }
        expect(o['dev_h'] as double, _cerca(e['dev_h']));
        expect(o['dev_v'] as double, _cerca(e['dev_v']));
        if (e['tipo'] != 'insuficiente') expect(o['texto'], e['texto']);
      }

      final est = ses.est..cerrar(t);
      final e = caso['estadisticas'] as Map<String, dynamic>;
      expect(est.frames, e['frames']);
      expect(est.conCara, e['con_cara']);
      expect(est.validos, e['validos']);
      expect(est.evaluados, e['evaluados']);
      expect(est.tropia, e['tropia']);
      expect(est.serie.length, e['serie']);
      expect(est.serie.where((d) => !d.vergencia.isNaN).length, e['serie_con_dato']);
      expect(est.devs.fold(0.0, (a, b) => a + b), closeTo(e['suma_devs'] as double, 1e-6));
      expect([for (final i in est.incidencias) [i.inicio, i.fin, i.motivo]], e['incidencias']);
      expect(ses.umbrales.horizontalMm, _cerca(e['umbral_horizontal']));
      expect(ses.umbrales.verticalMm, _cerca(e['umbral_vertical']));
    });
  }
}
