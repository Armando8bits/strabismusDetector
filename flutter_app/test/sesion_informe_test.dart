// Configuración, máquina de estados, registro/informe, gráfica y conversión de imagen.
import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:path/path.dart' as p;
import 'package:strabismus_detector/camara/imagen.dart';
import 'package:strabismus_detector/core/analisis.dart';
import 'package:strabismus_detector/core/config.dart';
import 'package:strabismus_detector/core/csv.dart';
import 'package:strabismus_detector/core/informe.dart';
import 'package:strabismus_detector/core/sesion.dart';
import 'package:strabismus_detector/core/vigilante.dart';
import 'package:strabismus_detector/dibujo/captura.dart';
import 'package:strabismus_detector/dibujo/grafica.dart';

import 'cara_sintetica.dart';

Muestra muestraVerg(double t, double v) => Muestra(t, (h: v / 2, v: 0), (h: v / 2, v: 0));

/// Alimenta n frames con vergencia v (null = sin muestra); devuelve las capturas.
List<(String, TipoHallazgo)> correr(Sesion ses, Reloj reloj, double? v, int n, [String motivo = '']) {
  final capturas = <(String, TipoHallazgo)>[];
  for (var i = 0; i < n; i++) {
    reloj.t += 0.03;
    ses.procesar(v == null ? null : muestraVerg(reloj.t, v), reloj.t, motivo);
    if (ses.pendiente != null) {
      capturas.add((ses.pendiente!, ses.ultimo!.tipo));
      ses.pendiente = null;
    }
  }
  return capturas;
}

class Reloj {
  double t = 0;
}

final _png = Uint8List.fromList([137, 80, 78, 71]);
Future<ImagenesCaptura> imagenes() => Future.value((marcada: _png, limpia: _png));

void main() {
  late Directory tmp;
  setUp(() => tmp = Directory.systemTemp.createTempSync('estrabismo'));
  tearDown(() => tmp.deleteSync(recursive: true));

  group('config', () {
    test('por defecto si no existe o el JSON está roto', () {
      final a = AlmacenConfig(tmp);
      expect(a.cargar().toJson(), const Configuracion().toJson());
      a.archivoConfig.writeAsStringSync('{no es json');
      expect(a.cargar().toJson(), const Configuracion().toJson());
    });

    test('fusiona lo parcial e ignora lo inválido', () {
      final avisos = <String>[];
      final a = AlmacenConfig(tmp, aviso: avisos.add);
      a.archivoConfig.writeAsStringSync(jsonEncode({
        'camara_frontal': false,
        'sonido': 'no',
        'ventana_vivo': 20.5,
        'frames_persistencia': 30,
        'fov_horizontal_grados': 0,
        'resolucion': 'enorme',
        'umbrales': {'horizontal_mm': 1.5, 'giro_max': 0},
        'inventada': 1,
      }));
      final c = a.cargar();
      expect(c.camaraFrontal, isFalse);
      expect(c.sonido, isTrue);
      expect(c.ventanaVivo, 20);
      expect(c.framesPersistencia, 30);
      expect(c.fovGrados, 65);
      expect(c.resolucion, Resolucion.alta);
      expect(c.umbrales, const Umbrales(horizontalMm: 1.5));
      expect(avisos, hasLength(3));
    });

    test('guardar y cargar', () {
      final a = AlmacenConfig(tmp);
      final c = const Configuracion().copiar(sonido: false, resolucion: Resolucion.muyAlta, ventanaVivo: 30);
      a.guardar(c);
      expect(a.cargar().toJson(), c.toJson());
    });

    test('calibración: ida y vuelta, fuera de rango y borrado', () {
      final a = AlmacenConfig(tmp);
      expect(a.cargarCalibracion(), isNull);
      const u = Umbrales(horizontalMm: 1.7, verticalMm: 1.2, refijacionMm: 1.1);
      expect(a.guardarCalibracion(u, 0.4), isTrue);
      expect(a.cargarCalibracion()!.umbrales, u);
      a.archivoCalibracion.writeAsStringSync('{"horizontal_mm": -5}');
      expect(a.cargarCalibracion(), isNull);
      a.borrarCalibracion();
      expect(a.archivoCalibracion.existsSync(), isFalse);
    });
  });

  test('vigilante: reinicia la cámara sin frames y se rinde si no vuelven', () {
    final v = Vigilante(limiteS: 5, maxReinicios: 2);
    expect(v.revisar(100), Accion.nada); // cámara sin abrir
    v
      ..abierta(0)
      ..frame(1);
    expect(v.revisar(5.9), Accion.nada);
    expect(v.revisar(6), Accion.reiniciar);
    expect(v.revisar(60), Accion.nada); // esperando a que se reabra
    v.abierta(61);
    expect(v.revisar(66), Accion.reiniciar);
    v.abierta(67);
    expect(v.revisar(72), Accion.rendirse);
    v
      ..abierta(80)
      ..frame(81);
    expect(v.revisar(86), Accion.reiniciar); // un frame reinicia la cuenta
  });

  group('sesión', () {
    test('guarda la desviación y un solo caso normal', () {
      final ses = Sesion(), reloj = Reloj();
      expect(correr(ses, reloj, 0, 60), isEmpty);
      expect(correr(ses, reloj, -3, 60), [(Origen.desviacion, TipoHallazgo.tropia)]);
      expect(correr(ses, reloj, -3, 60), isEmpty);
      expect(correr(ses, reloj, 0, 80), [(Origen.normalizado, TipoHallazgo.ninguna)]);
      expect(correr(ses, reloj, 0, 200), isEmpty);
    });

    test('guardar solo funciona en vivo', () {
      final ses = Sesion(), reloj = Reloj();
      correr(ses, reloj, 0, 40);
      ses.guardarManual(reloj.t);
      expect((ses.pendiente, ses.ultimo!.tipo), (Origen.manual, TipoHallazgo.ninguna));
      ses
        ..pendiente = null
        ..medirBinocular(reloj.t)
        ..guardarManual(reloj.t);
      expect(ses.pendiente, isNull);
    });

    test('calibrar llama al callback', () {
      final ses = Sesion(), reloj = Reloj();
      var llamadas = 0;
      ses.alCalibrar = (_, _) => llamadas++;
      ses.calibrar(reloj.t);
      correr(ses, reloj, 0, 200);
      expect((ses.calibrado, llamadas, ses.modo), (true, 1, Modo.vivo));
    });

    test('pérdida de vista: avisa una vez y registra la incidencia', () {
      final ses = Sesion(), reloj = Reloj();
      correr(ses, reloj, 0, 30);
      correr(ses, reloj, null, 150, 'sin cara');
      expect(ses.est.consumirAlerta(), isTrue);
      expect(ses.est.consumirAlerta(), isFalse);
      expect(ses.est.segundosSinVistaActual(reloj.t), greaterThan(3));
      correr(ses, reloj, 0, 5);
      expect(ses.est.incidencias.single.motivo, 'sin cara');
    });

    test('un parpadeo corto no es incidencia', () {
      final ses = Sesion(), reloj = Reloj();
      correr(ses, reloj, null, 10, 'sin cara');
      correr(ses, reloj, 0, 5);
      expect(ses.est.incidencias, isEmpty);
    });

    test('interrumpir cancela la prueba y descarta muestras', () {
      final ses = Sesion(), reloj = Reloj();
      correr(ses, reloj, -3, 11);
      ses
        ..medirBinocular(reloj.t)
        ..interrumpir(reloj.t);
      expect((ses.modo, ses.vivo.length, ses.racha), (Modo.vivo, 0, 0));
      expect(ses.mensaje, 'Prueba interrumpida.');
    });

    test('órdenes y frames aleatorios no fallan', () {
      final rng = math.Random(0);
      final ses = Sesion(), reloj = Reloj();
      final ordenes = <void Function()>[
        () => ses.medirBinocular(reloj.t),
        ses.iniciarCover,
        () => ses.calibrar(reloj.t),
        () => ses.guardarManual(reloj.t),
        ses.cancelar,
        () => ses.elegirOjo(Ojo.values[rng.nextInt(2)], reloj.t),
        () => ses.continuar(reloj.t),
        () => ses.interrumpir(reloj.t),
      ];
      for (var i = 0; i < 4000; i++) {
        reloj.t += 0.03;
        if (rng.nextDouble() < 0.02) ordenes[rng.nextInt(ordenes.length)]();
        final x = rng.nextDouble();
        if (x < 0.15) {
          ses.procesar(null, reloj.t, 'sin cara');
        } else if (x < 0.2) {
          ses.procesar(Muestra(reloj.t, (h: 0, v: 0), null), reloj.t);
        } else {
          ses.procesar(muestraVerg(reloj.t, rng.nextDouble() * 6 - 4), reloj.t);
        }
        ses.pendiente = null;
      }
      expect(ses.est.frames, 4000);
    });
  });

  group('mediciones antiguas', () {
    test('sin cara no se confirman ni se repiten', () {
      final ses = Sesion(), reloj = Reloj();
      expect(correr(ses, reloj, -3, 10), isEmpty);
      expect(ses.racha, 1);
      expect(correr(ses, reloj, null, 600, 'sin cara'), isEmpty);
      expect(ses.pendiente, isNull);
      expect((ses.est.evaluados, ses.est.tropia), (1, 1));
      expect(ses.estadoVivo(), startsWith('vergencia: --'));
      ses.guardarManual(reloj.t);
      expect(ses.ultimo!.tipo, TipoHallazgo.insuficiente);
    });

    test('un parpadeo corto ni suma ni reinicia', () {
      final ses = Sesion(), reloj = Reloj();
      correr(ses, reloj, -3, 15);
      final racha = ses.racha;
      expect(correr(ses, reloj, null, 20, 'parpadeo / ojos no visibles'), isEmpty); // 0.6 s
      expect((ses.racha, ses.vivo.length), (racha, 15));
      expect(ses.est.serie.skip(9).any((d) => d.vergencia.isNaN), isFalse);
      expect(correr(ses, reloj, -3, ses.cfg.framesPersistencia - racha),
          [(Origen.desviacion, TipoHallazgo.tropia)]);
    });

    test('tras un hueco hacen falta mediciones nuevas', () {
      final ses = Sesion(), reloj = Reloj();
      correr(ses, reloj, -3, 15);
      correr(ses, reloj, null, 40, 'cabeza girada'); // 1.2 s
      expect((ses.vivo.length, ses.racha), (0, 0));
      expect(ses.est.serie.last.vergencia.isNaN, isTrue);
      correr(ses, reloj, 0, ses.cfg.ventanaVivo ~/ 2 - 1);
      expect(ses.estadoVivo(), startsWith('vergencia: --'));
      correr(ses, reloj, 0, 1);
      expect(ses.estadoVivo(), startsWith('vergencia +0.0'));
    });

    test('caducan también al guardar sin frames nuevos', () {
      final ses = Sesion(), reloj = Reloj();
      correr(ses, reloj, 0, 30);
      ses.guardarManual(reloj.t + 2);
      expect(ses.ultimo!.tipo, TipoHallazgo.insuficiente);
    });

    test('un solo ojo no cuenta para el monitor en vivo', () {
      final ses = Sesion(), reloj = Reloj();
      correr(ses, reloj, -3, 10);
      for (var i = 0; i < 100; i++) {
        reloj.t += 0.03;
        ses.procesar(Muestra(reloj.t, (h: 0, v: 0), null), reloj.t);
      }
      expect((ses.pendiente, ses.racha, ses.est.evaluados), (null, 0, 1));
    });

    test('un hueco no duplica la captura si la desviación sigue', () {
      final ses = Sesion(), reloj = Reloj();
      expect(correr(ses, reloj, -3, 40), [(Origen.desviacion, TipoHallazgo.tropia)]);
      correr(ses, reloj, null, 60, 'sin cara');
      expect(correr(ses, reloj, -3, 60), isEmpty);
      expect(correr(ses, reloj, 0, 60), [(Origen.normalizado, TipoHallazgo.ninguna)]);
    });
  });

  group('informe', () {
    (Sesion, Reloj) conDesviacion() {
      final ses = Sesion(), reloj = Reloj();
      ses.montaje = chequeoMontaje(cara(), ancho, alto);
      correr(ses, reloj, 0, 40);
      expect(correr(ses, reloj, -3, 40), isNotEmpty);
      return (ses, reloj);
    }

    List<Map<String, String>> leer(File f) {
      final filas = leerCsv(f.readAsStringSync());
      return [for (final r in filas.skip(1)) Map.fromIterables(filas.first, r)];
    }

    test('carpetas distintas y nombre de paciente saneado', () {
      final cuando = DateTime(2026, 1, 1, 12);
      final a = crearCarpetaSesion(tmp, 'P 0/1', cuando);
      final b = crearCarpetaSesion(tmp, 'P 0/1', cuando);
      expect(p.basename(a.path), 'estrabismo_20260101_120000_P_0_1');
      expect(p.basename(b.path), 'estrabismo_20260101_120000_P_0_1_2');
    });

    test('captura: imágenes y fila en registro.csv, en orden', () async {
      final (ses, reloj) = conDesviacion();
      final reg = Registro(tmp, paciente: 'P01');
      // la primera captura tarda más: aun así debe quedar primera
      final lenta = reg.guardarCaptura(
          ses, Origen.desviacion, Future.delayed(const Duration(milliseconds: 30), imagenes), reloj.t);
      final rapida = reg.guardarCaptura(ses, Origen.manual, imagenes(), reloj.t);
      await Future.wait([lenta, rapida]);

      final bytes = File(p.join(tmp.path, 'Informe', 'registro.csv')).readAsBytesSync();
      expect(bytes.sublist(0, 3), [0xEF, 0xBB, 0xBF]);
      final filas = leer(File(p.join(tmp.path, 'Informe', 'registro.csv')));
      expect(filas.first.keys.toList(), camposRegistro);
      expect(filas.map((f) => f['numero']), ['1', '2']);
      final f = filas.first;
      expect((f['tipo'], f['origen']), ('tropia', Origen.desviacion));
      expect(double.parse(f['desv_horizontal_mm']!), lessThan(0));
      expect(double.parse(f['desv_horizontal_dp']!), lessThan(0));
      expect(double.parse(f['vergencia_mm']!), closeTo(-3, 1e-9));
      expect(f['distancia_est_cm'], isNotEmpty);
      expect(f['descripcion'], contains(';')); // el separador va entre comillas
      for (final k in ['imagen_marcada', 'imagen_limpia']) {
        expect(File(p.normalize(p.join(tmp.path, 'Informe', f[k]))).existsSync(), isTrue);
      }
    });

    test('si fallan las imágenes la fila se escribe igualmente', () async {
      final (ses, _) = conDesviacion();
      final avisos = <String>[];
      final reg = Registro(tmp, aviso: avisos.add);
      await reg.guardarCaptura(ses, Origen.manual, Future.error(StateError('x')));
      expect(leer(reg.csv.archivo).single['imagen_marcada'], '');
      expect(avisos, hasLength(1));
    });

    test('cerrar genera resumen, incidencias y gráfica, y se puede repetir', () async {
      TestWidgetsFlutterBinding.ensureInitialized();
      final (ses, reloj) = conDesviacion();
      final reg = Registro(tmp);
      await reg.guardarCaptura(ses, Origen.desviacion, imagenes(), reloj.t);
      correr(ses, reloj, null, 150, 'cabeza girada');
      correr(ses, reloj, 0, 5);
      await reg.cerrar(ses, reloj.t, dibujarGrafica);
      await reg.cerrar(ses, reloj.t, dibujarGrafica);

      final informe = p.join(tmp.path, 'Informe');
      final resumen = {for (final f in leer(File(p.join(informe, 'resumen.csv')))) f['clave']: f['valor']};
      expect(resumen['capturas_total'], '1');
      expect(resumen['capturas_tropia'], '1');
      expect(resumen['sin_vista_incidencias'], '1');
      expect(double.parse(resumen['desviacion_media_mm']!), closeTo(3, 0.1));
      expect(resumen['calibrado'], 'no');
      expect(resumen['frames_descartados[cabeza girada]'], '150');
      expect(leer(File(p.join(informe, 'incidencias.csv'))), hasLength(1));
      expect(File(p.join(informe, 'grafica_vergencia.png')).lengthSync(), greaterThan(1000));
    });

    test('la captura compone dos PNG', () async {
      TestWidgetsFlutterBinding.ensureInitialized();
      final rgba = ImagenRgba(Uint8List(480 * 640 * 4), 480, 640);
      final png = await componerCaptura(
          rgba,
          cara(),
          const TextosCaptura(
              mensaje: 'posible exotropía', info: 'info', desviacion: true, avisos: ['aviso'], espejo: true));
      for (final b in [png.marcada, png.limpia]) {
        expect(b.sublist(1, 4), 'PNG'.codeUnits);
      }
      expect(png.marcada, isNot(png.limpia));
    });
  });

  group('imagen', () {
    // 4x2 en gris neutro: cada píxel se reconoce por su luminancia
    final y = Uint8List.fromList([10, 20, 30, 40, 50, 60, 70, 80]);
    final vu = Uint8List.fromList([128, 128, 128, 128]);
    List<int> grises(ImagenRgba i) => [for (var k = 0; k < i.pixeles.length; k += 4) i.pixeles[k]];
    ImagenRgba convertir(int rotacion, [bool espejo = false]) =>
        nv21ARgba(y: y, vu: vu, ancho: 4, alto: 2, rotacion: rotacion, espejo: espejo);

    test('rotación horaria y espejo', () {
      expect(grises(convertir(0)), [10, 20, 30, 40, 50, 60, 70, 80]);
      expect(grises(convertir(90)), [50, 10, 60, 20, 70, 30, 80, 40]);
      expect(grises(convertir(180)), [80, 70, 60, 50, 40, 30, 20, 10]);
      expect(grises(convertir(270)), [40, 80, 30, 70, 20, 60, 10, 50]);
      expect(grises(convertir(0, true)), [40, 30, 20, 10, 80, 70, 60, 50]);
      expect((convertir(270).ancho, convertir(270).alto), (2, 4));
    });

    test('color: orden VU', () {
      final rojo = nv21ARgba(
          y: Uint8List.fromList([76, 76, 76, 76]), vu: Uint8List.fromList([255, 85]), ancho: 2, alto: 2);
      expect(rojo.pixeles[0], greaterThan(240));
      expect(rojo.pixeles[1], lessThan(15));
      expect(rojo.pixeles[2], lessThan(15));
    });
  });
}
