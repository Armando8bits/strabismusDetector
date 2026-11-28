/// Registro de la sesión: capturas en la carpeta de la sesión; CSV y gráfica en
/// su subcarpeta Informe/. Equivalente de `prototipo_python/strabismus/informe.py`.
///
/// No dibuja nada: las imágenes y la gráfica se le entregan ya codificadas.
library;

import 'dart:io';
import 'dart:typed_data';

import 'package:path/path.dart' as p;

import 'analisis.dart';
import 'csv.dart';
import 'estadisticas.dart';
import 'sesion.dart';

const List<String> camposRegistro = [
  'numero', 'fecha', 'hora', 'origen', 'tipo', 'ojo', //
  'desv_horizontal_mm', 'desv_horizontal_grados', 'desv_horizontal_dp',
  'desv_vertical_mm', 'desv_vertical_grados', 'desv_vertical_dp',
  'vergencia_mm', 'disparidad_vertical_mm', 'distancia_est_cm', 'iris_px', 'aviso_montaje',
  'descripcion', 'umbral_horizontal_mm', 'umbral_vertical_mm', 'umbral_refijacion_mm',
  'imagen_marcada', 'imagen_limpia',
];
const List<String> camposIncidencias = ['inicio_s', 'fin_s', 'duracion_s', 'motivo'];

typedef Fila = Map<String, Object?>;

/// PNG de la captura: con marcas y textos, y sin dibujos.
typedef ImagenesCaptura = ({Uint8List marcada, Uint8List limpia});

/// Datos de la gráfica de vergencia; los tiempos son segundos desde el inicio.
class DatosGrafica {
  const DatosGrafica(this.serie, this.incidencias, this.marcas, this.umbralHorizontalMm);

  final List<Dato> serie;
  final List<Incidencia> incidencias;
  final List<Marca> marcas;
  final double umbralHorizontalMm;
}

typedef DibujarGrafica = Future<Uint8List> Function(DatosGrafica datos);

String _dos(int v, [int n = 2]) => v.toString().padLeft(n, '0');
String fechaIso(DateTime d) => '${d.year}-${_dos(d.month)}-${_dos(d.day)}';
String horaCorta(DateTime d) => '${_dos(d.hour)}:${_dos(d.minute)}:${_dos(d.second)}';

/// Una carpeta por sesión, para no mezclar pacientes.
Directory crearCarpetaSesion(Directory base, [String paciente = '', DateTime? ahora]) {
  final d = ahora ?? DateTime.now();
  var nombre = 'estrabismo_${d.year}${_dos(d.month)}${_dos(d.day)}_'
      '${_dos(d.hour)}${_dos(d.minute)}${_dos(d.second)}';
  if (paciente.isNotEmpty) {
    final limpio = paciente.replaceAll(RegExp(r'[^\p{L}\p{N}_-]', unicode: true), '_');
    nombre += '_${limpio.length > 40 ? limpio.substring(0, 40) : limpio}';
  }
  var carpeta = Directory(p.join(base.path, nombre));
  var n = 1;
  while (carpeta.existsSync()) {
    n++;
    carpeta = Directory(p.join(base.path, '${nombre}_$n'));
  }
  carpeta.createSync(recursive: true);
  return carpeta;
}

String _pct(int a, int b) => b == 0 ? '' : (100.0 * a / b).toStringAsFixed(1);

class Registro {
  Registro(this.carpeta, {this.paciente = '', this.calibrado = false, this.aviso, DateTime? inicio})
      : inicio = inicio ?? DateTime.now() {
    dirInforme.createSync(recursive: true);
    csv = CsvAppend(File(p.join(dirInforme.path, 'registro.csv')), camposRegistro, aviso);
  }

  final Directory carpeta;
  final String paciente;
  final bool calibrado;
  final void Function(String)? aviso;
  final DateTime inicio;
  late final CsvAppend csv;

  Directory get dirInforme => Directory(p.join(carpeta.path, 'Informe'));

  int contador = 1;
  final List<Fila> filas = [];
  Future<void> _escrituras = Future.value();

  // ------------------------------------------------------------ capturas
  /// La fila refleja el estado de `ses` en el momento de la llamada; las
  /// imágenes pueden llegar después. Las filas se escriben en orden.
  Future<Fila> guardarCaptura(Sesion ses, String origen, Future<ImagenesCaptura> imagenes, [double? t]) {
    final ahora = DateTime.now();
    final base = 'estrabismo # $contador a_${_dos(ahora.hour)}${_dos(ahora.minute)}${_dos(ahora.second)}'
        '_${_dos(ahora.millisecond, 3)}';
    final marcada = '${base}_marcada.png', limpia = '${base}_limpia.png';
    final fila = _fila(ahora, origen, ses, '../$marcada', '../$limpia'); // rutas relativas al CSV
    contador++;
    filas.add(fila);
    if (t != null) ses.est.marcas.add((t: t, origen: origen));
    imagenes.ignore(); // un error se recoge abajo, cuando le toque su turno

    final escritura = _escrituras.then((_) async {
      try {
        final png = await imagenes;
        await File(p.join(carpeta.path, marcada)).writeAsBytes(png.marcada, flush: true);
        await File(p.join(carpeta.path, limpia)).writeAsBytes(png.limpia, flush: true);
      } catch (e) {
        aviso?.call('No se pudieron guardar las imágenes de la captura: $e');
        fila['imagen_marcada'] = '';
        fila['imagen_limpia'] = '';
      }
      csv.agregar(fila);
    });
    _escrituras = escritura;
    return escritura.then((_) => fila);
  }

  static String _num(double? v, [int dec = 2]) => v == null ? '' : v.toStringAsFixed(dec);

  /// (mm, grados, dp) con el signo de mm; vacío si no hay dato.
  static (String, String, String) _componente(double? mm) {
    if (mm == null) return ('', '', '');
    final s = mm < 0 ? -1.0 : 1.0;
    return (
      mm.toStringAsFixed(2),
      (s * mmAGrados(mm)).toStringAsFixed(1),
      (s * mmADioptrias(mm)).toStringAsFixed(1),
    );
  }

  Fila _fila(DateTime ahora, String origen, Sesion ses, String fMarc, String fLimp) {
    final h = ses.ultimo, u = ses.umbrales, mo = ses.montaje;
    final medida = h != null && h.tipo != TipoHallazgo.insuficiente;
    final hh = _componente(medida ? h.devHMm : null);
    final vv = _componente(medida ? h.devVMm : null);
    return {
      'numero': contador,
      'fecha': fechaIso(ahora),
      'hora': '${horaCorta(ahora)}.${_dos(ahora.millisecond, 3)}',
      'origen': origen,
      'tipo': h?.tipo.name ?? '',
      'ojo': h?.ojo?.name ?? '',
      'desv_horizontal_mm': hh.$1,
      'desv_horizontal_grados': hh.$2,
      'desv_horizontal_dp': hh.$3,
      'desv_vertical_mm': vv.$1,
      'desv_vertical_grados': vv.$2,
      'desv_vertical_dp': vv.$3,
      'vergencia_mm': _num(h?.vergenciaMm),
      'disparidad_vertical_mm': _num(h?.disparidadMm),
      'distancia_est_cm': _num(mo?.distanciaCm, 0),
      'iris_px': _num(mo?.irisPx, 1),
      'aviso_montaje': mo?.avisos.join('; ') ?? '',
      'descripcion': h?.texto ?? '',
      'umbral_horizontal_mm': u.horizontalMm.toStringAsFixed(2),
      'umbral_vertical_mm': u.verticalMm.toStringAsFixed(2),
      'umbral_refijacion_mm': u.refijacionMm.toStringAsFixed(2),
      'imagen_marcada': fMarc,
      'imagen_limpia': fLimp,
    };
  }

  // ------------------------------------------------------------ cierre
  /// Escribe incidencias.csv, resumen.csv y la gráfica. Se llama al terminar la
  /// sesión y también al pasar a segundo plano (Android puede cerrar la app):
  /// cada llamada sustituye el informe anterior.
  Future<void> cerrar(Sesion ses, double tFin, [DibujarGrafica? dibujar]) async {
    await _escrituras;
    final est = ses.est;
    est.cerrar(tFin);
    csv.volcar();
    try {
      if (est.incidencias.isNotEmpty) {
        escribirCsv(File(p.join(dirInforme.path, 'incidencias.csv')), [
          camposIncidencias,
          for (final i in est.incidencias)
            [
              i.inicio.toStringAsFixed(1),
              i.fin.toStringAsFixed(1),
              (i.fin - i.inicio).toStringAsFixed(1),
              i.motivo,
            ],
        ]);
      }
      escribirCsv(File(p.join(dirInforme.path, 'resumen.csv')), [
        ['clave', 'valor'],
        for (final (clave, valor) in filasResumen(ses)) [clave, valor],
      ]);
    } on FileSystemException catch (e) {
      aviso?.call('No se pudo escribir el informe: $e');
    }
    await _grafica(ses, dibujar);
  }

  List<(String, Object)> filasResumen(Sesion ses) {
    final est = ses.est, u = ses.umbrales;
    final fin = DateTime.now();
    final r = <(String, Object)>[
      ('sesion_inicio', '${fechaIso(inicio)} ${horaCorta(inicio)}'),
      ('sesion_fin', '${fechaIso(fin)} ${horaCorta(fin)}'),
      ('duracion_s', est.duracion.toStringAsFixed(0)),
      if (paciente.isNotEmpty) ('paciente', paciente),
      ('frames_total', est.frames),
      ('frames_con_cara_pct', _pct(est.conCara, est.frames)),
      ('frames_validos_pct', _pct(est.validos, est.frames)),
      ('frames_evaluados_en_vivo', est.evaluados),
      ('frames_con_desviacion_pct', _pct(est.tropia, est.evaluados)),
      (
        'desviacion_media_mm',
        est.devs.isEmpty ? '' : (est.devs.reduce((a, b) => a + b) / est.devs.length).toStringAsFixed(2)
      ),
      (
        'desviacion_max_mm',
        est.devs.isEmpty ? '' : est.devs.reduce((a, b) => a > b ? a : b).toStringAsFixed(2)
      ),
      ('capturas_total', filas.length),
    ];
    final porTipo = <String, int>{}, porOjo = <String, int>{};
    for (final f in filas) {
      final tipo = '${f['tipo']}'.isEmpty ? 'sin_dato' : '${f['tipo']}';
      porTipo[tipo] = (porTipo[tipo] ?? 0) + 1;
      if ((tipo == 'tropia' || tipo == 'foria') && '${f['ojo']}'.isNotEmpty) {
        final k = '${tipo}_${f['ojo']}';
        porOjo[k] = (porOjo[k] ?? 0) + 1;
      }
    }
    for (final k in porTipo.keys.toList()..sort()) {
      r.add(('capturas_$k', porTipo[k]!));
    }
    for (final k in porOjo.keys.toList()..sort()) {
      r.add(('capturas_$k', porOjo[k]!));
    }
    r.add(('capturas_manuales', filas.where((f) => f['origen'] == Origen.manual).length));
    final dist = [
      for (final f in filas)
        if ('${f['distancia_est_cm']}'.isNotEmpty) double.parse('${f['distancia_est_cm']}')
    ];
    r.add(('distancia_mediana_est_cm', dist.isEmpty ? '' : mediana(dist).toStringAsFixed(0)));
    r.add(('sin_vista_incidencias', est.incidencias.length));
    r.add((
      'sin_vista_segundos',
      est.incidencias.fold(0.0, (s, i) => s + i.fin - i.inicio).toStringAsFixed(0)
    ));
    final descartes = est.descartes.entries.toList()..sort((a, b) => b.value.compareTo(a.value));
    for (final e in descartes) {
      r.add(('frames_descartados[${e.key}]', e.value));
    }
    r.addAll([
      ('calibrado', calibrado || ses.calibrado ? 'si' : 'no'),
      ('umbral_horizontal_mm', u.horizontalMm.toStringAsFixed(2)),
      ('umbral_vertical_mm', u.verticalMm.toStringAsFixed(2)),
      ('umbral_refijacion_mm', u.refijacionMm.toStringAsFixed(2)),
    ]);
    return r;
  }

  Future<void> _grafica(Sesion ses, DibujarGrafica? dibujar) async {
    final est = ses.est;
    if (dibujar == null || !est.serie.any((d) => !d.vergencia.isNaN)) return;
    final t0 = est.tIni ?? 0.0;
    final paso = (est.serie.length ~/ 20000).clamp(1, est.serie.length);
    final datos = DatosGrafica(
      [
        for (var i = 0; i < est.serie.length; i += paso)
          (t: est.serie[i].t - t0, vergencia: est.serie[i].vergencia, disparidad: est.serie[i].disparidad)
      ],
      [for (final i in est.incidencias) (inicio: i.inicio - t0, fin: i.fin - t0, motivo: i.motivo)],
      [for (final m in est.marcas) (t: m.t - t0, origen: m.origen)],
      ses.umbrales.horizontalMm,
    );
    try {
      await File(p.join(dirInforme.path, 'grafica_vergencia.png')).writeAsBytes(await dibujar(datos), flush: true);
    } catch (e) {
      aviso?.call('No se pudo generar la gráfica: $e');
    }
  }
}
