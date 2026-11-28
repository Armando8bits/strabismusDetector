/// Configuración (config.json) y calibración guardada (calibracion.json).
///
/// Equivalente de `prototipo_python/strabismus/config.py`. En el teléfono, `camara` y
/// `resolucion` cambian de forma (cámara frontal/trasera y un nivel de calidad)
/// y no existe `carpeta_resultados`; el resto de claves es igual.
library;

import 'dart:convert';
import 'dart:io';

import 'package:path/path.dart' as p;

import 'analisis.dart';

enum Resolucion {
  media('media', '480p'),
  alta('alta', '720p'),
  muyAlta('muy_alta', '1080p');

  const Resolucion(this.clave, this.etiqueta);

  final String clave;
  final String etiqueta;
}

class Rango {
  const Rango(this.min, this.max, {this.entero = false});

  final double min, max;
  final bool entero;

  /// false también para NaN y para valores que no sean números.
  bool admite(Object? v) =>
      v is num && v >= min && v <= max && (!entero || v == v.roundToDouble());
}

/// Rangos válidos. Fuera de rango se usa el valor por defecto de esa clave.
const Map<String, Rango> rangos = {
  'fov_horizontal_grados': Rango(20, 150),
  'ventana_vivo': Rango(4, 300, entero: true),
  'frames_persistencia': Rango(1, 600, entero: true),
  'duracion_ruido_s': Rango(1, 60),
  'duracion_medicion_s': Rango(1, 60),
  'segundos_sin_vista': Rango(0.5, 600),
};

const Map<String, Rango> rangosUmbrales = {
  'horizontal_mm': Rango(0.1, 20),
  'vertical_mm': Rango(0.1, 20),
  'refijacion_mm': Rango(0.1, 20),
  'apertura_min': Rango(0.01, 0.9),
  'giro_max': Rango(0.01, 0.9),
};

class Configuracion {
  const Configuracion({
    this.camaraFrontal = true,
    this.resolucion = Resolucion.alta,
    this.fovGrados = 65.0,
    this.ventanaVivo = 20,
    this.framesPersistencia = 12,
    this.duracionRuidoS = 3.0,
    this.duracionMedicionS = 5.0,
    this.segundosSinVista = 3.0,
    this.sonido = true,
    this.umbrales = umbralesDefecto,
  });

  final bool camaraFrontal;
  final Resolucion resolucion;
  final double fovGrados; // para estimar la distancia (orientativo)
  final int ventanaVivo; // frames para la mediana del monitor en vivo
  final int framesPersistencia; // frames consecutivos para marcar un evento
  final double duracionRuidoS;
  final double duracionMedicionS;
  final double segundosSinVista;
  final bool sonido;
  final Umbrales umbrales;

  Map<String, Object> toJson() => {
        'camara_frontal': camaraFrontal,
        'resolucion': resolucion.clave,
        'fov_horizontal_grados': fovGrados,
        'ventana_vivo': ventanaVivo,
        'frames_persistencia': framesPersistencia,
        'duracion_ruido_s': duracionRuidoS,
        'duracion_medicion_s': duracionMedicionS,
        'segundos_sin_vista': segundosSinVista,
        'sonido': sonido,
        'umbrales': umbrales.toJson(),
      };

  /// Fusiona `datos` sobre los valores por defecto: ignora claves desconocidas y
  /// sustituye lo que tenga un tipo incorrecto o esté fuera de rango.
  factory Configuracion.fromJson(Map<dynamic, dynamic> datos, {void Function(String)? aviso}) {
    const d = Configuracion();
    final defecto = d.toJson();

    double numero(Map<dynamic, dynamic> m, String clave, Rango r, double porDefecto) {
      if (!m.containsKey(clave)) return porDefecto;
      final v = m[clave];
      if (r.admite(v)) return (v as num).toDouble();
      aviso?.call("config: valor inválido para '$clave' ($v); se usa $porDefecto.");
      return porDefecto;
    }

    double n(String clave) => numero(datos, clave, rangos[clave]!, (defecto[clave] as num).toDouble());

    bool logico(String clave, bool porDefecto) {
      final v = datos[clave];
      return v is bool ? v : porDefecto;
    }

    final extra = datos['umbrales'];
    final base = d.umbrales.toJson();
    final umbrales = {
      for (final k in base.keys)
        k: extra is Map ? numero(extra, k, rangosUmbrales[k]!, base[k]!) : base[k]!,
    };

    return Configuracion(
      camaraFrontal: logico('camara_frontal', d.camaraFrontal),
      resolucion: Resolucion.values.firstWhere((r) => r.clave == datos['resolucion'], orElse: () => d.resolucion),
      fovGrados: n('fov_horizontal_grados'),
      ventanaVivo: n('ventana_vivo').toInt(),
      framesPersistencia: n('frames_persistencia').toInt(),
      duracionRuidoS: n('duracion_ruido_s'),
      duracionMedicionS: n('duracion_medicion_s'),
      segundosSinVista: n('segundos_sin_vista'),
      sonido: logico('sonido', d.sonido),
      umbrales: Umbrales.fromJson(umbrales),
    );
  }

  Configuracion copiar({
    bool? camaraFrontal,
    Resolucion? resolucion,
    double? fovGrados,
    int? ventanaVivo,
    int? framesPersistencia,
    double? duracionRuidoS,
    double? duracionMedicionS,
    double? segundosSinVista,
    bool? sonido,
    Umbrales? umbrales,
  }) =>
      Configuracion(
        camaraFrontal: camaraFrontal ?? this.camaraFrontal,
        resolucion: resolucion ?? this.resolucion,
        fovGrados: fovGrados ?? this.fovGrados,
        ventanaVivo: ventanaVivo ?? this.ventanaVivo,
        framesPersistencia: framesPersistencia ?? this.framesPersistencia,
        duracionRuidoS: duracionRuidoS ?? this.duracionRuidoS,
        duracionMedicionS: duracionMedicionS ?? this.duracionMedicionS,
        segundosSinVista: segundosSinVista ?? this.segundosSinVista,
        sonido: sonido ?? this.sonido,
        umbrales: umbrales ?? this.umbrales,
      );
}

/// Calibración guardada: umbrales, ruido medido y fecha.
class Calibracion {
  const Calibracion(this.umbrales, {this.ruidoMm, this.fecha});

  final Umbrales umbrales;
  final double? ruidoMm;
  final String? fecha;
}

/// Lee y escribe config.json y calibracion.json dentro de `base`.
class AlmacenConfig {
  AlmacenConfig(this.base, {this.aviso});

  final Directory base;
  final void Function(String)? aviso;

  File get archivoConfig => File(p.join(base.path, 'config.json'));
  File get archivoCalibracion => File(p.join(base.path, 'calibracion.json'));
  Directory get carpetaResultados => Directory(p.join(base.path, 'resultados'));

  /// Si falta o es inválida, usa los valores por defecto.
  Configuracion cargar() {
    try {
      if (!archivoConfig.existsSync()) return const Configuracion();
      final datos = jsonDecode(archivoConfig.readAsStringSync());
      if (datos is! Map) throw const FormatException('el JSON debe ser un objeto');
      return Configuracion.fromJson(datos, aviso: aviso);
    } on Exception catch (e) {
      aviso?.call('config.json inválido ($e); se usan valores por defecto.');
      return const Configuracion();
    }
  }

  void guardar(Configuracion cfg) {
    archivoConfig.writeAsStringSync(const JsonEncoder.withIndent('  ').convert(cfg.toJson()));
  }

  bool guardarCalibracion(Umbrales u, double ruidoMm, [File? destino]) {
    final datos = {
      ...u.toJson(),
      'ruido_vergencia_mm': double.parse(ruidoMm.toStringAsFixed(4)),
      'fecha': DateTime.now().toIso8601String().split('.').first,
    };
    final archivo = destino ?? archivoCalibracion;
    try {
      archivo.writeAsStringSync(const JsonEncoder.withIndent('  ').convert(datos));
      return true;
    } on FileSystemException catch (e) {
      aviso?.call('No se pudo guardar la calibración en ${archivo.path}: $e');
      return false;
    }
  }

  /// Calibración guardada, o null si no hay o es inválida.
  Calibracion? cargarCalibracion() {
    try {
      if (!archivoCalibracion.existsSync()) return null;
      final datos = jsonDecode(archivoCalibracion.readAsStringSync());
      if (datos is! Map) return null;
      final base = umbralesDefecto.toJson();
      final valores = <String, double>{};
      for (final k in base.keys) {
        if (!datos.containsKey(k)) continue;
        final v = datos[k];
        if (!rangosUmbrales[k]!.admite(v)) {
          aviso?.call('calibracion.json con valores fuera de rango; se ignora.');
          return null;
        }
        valores[k] = (v as num).toDouble();
      }
      final ruido = datos['ruido_vergencia_mm'];
      final fecha = datos['fecha'];
      return Calibracion(
        Umbrales.fromJson(valores),
        ruidoMm: ruido is num ? ruido.toDouble() : null,
        fecha: fecha is String ? fecha : null,
      );
    } on Exception {
      return null;
    }
  }

  void borrarCalibracion() {
    if (archivoCalibracion.existsSync()) archivoCalibracion.deleteSync();
  }
}
