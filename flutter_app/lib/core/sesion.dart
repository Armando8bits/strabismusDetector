/// Máquina de estados de una sesión (Dart puro: se prueba con muestras sintéticas).
///
/// Equivalente de `prototipo_python/strabismus/sesion.py`; las teclas se sustituyen por métodos.
library;

import 'dart:collection';

import 'analisis.dart';
import 'config.dart';
import 'estadisticas.dart';

const String mensajeInicial = 'Listo: medir, cover test, calibrar o guardar';

/// Más tiempo sin medir ambos ojos y las muestras en vivo dejan de valer.
const double caducidadS = 1.0;

/// Valores de la columna `origen` de registro.csv.
abstract final class Origen {
  static const desviacion = 'automatico_desviacion';
  static const normalizado = 'automatico_normalizado';
  static const manual = 'manual';
  static const medicion = 'medicion_m';
  static const cover = 'cover_c';
}

enum Modo {
  vivo('en vivo'),
  ruido('calibrando'),
  binocular('midiendo'),
  coverElegir('cover test: elegir ojo'),
  coverBasal('cover test 1/3'),
  coverEsperaCubrir('cover test: cubrir'),
  coverCubierto('cover test 2/3'),
  coverEsperaRetiro('cover test: retirar'),
  coverRecuperacion('cover test 3/3');

  const Modo(this.etiqueta);

  final String etiqueta;
}

class Sesion {
  Sesion({
    this.cfg = const Configuracion(),
    Umbrales? umbrales,
    this.calibrado = false,
    this.alRegistrar,
  })  : umbrales = umbrales ?? cfg.umbrales,
        est = Estadisticas(cfg.segundosSinVista, alRegistrar);

  final Configuracion cfg;
  Umbrales umbrales;
  bool calibrado;
  final void Function(String)? alRegistrar;
  final Estadisticas est;

  Modo modo = Modo.vivo;
  List<Acumulador> _acc = const [];
  final Map<String, Resumen?> _fases = {};
  Ojo? ojoCubierto;
  String mensaje = mensajeInicial;
  Hallazgo? ultimo; // último hallazgo
  Montaje? montaje; // lo fija quien captura
  final ListQueue<Muestra> vivo = ListQueue(); // solo muestras con ambos ojos
  double? _tBinocular; // instante de la última muestra de `vivo`
  int racha = 0;
  int rachaNormal = 0;
  bool eventoActivo = false;
  bool cierrePendiente = false; // hubo desviación guardada: falta UN caso "sin desviación"
  String? pendiente; // origen de la captura a guardar
  void Function(Umbrales umbrales, double ruidoMm)? alCalibrar;

  // ---------------- órdenes del usuario ----------------
  void calibrar(double t) {
    if (modo != Modo.vivo) return;
    modo = Modo.ruido;
    _acc = [Acumulador(t, cfg.duracionRuidoS, 0.5)];
    mensaje = 'Calibrando ruido: fije la cámara sin mover la cabeza...';
  }

  void medirBinocular(double t) {
    if (modo != Modo.vivo) return;
    modo = Modo.binocular;
    _acc = [Acumulador(t, cfg.duracionMedicionS, 0.7)];
    mensaje = 'Midiendo: mire a la cámara, ambos ojos abiertos...';
  }

  void iniciarCover() {
    if (modo != Modo.vivo) return;
    modo = Modo.coverElegir;
    mensaje = 'Cover test: elija el ojo a cubrir (OD = derecho del paciente)';
  }

  void elegirOjo(Ojo ojo, double t) {
    if (modo != Modo.coverElegir) return;
    ojoCubierto = ojo;
    _fases.clear();
    modo = Modo.coverBasal;
    _acc = [Acumulador(t, 3.0, 0.7)];
    mensaje = 'Fase 1/3: ambos ojos abiertos, mire un punto fijo...';
  }

  /// El ESPACIO de la versión de escritorio: "ya cubrí" / "retiré la cubierta".
  void continuar(double t) {
    if (modo == Modo.coverEsperaCubrir) {
      modo = Modo.coverCubierto;
      _acc = [Acumulador(t, 2.5, 0.9)];
      mensaje = 'Fase 2/3: mantenga cubierto...';
    } else if (modo == Modo.coverEsperaRetiro) {
      modo = Modo.coverRecuperacion;
      _acc = [Acumulador(t, 0.6, 0.1), Acumulador(t, 1.9, 1.2)];
      mensaje = 'Fase 3/3: sin cubierta, no mueva la mirada...';
    }
  }

  /// Guarda el estado actual (también "sin desviación").
  void guardarManual(double t) {
    if (modo != Modo.vivo) return;
    _caducar(t);
    ultimo = evaluarBinocular(_resumenVivo(), umbrales);
    pendiente = Origen.manual;
  }

  void cancelar() {
    if (modo == Modo.vivo) return;
    _volverAVivo();
    mensaje = 'Cancelado.';
  }

  /// La cámara deja de entregar frames (app en segundo plano): se cancela la
  /// prueba en curso y se descartan las muestras previas.
  void interrumpir(double t) {
    final enPrueba = modo != Modo.vivo;
    _volverAVivo();
    pendiente = null;
    montaje = null;
    est.interrumpir(t);
    if (enPrueba) mensaje = 'Prueba interrumpida.';
  }

  /// Avance de la fase en curso (0..1), o null si no hay ninguna cronometrada.
  double? progreso(double t) => _acc.isEmpty ? null : _acc.last.progreso(t);

  // ---------------- por frame ----------------
  /// m: muestra o null; motivo: por qué no hay muestra. Avanza la máquina de estados.
  void procesar(Muestra? m, double t, [String motivo = '']) {
    _caducar(t);
    final nueva = modo == Modo.vivo && m?.vergencia != null;
    if (nueva) {
      vivo.add(m!);
      while (vivo.length > cfg.ventanaVivo) {
        vivo.removeFirst();
      }
      _tBinocular = t;
    }
    if (m != null && modo != Modo.vivo) {
      for (final a in _acc) {
        a.agregar(m);
      }
    }

    final terminado = _acc.isNotEmpty && _acc.last.terminado(t);
    if (terminado) {
      switch (modo) {
        case Modo.ruido:
          _finCalibracion(_acc.first.resumen(15));
        case Modo.binocular:
          _resultado(evaluarBinocular(_acc.first.resumen(), umbrales), Origen.medicion);
        case Modo.coverBasal:
          _fases['basal'] = _acc.first.resumen();
          modo = Modo.coverEsperaCubrir;
          _acc = const [];
          mensaje = 'Cubra ${ojoCubierto!.etiqueta} (con paleta, sin tocar la cara) y pulse "Ya cubrí"';
        case Modo.coverCubierto:
          _fases['durante'] = _acc.first.resumen();
          modo = Modo.coverEsperaRetiro;
          _acc = const [];
          mensaje = 'Retire la cubierta y pulse "Retirada" en ese momento';
        case Modo.coverRecuperacion:
          final basal = _fases['basal'], durante = _fases['durante'];
          final rIni = _acc[0].resumen(3), rFin = _acc[1].resumen(5);
          if (basal == null || durante == null || rIni == null || rFin == null) {
            _resultado(
                const Hallazgo(TipoHallazgo.insuficiente, ['datos insuficientes en alguna fase; repita']),
                Origen.cover);
          } else {
            _resultado(analizarCover(ojoCubierto!, basal, durante, rIni, rFin, umbrales), Origen.cover);
          }
        case Modo.vivo || Modo.coverElegir || Modo.coverEsperaCubrir || Modo.coverEsperaRetiro:
          break;
      }
    }

    final (h, res) = _monitorVivo(nueva);
    // un frame suelto sin medición (parpadeo) no corta la gráfica; un hueco caducado sí
    final enSerie = nueva || modo != Modo.vivo || _tBinocular == null;
    est.frame(t, m, motivo, h, res, enSerie);
  }

  void _finCalibracion(Resumen? r) {
    if (r == null) {
      mensaje = 'Calibración fallida: ojos poco visibles. Repita.';
    } else {
      // base = umbrales de la configuración: la calibración solo los sube
      umbrales = calibrarRuido(r, cfg.umbrales);
      calibrado = true;
      mensaje = 'Ruido ${r.ruidoVergencia.toStringAsFixed(2)} mm -> umbral horizontal '
          '${umbrales.horizontalMm.toStringAsFixed(2)} mm, vertical ${umbrales.verticalMm.toStringAsFixed(2)} mm';
      alCalibrar?.call(umbrales, r.ruidoVergencia);
    }
    _volverAVivo();
  }

  void _resultado(Hallazgo h, String origen) {
    ultimo = h;
    mensaje = h.texto;
    alRegistrar?.call('${h.tipo.name.toUpperCase()}: ${h.texto}');
    _volverAVivo();
    if (h.hayDesviacion) {
      pendiente = origen;
      cierrePendiente = true;
    }
  }

  /// Fin o cancelación de una prueba: se descartan las muestras previas a ella.
  void _volverAVivo() {
    modo = Modo.vivo;
    _acc = const [];
    _olvidar();
    eventoActivo = false;
  }

  void _olvidar() {
    vivo.clear();
    _tBinocular = null;
    racha = rachaNormal = 0;
  }

  /// Sin ver ambos ojos durante [caducidadS], lo medido antes ya no describe el
  /// presente. El evento activo se mantiene: solo una medición normal lo termina.
  void _caducar(double t) {
    final ultima = _tBinocular;
    if (ultima != null && t - ultima > caducidadS) _olvidar();
  }

  Resumen? _resumenVivo() {
    final n = cfg.ventanaVivo ~/ 2;
    return vivo.length >= n ? resumir(vivo.toList(), n) : null;
  }

  /// Detección continua con persistencia (evita falsos positivos por ruido o
  /// parpadeos). Solo avanza con una medición `nueva` de ambos ojos: los demás
  /// frames ni suman ni reinician. Devuelve (null, null) si no se evaluó.
  (Hallazgo?, Resumen?) _monitorVivo(bool nueva) {
    if (modo != Modo.vivo) {
      racha = rachaNormal = 0;
      return (null, null);
    }
    if (!nueva) return (null, null);
    final res = _resumenVivo();
    final h = evaluarBinocular(res, umbrales);
    if (h.tipo == TipoHallazgo.tropia) {
      racha++;
      rachaNormal = 0;
    } else {
      racha = 0;
      if (h.tipo == TipoHallazgo.ninguna) {
        eventoActivo = false;
        rachaNormal++;
      }
    }
    // Tras una desviación guardada se guarda UN caso "sin desviación" cuando se
    // normaliza de forma sostenida; no más hasta que haya otra desviación.
    if (cierrePendiente && rachaNormal >= cfg.framesPersistencia) {
      cierrePendiente = false;
      ultimo = h;
      pendiente = Origen.normalizado;
      alRegistrar?.call('Sin desviación (se normalizó): ${h.texto}');
    }
    if (racha >= cfg.framesPersistencia && !eventoActivo) {
      eventoActivo = true;
      ultimo = h;
      pendiente = Origen.desviacion;
      cierrePendiente = true;
      alRegistrar?.call('Desviación sostenida detectada en vivo: ${h.texto}');
    }
    return (h, res);
  }

  String estadoVivo() {
    final res = _resumenVivo();
    if (res == null || res.vergencia == null) return 'vergencia: --   vertical: --';
    return 'vergencia ${conSigno(res.vergencia!)} mm   vertical ${conSigno(res.disparidadVertical!)} mm';
  }
}
