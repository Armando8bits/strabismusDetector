/// Lógica de medición de desviación ocular (Dart puro, sin cámara ni interfaz).
///
/// Es el equivalente de `prototipo_python/strabismus/analisis.py`; cualquier cambio de criterio
/// debe aplicarse en los dos (la prueba `paridad_test.dart` los compara).
///
/// * Se mide la posición del IRIS (landmarks 468-477 de FaceMesh) dentro de cada
///   ojo, no la altura de los párpados.
/// * Las posiciones se expresan en milímetros usando el diámetro del iris
///   (~11.7 mm) como regla.
/// * Los ejes se rotan según la línea de los pómulos; se descartan frames con
///   parpadeo o cabeza girada.
/// * Convención por ojo: h = NASAL (+) / TEMPORAL (-); v = ARRIBA (+).
///   vergencia = h_od + h_oi (0 en cualquier mirada conjugada);
///   disparidad vertical = v_od - v_oi.
///
/// Todo valor en grados / dioptrías prismáticas es una ESTIMACIÓN de cribado.
library;

import 'dart:math' as math;

const double irisMm = 11.7; // diámetro medio del iris humano
const double radioGloboMm = 11.0; // distancia aprox. centro de rotación -> pupila

/// Landmark en coordenadas normalizadas (0..1) de la imagen derecha y sin espejo.
typedef Punto = ({double x, double y});

/// Desplazamiento de un iris en mm: h (nasal +), v (arriba +).
typedef Par = ({double h, double v});

class IndicesOjo {
  const IndicesOjo({
    required this.externo,
    required this.interno,
    required this.sup,
    required this.inf,
    required this.iris,
    required this.anillo,
    required this.signoNasal,
  });

  final int externo, interno, sup, inf, iris;
  final List<int> anillo;
  final int signoNasal;
}

/// OD = ojo derecho del SUJETO (aparece a la izquierda en la imagen sin espejo).
enum Ojo {
  od(IndicesOjo(
      externo: 33, interno: 133, sup: 159, inf: 145, iris: 468, anillo: [469, 470, 471, 472], signoNasal: 1)),
  oi(IndicesOjo(
      externo: 263, interno: 362, sup: 386, inf: 374, iris: 473, anillo: [474, 475, 476, 477], signoNasal: -1));

  const Ojo(this.indices);

  final IndicesOjo indices;

  Ojo get otro => this == Ojo.od ? Ojo.oi : Ojo.od;
  String get etiqueta => name.toUpperCase();
}

const int bordeOd = 234, bordeOi = 454, nariz = 1;
const int totalLandmarks = 478;

class Umbrales {
  const Umbrales({
    this.horizontalMm = 1.0, // ~5° / ~9 Δ de vergencia
    this.verticalMm = 0.8,
    this.refijacionMm = 0.7, // movimiento de refijación en el cover test
    this.aperturaMin = 0.18, // apertura palpebral / ancho del ojo; menor => parpadeo
    this.giroMax = 0.20, // tolerancia de asimetría nariz-pómulos (yaw)
  });

  final double horizontalMm, verticalMm, refijacionMm, aperturaMin, giroMax;

  /// Mismas claves que `config.json` / `calibracion.json`.
  Map<String, double> toJson() => {
        'horizontal_mm': horizontalMm,
        'vertical_mm': verticalMm,
        'refijacion_mm': refijacionMm,
        'apertura_min': aperturaMin,
        'giro_max': giroMax,
      };

  factory Umbrales.fromJson(Map<String, double> m) => Umbrales(
        horizontalMm: m['horizontal_mm'] ?? 1.0,
        verticalMm: m['vertical_mm'] ?? 0.8,
        refijacionMm: m['refijacion_mm'] ?? 0.7,
        aperturaMin: m['apertura_min'] ?? 0.18,
        giroMax: m['giro_max'] ?? 0.20,
      );

  @override
  bool operator ==(Object other) =>
      other is Umbrales &&
      other.horizontalMm == horizontalMm &&
      other.verticalMm == verticalMm &&
      other.refijacionMm == refijacionMm &&
      other.aperturaMin == aperturaMin &&
      other.giroMax == giroMax;

  @override
  int get hashCode => Object.hash(horizontalMm, verticalMm, refijacionMm, aperturaMin, giroMax);

  @override
  String toString() => 'Umbrales(${toJson()})';
}

const Umbrales umbralesDefecto = Umbrales();

// ----------------------------------------------------------------------------
// Muestras
// ----------------------------------------------------------------------------

/// Medición de un frame. od/oi es null si ese ojo no es válido.
class Muestra {
  const Muestra(this.t, this.od, this.oi);

  final double t;
  final Par? od;
  final Par? oi;

  double? get vergencia => od == null || oi == null ? null : od!.h + oi!.h;
  double? get disparidadVertical => od == null || oi == null ? null : od!.v - oi!.v;
}

/// Vector 2D en píxeles.
class _V {
  const _V(this.x, this.y);

  final double x, y;

  _V operator +(_V o) => _V(x + o.x, y + o.y);
  _V operator -(_V o) => _V(x - o.x, y - o.y);
  _V operator /(double k) => _V(x / k, y / k);
  double dot(_V o) => x * o.x + y * o.y;
  double get norma => math.sqrt(x * x + y * y);
}

List<_V> _aPixeles(List<Punto> lm, int ancho, int alto) =>
    [for (final p in lm) _V(p.x * ancho, p.y * alto)];

double _diametroIris(List<_V> p, IndicesOjo o) {
  var suma = 0.0;
  for (final i in o.anillo) {
    suma += (p[i] - p[o.iris]).norma;
  }
  return 2.0 * suma / o.anillo.length;
}

typedef Medicion = ({Muestra? muestra, String motivo});

/// Convierte landmarks normalizados en una [Muestra]. `motivo` es "" si hubo muestra.
Medicion medir(List<Punto> lm, int ancho, int alto, double t, [Umbrales u = umbralesDefecto]) {
  Medicion descartar(String motivo) => (muestra: null, motivo: motivo);

  if (lm.length < totalLandmarks) return descartar('sin iris');
  final p = _aPixeles(lm, ancho, alto);

  final borde = p[bordeOi] - p[bordeOd];
  if (borde.norma <= 1e-9) return descartar('cara no válida');
  final ejex = borde / borde.norma;
  final arriba = _V(ejex.y, -ejex.x); // perpendicular, "arriba" respecto a la cabeza

  final dOd = (p[nariz] - p[bordeOd]).norma;
  final dOi = (p[nariz] - p[bordeOi]).norma;
  if (dOd < 1e-9 || dOi < 1e-9 || (dOd / dOi - 1.0).abs() > u.giroMax) {
    return descartar('cabeza girada');
  }

  final crudo = <Ojo, ({_V d, double dIris})>{};
  for (final ojo in Ojo.values) {
    final o = ojo.indices;
    final ext = p[o.externo], inte = p[o.interno];
    final anchoOjo = (ext - inte).norma;
    if (anchoOjo < 1e-9) continue;
    final apertura = (p[o.sup] - p[o.inf]).norma / anchoOjo;
    if (apertura < u.aperturaMin) continue; // parpadeo / ojo cerrado u ocluido
    final iris = p[o.iris];
    final eje = inte - ext;
    final proy = (iris - ext).dot(eje) / eje.dot(eje);
    if (!(proy > 0.05 && proy < 0.95)) continue; // iris fuera de la abertura
    final dIris = _diametroIris(p, o);
    if (dIris < 1e-9) continue;
    crudo[ojo] = (d: iris - (ext + inte) / 2.0, dIris: dIris);
  }

  if (crudo.isEmpty) return descartar('parpadeo / ojos no visibles');
  if (crudo.length == 2) {
    final a = crudo[Ojo.od]!.dIris, b = crudo[Ojo.oi]!.dIris;
    if ((a / b - 1.0).abs() > 0.25) return descartar('iris inconsistentes');
  }

  final mmPx = irisMm / (crudo.values.fold(0.0, (s, c) => s + c.dIris) / crudo.length);
  Par? par(Ojo ojo) {
    final c = crudo[ojo];
    if (c == null) return null;
    return (h: c.d.dot(ejex) * ojo.indices.signoNasal * mmPx, v: c.d.dot(arriba) * mmPx);
  }

  return (muestra: Muestra(t, par(Ojo.od), par(Ojo.oi)), motivo: '');
}

// ----------------------------------------------------------------------------
// Resúmenes
// ----------------------------------------------------------------------------
class Resumen {
  const Resumen({
    this.od,
    this.oi,
    this.nOd = 0,
    this.nOi = 0,
    this.vergencia,
    this.disparidadVertical,
    this.nBin = 0,
    this.ruidoVergencia = 0.0,
  });

  final Par? od; // mediana del ojo derecho
  final Par? oi;
  final int nOd, nOi;
  final double? vergencia; // mediana, solo frames con ambos ojos
  final double? disparidadVertical;
  final int nBin;
  final double ruidoVergencia; // MAD escalada (≈ desviación típica robusta)

  Par? ojo(Ojo o) => o == Ojo.od ? od : oi;
}

double mediana(Iterable<double> valores) {
  final v = valores.toList()..sort();
  if (v.isEmpty) throw StateError('mediana de una lista vacía');
  final m = v.length ~/ 2;
  return v.length.isOdd ? v[m] : (v[m - 1] + v[m]) / 2.0;
}

Par _mediana2(List<Par> v) => (h: mediana(v.map((p) => p.h)), v: mediana(v.map((p) => p.v)));

/// Mediana robusta de una lista de muestras. null si no hay suficientes frames válidos.
Resumen? resumir(List<Muestra> muestras, [int minimo = 8]) {
  final ods = [for (final m in muestras) if (m.od != null) m.od!];
  final ois = [for (final m in muestras) if (m.oi != null) m.oi!];
  final bins = [for (final m in muestras) if (m.od != null && m.oi != null) m];
  if (ods.length < minimo && ois.length < minimo) return null;
  final verg = [for (final m in bins) m.vergencia!];
  final vert = [for (final m in bins) m.disparidadVertical!];
  final bin = bins.length >= minimo && bins.isNotEmpty;
  final medVerg = bin ? mediana(verg) : null;
  final medVert = bin ? mediana(vert) : null;
  final ruido = medVerg == null ? 0.0 : 1.4826 * mediana(verg.map((v) => (v - medVerg).abs()));
  return Resumen(
    od: ods.length >= minimo && ods.isNotEmpty ? _mediana2(ods) : null,
    oi: ois.length >= minimo && ois.isNotEmpty ? _mediana2(ois) : null,
    nOd: ods.length,
    nOi: ois.length,
    vergencia: medVerg,
    disparidadVertical: medVert,
    nBin: bins.length,
    ruidoVergencia: ruido,
  );
}

/// Recoge muestras entre inicio+descartar e inicio+duracion (segundos).
class Acumulador {
  Acumulador(this.inicio, this.duracion, [this.descartar = 0.0]);

  final double inicio, duracion, descartar;
  final List<Muestra> muestras = [];

  void agregar(Muestra m) {
    if (m.t >= inicio + descartar && m.t <= inicio + duracion) muestras.add(m);
  }

  bool terminado(double t) => t >= inicio + duracion;

  double progreso(double t) => ((t - inicio) / duracion).clamp(0.0, 1.0);

  Resumen? resumen([int minimo = 8]) => resumir(muestras, minimo);
}

// ----------------------------------------------------------------------------
// Magnitudes
// ----------------------------------------------------------------------------
double mmAGrados(double mm) => math.asin(math.min(mm.abs() / radioGloboMm, 1.0)) * 180.0 / math.pi;

double mmADioptrias(double mm) => 100.0 * math.tan(mmAGrados(mm) * math.pi / 180.0);

/// Equivalente al formato `{:+.1f}` de Python.
String conSigno(double v, [int decimales = 1]) {
  final s = v.toStringAsFixed(decimales);
  return s.startsWith('-') ? s : '+$s';
}

String _magnitud(double mm) => '${mm.abs().toStringAsFixed(1)} mm ≈ ${mmAGrados(mm).toStringAsFixed(0)}° '
    '≈ ${mmADioptrias(mm).toStringAsFixed(0)} Δ';

/// Ajusta los umbrales al ruido real del montaje.
///
/// Nunca baja de los umbrales base: solo los sube si el ruido lo exige. No
/// normaliza al paciente (hacerlo ocultaría un estrabismo real).
Umbrales calibrarRuido(Resumen res, [Umbrales base = umbralesDefecto, double k = 4.0]) {
  final ruido = res.ruidoVergencia;
  return Umbrales(
    horizontalMm: math.max(base.horizontalMm, k * ruido),
    verticalMm: math.max(base.verticalMm, k * ruido),
    refijacionMm: math.max(base.refijacionMm, k * ruido),
    aperturaMin: base.aperturaMin,
    giroMax: base.giroMax,
  );
}

// ----------------------------------------------------------------------------
// Hallazgos
// ----------------------------------------------------------------------------

/// Los nombres se escriben tal cual en los CSV.
enum TipoHallazgo { ninguna, tropia, foria, insuficiente }

class Hallazgo {
  const Hallazgo(
    this.tipo,
    this.lineas, {
    this.ojo,
    this.devHMm = 0.0,
    this.devVMm = 0.0,
    this.vergenciaMm,
    this.disparidadMm,
  });

  final TipoHallazgo tipo;
  final List<String> lineas;
  final Ojo? ojo; // ojo desviado, si se pudo determinar
  final double devHMm; // + eso / - exo (desviación del ojo desviado)
  final double devVMm; // + hiper / - hipo
  final double? vergenciaMm; // medida bruta (solo evaluación binocular)
  final double? disparidadMm;

  bool get hayDesviacion => tipo == TipoHallazgo.tropia || tipo == TipoHallazgo.foria;

  String get texto => lineas.join(' | ');
}

String _nombreOjo(Ojo? o) => o?.etiqueta ?? 'ojo indeterminado';

({List<String> partes, List<String> lineas}) _descripcion(
    double devH, double devV, bool tropia, double uH, double uV) {
  final partes = <String>[], lineas = <String>[];
  if (devH.abs() >= uH) {
    partes.add(tropia
        ? (devH > 0 ? 'endotropía' : 'exotropía')
        : (devH > 0 ? 'endoforia' : 'exoforia'));
    lineas.add('componente horizontal: ${_magnitud(devH)}');
  }
  if (devV.abs() >= uV) {
    partes.add(tropia
        ? (devV > 0 ? 'hipertropía' : 'hipotropía')
        : (devV > 0 ? 'hiperforia' : 'hipoforia'));
    lineas.add('componente vertical: ${_magnitud(devV)}');
  }
  return (partes: partes, lineas: lineas);
}

/// Evaluación con ambos ojos abiertos: detecta tropía (desviación manifiesta).
Hallazgo evaluarBinocular(Resumen? res, [Umbrales u = umbralesDefecto]) {
  if (res == null || res.vergencia == null) {
    return const Hallazgo(TipoHallazgo.insuficiente, ['datos insuficientes: ambos ojos deben verse bien']);
  }
  final verg = res.vergencia!, disp = res.disparidadVertical!;
  final hManifiesta = verg.abs() >= u.horizontalMm;
  final vManifiesta = disp.abs() >= u.verticalMm;
  if (!(hManifiesta || vManifiesta)) {
    return Hallazgo(
      TipoHallazgo.ninguna,
      ['sin tropía manifiesta (vergencia ${conSigno(verg)} mm, vertical ${conSigno(disp)} mm)'],
      vergenciaMm: verg,
      disparidadMm: disp,
    );
  }

  // Ojo desviado (heurística): el que más se aleja de la mirada conjugada.
  // Con solo la medición binocular es PROBABLE; el cover test lo confirma.
  final Ojo ojo;
  if (hManifiesta) {
    ojo = res.od!.h.abs() > res.oi!.h.abs() ? Ojo.od : Ojo.oi;
  } else {
    ojo = disp > 0 ? Ojo.od : Ojo.oi; // el más alto se toma como desviado
  }
  final devH = hManifiesta ? verg : 0.0;
  final devV = vManifiesta ? (ojo == Ojo.od ? disp : -disp) : 0.0;
  final d = _descripcion(devH, devV, true, u.horizontalMm, u.verticalMm);
  return Hallazgo(
    TipoHallazgo.tropia,
    [
      'posible ${d.partes.join(' + ')} (ojo probable: ${_nombreOjo(ojo)}; confirmar con cover test)',
      ...d.lineas,
    ],
    ojo: ojo,
    devHMm: devH,
    devVMm: devV,
    vergenciaMm: verg,
    disparidadMm: disp,
  );
}

/// Cover / uncover test.
///
/// * `cubierto`: el ojo que se tapó.
/// * `basal`: ambos ojos abiertos, antes de tapar.
/// * `durante`: mientras está tapado (solo el otro ojo es visible).
/// * `inicioRec` / `finRec`: el ojo cubierto justo tras destaparlo y ya estabilizado.
///
/// Si al tapar un ojo el OTRO se mueve para fijar, el otro estaba desviado
/// (tropía). Si hay desviación manifiesta pero tapar no mueve al otro, el
/// desviado es el tapado. Si no hay tropía pero el ojo tapado se mueve para
/// refijar al destaparlo: foria.
Hallazgo analizarCover(Ojo cubierto, Resumen basal, Resumen durante, Resumen inicioRec, Resumen finRec,
    [Umbrales u = umbralesDefecto]) {
  final otro = cubierto.otro;
  final bOtro = basal.ojo(otro), dOtro = durante.ojo(otro);
  final ini = inicioRec.ojo(cubierto), fin = finRec.ojo(cubierto);
  if (bOtro == null || dOtro == null || ini == null || fin == null) {
    return const Hallazgo(
        TipoHallazgo.insuficiente, ['datos insuficientes en alguna fase de la prueba; repita']);
  }

  final manifiesta = evaluarBinocular(basal, u);
  final dH = dOtro.h - bOtro.h, dV = dOtro.v - bOtro.v;
  final mueveOtro = math.sqrt(dH * dH + dV * dV) >= u.refijacionMm;
  final hayTropia = manifiesta.tipo == TipoHallazgo.tropia;

  if (hayTropia || mueveOtro) {
    final ojo = mueveOtro ? otro : cubierto;
    final double devH;
    var devV = 0.0;
    if (mueveOtro && !hayTropia) {
      // tropía intermitente/pequeña: se infiere del movimiento de refijación
      devH = -dH;
      devV = -dV;
    } else {
      devH = manifiesta.devHMm;
      devV = manifiesta.devVMm;
      // alinear el signo vertical con el ojo realmente desviado
      if (manifiesta.ojo != ojo) devV = -devV;
    }
    final d = _descripcion(devH, devV, true, u.refijacionMm, u.refijacionMm);
    final partes = d.partes.isEmpty ? ['desviación pequeña'] : d.partes;
    return Hallazgo(
      TipoHallazgo.tropia,
      ['TROPÍA (manifiesta): ${partes.join(' + ')}, ojo desviado: ${_nombreOjo(ojo)}', ...d.lineas],
      ojo: ojo,
      devHMm: devH,
      devVMm: devV,
    );
  }

  final rH = fin.h - ini.h, rV = fin.v - ini.v;
  if (math.sqrt(rH * rH + rV * rV) >= u.refijacionMm) {
    // El ojo se movió para recuperar la fusión: la desviación latente es la opuesta.
    final devH = -rH, devV = -rV;
    final d = _descripcion(devH, devV, false, u.refijacionMm, u.refijacionMm);
    if (d.partes.isNotEmpty) {
      return Hallazgo(
        TipoHallazgo.foria,
        ['FORIA (latente): ${d.partes.join(' + ')}, ojo: ${_nombreOjo(cubierto)}', ...d.lineas],
        ojo: cubierto,
        devHMm: devH,
        devVMm: devV,
      );
    }
  }

  return const Hallazgo(TipoHallazgo.ninguna,
      ['sin desviación significativa: no hay tropía ni foria por encima del umbral']);
}

// ----------------------------------------------------------------------------
// Chequeo del montaje (encuadre, distancia, postura)
// ----------------------------------------------------------------------------
class Montaje {
  const Montaje(this.avisos, {this.irisPx, this.distanciaCm});

  final List<String> avisos; // vacío si el montaje es adecuado
  final double? irisPx; // diámetro medio del iris en píxeles
  final double? distanciaCm; // estimación aproximada a la cámara
}

const double irisPxMin = 9.0; // por debajo, muy pocos píxeles para medir en mm
const double anchoCaraMin = 0.18; // fracción del ancho de imagen
const double anchoCaraMax = 0.75;
const double rollMaxGrados = 20.0;

/// Avisa si el encuadre/distancia/postura pueden degradar la medición.
///
/// La distancia se estima con el diámetro del iris y el campo de visión del
/// LADO LARGO del sensor (`fovGrados`): en un teléfono en vertical es el alto
/// de la imagen. Es solo orientativa.
Montaje chequeoMontaje(List<Punto> lm, int ancho, int alto,
    [double fovGrados = 65.0, Umbrales u = umbralesDefecto]) {
  if (lm.length < totalLandmarks) return const Montaje(['sin iris detectado']);
  final p = _aPixeles(lm, ancho, alto);
  final avisos = <String>[];

  final borde = p[bordeOi] - p[bordeOd];
  final anchoCara = borde.norma / ancho;
  final cx = (p[bordeOd].x + p[bordeOi].x) / 2 / ancho;
  final cy = p[nariz].y / alto;
  if ((cx - 0.5).abs() > 0.25 || (cy - 0.5).abs() > 0.30) avisos.add('cara descentrada');
  if (anchoCara < anchoCaraMin) {
    avisos.add('muy lejos');
  } else if (anchoCara > anchoCaraMax) {
    avisos.add('muy cerca');
  }

  final roll = (math.atan2(borde.y, borde.x) * 180.0 / math.pi).abs();
  if (roll > rollMaxGrados) avisos.add('cabeza inclinada');

  final dOd = (p[nariz] - p[bordeOd]).norma;
  final dOi = (p[nariz] - p[bordeOi]).norma;
  if (dOd > 1e-9 && dOi > 1e-9 && (dOd / dOi - 1.0).abs() > 0.6 * u.giroMax) {
    avisos.add('cabeza girada');
  }

  final iris = [
    for (final o in Ojo.values)
      if (_diametroIris(p, o.indices) > 1e-9) _diametroIris(p, o.indices)
  ];
  final irisPx = iris.isEmpty ? null : iris.reduce((a, b) => a + b) / iris.length;
  double? distancia;
  if (irisPx != null) {
    if (irisPx < irisPxMin) avisos.add('iris muy pequeño (acérquese)');
    final fPx = (math.max(ancho, alto) / 2.0) / math.tan(fovGrados * math.pi / 180.0 / 2.0);
    distancia = fPx * irisMm / irisPx / 10.0;
  }
  return Montaje(avisos, irisPx: irisPx, distanciaCm: distancia);
}
