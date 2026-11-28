/// Marcas sobre los iris e imágenes PNG de cada captura.
library;

import 'dart:async';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/painting.dart';

import '../camara/imagen.dart';
import '../core/analisis.dart';
import '../core/informe.dart';

const String avisoCribado = 'Cribado: no es diagnóstico. Confirmar con un profesional.';

const Color colorMarca = Color(0xFF00E676);
const Color colorDesviacion = Color(0xFFFF5252);
const Color colorAviso = Color(0xFFFFA726);
const Color colorInfo = Color(0xFF4DD0E1);

/// Texto con su esquina superior izquierda en `en`. Devuelve su alto.
double escribir(Canvas canvas, String texto, Offset en, double tamano,
    {Color color = const Color(0xFFFFFFFF), double? anchoMax, FontWeight peso = FontWeight.normal}) {
  final tp = TextPainter(
    text: TextSpan(
      text: texto,
      style: TextStyle(
        color: color,
        fontSize: tamano,
        fontWeight: peso,
        shadows: const [Shadow(blurRadius: 3, color: Color(0xCC000000))],
      ),
    ),
    textDirection: TextDirection.ltr,
  )..layout(maxWidth: anchoMax ?? double.infinity);
  tp.paint(canvas, en);
  final alto = tp.height;
  tp.dispose();
  return alto;
}

/// Puntos de ambos iris y su etiqueta (OD/OI = ojos del paciente). `lm` ya debe
/// estar espejado si la imagen que hay debajo se muestra en espejo.
void pintarIris(Canvas canvas, Size size, List<Punto> lm, double escala) {
  if (lm.length < totalLandmarks) return;
  final pintura = Paint()..color = colorMarca;
  Offset punto(int i) => Offset(lm[i].x * size.width, lm[i].y * size.height);
  for (final ojo in Ojo.values) {
    final o = ojo.indices;
    for (final i in [o.iris, ...o.anillo]) {
      canvas.drawCircle(punto(i), 2 * escala, pintura);
    }
    escribir(canvas, ojo.etiqueta, punto(o.iris) + Offset(-7 * escala, 12 * escala), 11 * escala,
        color: colorMarca);
  }
}

class TextosCaptura {
  const TextosCaptura({
    required this.mensaje,
    required this.info,
    required this.desviacion,
    required this.avisos,
    required this.espejo,
  });

  final String mensaje, info;
  final bool desviacion;
  final List<String> avisos;
  final bool espejo; // en espejo, el OD del paciente queda a la derecha
}

Future<ui.Image> _decodificar(ImagenRgba img) {
  final fin = Completer<ui.Image>();
  ui.decodeImageFromPixels(img.pixeles, img.ancho, img.alto, ui.PixelFormat.rgba8888, fin.complete);
  return fin.future;
}

Future<Uint8List> _png(ui.Image img) async {
  final datos = await img.toByteData(format: ui.ImageByteFormat.png);
  if (datos == null) throw StateError('No se pudo codificar el PNG');
  return datos.buffer.asUint8List();
}

Future<ImagenesCaptura> componerCaptura(ImagenRgba rgba, List<Punto>? lm, TextosCaptura textos) async {
  final base = await _decodificar(rgba);
  try {
    final size = Size(rgba.ancho.toDouble(), rgba.alto.toDouble());
    final k = size.width / 420; // los tamaños están pensados para 420 px de ancho
    final grabador = ui.PictureRecorder();
    final canvas = Canvas(grabador)..drawImage(base, Offset.zero, Paint());
    if (lm != null) pintarIris(canvas, size, lm, k);

    // barra superior: su alto depende de las líneas que ocupe el mensaje
    final ancho = size.width - 20 * k;
    final lineas = [
      (textos.mensaje, 13.0, textos.desviacion ? colorDesviacion : const Color(0xFFFFFFFF)),
      (textos.info, 12.0, colorInfo),
      (avisoCribado, 11.0, colorAviso),
    ];
    var alto = 12 * k;
    for (final (texto, tamano, _) in lineas) {
      final tp = TextPainter(
          text: TextSpan(text: texto, style: TextStyle(fontSize: tamano * k)),
          textDirection: TextDirection.ltr)
        ..layout(maxWidth: ancho);
      alto += tp.height;
      tp.dispose();
    }
    canvas.drawRect(Rect.fromLTWH(0, 0, size.width, alto), Paint()..color = const Color(0xCC000000));
    var y = 6 * k;
    for (final (texto, tamano, color) in lineas) {
      y += escribir(canvas, texto, Offset(10 * k, y), tamano * k, color: color, anchoMax: ancho);
    }

    var yAviso = size.height - 50 * k;
    for (final aviso in textos.avisos.reversed) {
      escribir(canvas, aviso, Offset(10 * k, yAviso), 13 * k,
          color: colorAviso, peso: FontWeight.bold, anchoMax: ancho);
      yAviso -= 22 * k;
    }
    final (izq, der) = textos.espejo ? ('OI', 'OD') : ('OD', 'OI');
    final yOjos = size.height - 24 * k;
    escribir(canvas, izq, Offset(10 * k, yOjos), 14 * k, peso: FontWeight.bold);
    escribir(canvas, der, Offset(size.width - 32 * k, yOjos), 14 * k, peso: FontWeight.bold);

    final dibujo = grabador.endRecording();
    final marcada = await dibujo.toImage(rgba.ancho, rgba.alto);
    dibujo.dispose();
    try {
      return (marcada: await _png(marcada), limpia: await _png(base));
    } finally {
      marcada.dispose();
    }
  } finally {
    base.dispose();
  }
}
