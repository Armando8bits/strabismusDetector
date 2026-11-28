/// Gráfica de vergencia y disparidad vertical en el tiempo (PNG).
library;

import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/painting.dart';

import '../core/informe.dart';
import '../core/sesion.dart';
import 'captura.dart';

const _ancho = 1210.0, _alto = 495.0;
const _area = Rect.fromLTRB(70, 44, _ancho - 20, _alto - 56);
const _azul = Color(0xFF1F4E9C), _naranja = Color(0xFFE08A1E);
const _verde = Color(0xFF2E7D32), _rojo = Color(0xFFC62828);
const _tinta = Color(0xFF222222);

/// Paso "redondo" (1, 2, 5 x 10^n) para unas 6 divisiones.
double _paso(double rango) {
  final bruto = rango / 6;
  final base = math.pow(10, (math.log(bruto) / math.ln10).floor()).toDouble();
  final f = bruto / base;
  return base * (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10);
}

void _texto(Canvas c, String s, Offset en, {double tamano = 13, Color color = _tinta, double anclaX = 0}) {
  final tp = TextPainter(
      text: TextSpan(text: s, style: TextStyle(color: color, fontSize: tamano)),
      textDirection: TextDirection.ltr)
    ..layout();
  tp.paint(c, en - Offset(tp.width * anclaX, 0));
  tp.dispose();
}

Future<Uint8List> dibujarGrafica(DatosGrafica d) async {
  final grabador = ui.PictureRecorder();
  final canvas = Canvas(grabador);
  canvas.drawRect(const Rect.fromLTWH(0, 0, _ancho, _alto), Paint()..color = const Color(0xFFFFFFFF));

  var tMax = 1.0;
  var minimo = -d.umbralHorizontalMm, maximo = d.umbralHorizontalMm;
  for (final s in d.serie) {
    tMax = math.max(tMax, s.t);
    for (final v in [s.vergencia, s.disparidad]) {
      if (v.isNaN) continue;
      minimo = math.min(minimo, v);
      maximo = math.max(maximo, v);
    }
  }
  final margen = (maximo - minimo) * 0.08;
  minimo -= margen;
  maximo += margen;

  double x(double t) => _area.left + (t / tMax).clamp(0.0, 1.0) * _area.width;
  double y(double v) => _area.bottom - (v - minimo) / (maximo - minimo) * _area.height;
  Paint linea(Color color, double grosor) => Paint()
    ..color = color
    ..strokeWidth = grosor
    ..style = PaintingStyle.stroke;

  // zona normal y tramos sin ver la cara
  canvas.drawRect(
      Rect.fromLTRB(_area.left, y(d.umbralHorizontalMm), _area.right, y(-d.umbralHorizontalMm)),
      Paint()..color = _verde.withValues(alpha: 0.10));
  for (final i in d.incidencias) {
    canvas.drawRect(Rect.fromLTRB(x(i.inicio), _area.top, x(i.fin), _area.bottom),
        Paint()..color = const Color(0x40888888));
  }

  // ejes y marcas
  final pasoY = _paso(maximo - minimo);
  for (var v = (minimo / pasoY).ceil() * pasoY; v <= maximo; v += pasoY) {
    canvas.drawLine(Offset(_area.left - 5, y(v)), Offset(_area.left, y(v)), linea(_tinta, 1));
    _texto(canvas, v.toStringAsFixed(pasoY < 1 ? 1 : 0), Offset(_area.left - 10, y(v) - 8), anclaX: 1);
  }
  final pasoX = _paso(tMax);
  for (var t = 0.0; t <= tMax; t += pasoX) {
    canvas.drawLine(Offset(x(t), _area.bottom), Offset(x(t), _area.bottom + 5), linea(_tinta, 1));
    _texto(canvas, t.toStringAsFixed(pasoX < 1 ? 1 : 0), Offset(x(t), _area.bottom + 8), anclaX: 0.5);
  }
  canvas.drawLine(Offset(_area.left, y(0)), Offset(_area.right, y(0)), linea(const Color(0xFF444444), 0.7));
  canvas.drawRect(_area, linea(_tinta, 1));

  // series: NaN corta la línea
  void serie(double Function(int i) valor, Color color, double grosor) {
    final camino = Path();
    var abierto = false;
    for (var i = 0; i < d.serie.length; i++) {
      final v = valor(i);
      if (v.isNaN) {
        abierto = false;
        continue;
      }
      final px = x(d.serie[i].t), py = y(v);
      abierto ? camino.lineTo(px, py) : camino.moveTo(px, py);
      abierto = true;
    }
    canvas.drawPath(camino, linea(color, grosor));
  }

  serie((i) => d.serie[i].vergencia, _azul, 1.6);
  serie((i) => d.serie[i].disparidad, _naranja.withValues(alpha: 0.85), 1.1);

  // capturas guardadas (línea punteada)
  for (final m in d.marcas) {
    final color = m.origen == Origen.normalizado ? _verde : _rojo;
    for (var py = _area.top; py < _area.bottom; py += 7) {
      canvas.drawLine(Offset(x(m.t), py), Offset(x(m.t), math.min(py + 3, _area.bottom)), linea(color, 1.2));
    }
  }

  _texto(canvas, 'Vergencia en el tiempo (gris: sin ver la cara; líneas: capturas guardadas)',
      const Offset(_ancho / 2, 12), tamano: 16, anclaX: 0.5);
  _texto(canvas, 'tiempo (s)', Offset(_area.center.dx, _alto - 26), anclaX: 0.5);
  _texto(canvas, 'mm', Offset(14, _area.center.dy - 8));

  // leyenda
  final leyenda = [
    (_azul, 'vergencia (mm)'),
    (_naranja, 'disparidad vertical (mm)'),
    (colorMarca, 'zona normal (±${d.umbralHorizontalMm.toStringAsFixed(1)} mm)'),
  ];
  final caja = Rect.fromLTWH(_area.right - 230, _area.top + 6, 224, leyenda.length * 18 + 8);
  canvas.drawRect(caja, Paint()..color = const Color(0xE6FFFFFF));
  canvas.drawRect(caja, linea(const Color(0xFFCCCCCC), 1));
  for (var i = 0; i < leyenda.length; i++) {
    final py = caja.top + 5 + i * 18;
    canvas.drawRect(Rect.fromLTWH(caja.left + 8, py + 6, 22, 4), Paint()..color = leyenda[i].$1);
    _texto(canvas, leyenda[i].$2, Offset(caja.left + 38, py), tamano: 12);
  }

  final dibujo = grabador.endRecording();
  final imagen = await dibujo.toImage(_ancho.toInt(), _alto.toInt());
  dibujo.dispose();
  try {
    final datos = await imagen.toByteData(format: ui.ImageByteFormat.png);
    return datos!.buffer.asUint8List();
  } finally {
    imagen.dispose();
  }
}
