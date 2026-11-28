/// Cabecera y botonera del monitor.
///
/// Ambas tienen ALTO FIJO: si cambiara con el texto o con el número de botones,
/// la imagen de la cámara se desplazaría y cambiaría de tamaño durante la medición.
library;

import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../dibujo/captura.dart';

const double _interlinea = 1.3;

class CabeceraMonitor extends StatelessWidget {
  const CabeceraMonitor({super.key, required this.mensaje, required this.info, this.desviacion = false});

  static const int lineasMensaje = 3;
  static const int lineasInfo = 2;

  final String mensaje; // los resultados largos se desplazan dentro de su hueco
  final String info;
  final bool desviacion;

  @override
  Widget build(BuildContext context) {
    final escala = MediaQuery.textScalerOf(context);
    double alto(double tamano, int lineas) => (escala.scale(tamano) * _interlinea).ceilToDouble() * lineas;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        SizedBox(
          height: alto(14, lineasMensaje),
          child: SingleChildScrollView(
            key: ValueKey(mensaje), // un mensaje nuevo empieza por arriba
            child: Text(mensaje,
                style: TextStyle(
                    color: desviacion ? colorDesviacion : Colors.white, fontSize: 14, height: _interlinea)),
          ),
        ),
        SizedBox(
          height: alto(12, lineasInfo),
          child: Text(info,
              maxLines: lineasInfo,
              overflow: TextOverflow.ellipsis,
              style: const TextStyle(color: colorInfo, fontSize: 12, height: _interlinea)),
        ),
        const Text(avisoCribado, style: TextStyle(color: colorAviso, fontSize: 11, height: _interlinea)),
      ],
    );
  }
}

class PanelBotones extends StatelessWidget {
  const PanelBotones({super.key, required this.capturas, required this.botones});

  final int capturas;
  final List<Widget> botones;

  @override
  Widget build(BuildContext context) {
    // hueco para dos filas de botones, haya los que haya
    final altoBoton = math.max(48.0, MediaQuery.textScalerOf(context).scale(14) * 1.5 + 24);
    return Padding(
      padding: const EdgeInsets.all(12),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Text('Capturas guardadas: $capturas', style: const TextStyle(color: Colors.white70, fontSize: 12)),
          const SizedBox(height: 8),
          SizedBox(
            height: 2 * altoBoton + 8,
            width: double.infinity,
            child: Center(
              child: SingleChildScrollView(
                child: Wrap(spacing: 8, runSpacing: 8, alignment: WrapAlignment.center, children: botones),
              ),
            ),
          ),
        ],
      ),
    );
  }
}
