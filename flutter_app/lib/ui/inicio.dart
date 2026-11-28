import 'package:flutter/material.dart';

import '../core/config.dart';
import 'ajustes.dart';
import 'monitor.dart';
import 'sesiones.dart';

class PantallaInicio extends StatefulWidget {
  const PantallaInicio(this.almacen, {super.key});

  final AlmacenConfig almacen;

  @override
  State<PantallaInicio> createState() => _PantallaInicioState();
}

class _PantallaInicioState extends State<PantallaInicio> {
  final _paciente = TextEditingController();
  late Configuracion _cfg;
  Calibracion? _calibracion;
  late bool _frontal;
  bool _usarCalibracion = true;

  @override
  void initState() {
    super.initState();
    _recargar();
  }

  void _recargar() {
    _cfg = widget.almacen.cargar();
    _calibracion = widget.almacen.cargarCalibracion();
    _frontal = _cfg.camaraFrontal;
  }

  @override
  void dispose() {
    _paciente.dispose();
    super.dispose();
  }

  Future<void> _abrir(Widget pantalla) async {
    FocusManager.instance.primaryFocus?.unfocus();
    await Navigator.of(context).push(MaterialPageRoute(builder: (_) => pantalla));
    if (mounted) setState(_recargar);
  }

  void _iniciar() {
    final guardada = _usarCalibracion ? _calibracion : null;
    _abrir(PantallaMonitor(
      almacen: widget.almacen,
      cfg: _cfg.copiar(camaraFrontal: _frontal),
      paciente: _paciente.text.trim(),
      calibracion: guardada,
    ));
  }

  @override
  Widget build(BuildContext context) {
    final tema = Theme.of(context);
    final cal = _calibracion;
    return Scaffold(
      appBar: AppBar(title: const Text('Detector de Estrabismo')),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.all(16),
          children: [
            Card(
              color: tema.colorScheme.errorContainer,
              child: Padding(
                padding: const EdgeInsets.all(16),
                child: Text(
                  'Prototipo de cribado: no es un dispositivo médico ni un diagnóstico. '
                  'Confirme siempre con un profesional. Todo valor en grados o dioptrías '
                  'prismáticas es una estimación.',
                  style: TextStyle(color: tema.colorScheme.onErrorContainer),
                ),
              ),
            ),
            const SizedBox(height: 16),
            TextField(
              controller: _paciente,
              maxLength: 40,
              textInputAction: TextInputAction.done,
              decoration: const InputDecoration(
                labelText: 'Código de paciente (opcional)',
                helperText: 'Use un código, no el nombre real',
                border: OutlineInputBorder(),
              ),
            ),
            const SizedBox(height: 8),
            SegmentedButton<bool>(
              segments: const [
                ButtonSegment(value: true, label: Text('Cámara frontal'), icon: Icon(Icons.camera_front)),
                ButtonSegment(value: false, label: Text('Trasera'), icon: Icon(Icons.camera_rear)),
              ],
              selected: {_frontal},
              onSelectionChanged: (s) => setState(() => _frontal = s.first),
            ),
            const SizedBox(height: 8),
            SwitchListTile(
              contentPadding: EdgeInsets.zero,
              title: const Text('Usar calibración guardada'),
              subtitle: Text(cal == null
                  ? 'Sin calibración: se usan los umbrales de Ajustes'
                  : 'Horizontal ${cal.umbrales.horizontalMm.toStringAsFixed(2)} mm, '
                      'vertical ${cal.umbrales.verticalMm.toStringAsFixed(2)} mm'
                      '${cal.fecha == null ? '' : '\n${cal.fecha!.replaceFirst('T', ' ')}'}'),
              value: _usarCalibracion && cal != null,
              onChanged: cal == null ? null : (v) => setState(() => _usarCalibracion = v),
            ),
            const SizedBox(height: 16),
            FilledButton.icon(
              onPressed: _iniciar,
              icon: const Icon(Icons.visibility),
              label: const Padding(padding: EdgeInsets.symmetric(vertical: 14), child: Text('Iniciar sesión')),
            ),
            const SizedBox(height: 12),
            OutlinedButton.icon(
              onPressed: () => _abrir(PantallaSesiones(widget.almacen)),
              icon: const Icon(Icons.folder_open),
              label: const Text('Sesiones guardadas'),
            ),
            const SizedBox(height: 8),
            OutlinedButton.icon(
              onPressed: () => _abrir(PantallaAjustes(widget.almacen)),
              icon: const Icon(Icons.settings),
              label: const Text('Ajustes'),
            ),
            const SizedBox(height: 24),
            Text('by Armando8bits', textAlign: TextAlign.center, style: tema.textTheme.bodySmall),
          ],
        ),
      ),
    );
  }
}
