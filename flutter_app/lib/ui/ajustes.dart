/// Edición de config.json y gestión de la calibración guardada.
library;

import 'package:flutter/material.dart';

import '../core/config.dart';

const Map<String, String> _etiquetas = {
  'fov_horizontal_grados': 'Campo de visión del lado largo (°)',
  'ventana_vivo': 'Frames de la mediana en vivo',
  'frames_persistencia': 'Frames seguidos para marcar un evento',
  'duracion_ruido_s': 'Duración de la calibración (s)',
  'duracion_medicion_s': 'Duración de la medición (s)',
  'segundos_sin_vista': 'Segundos sin ver la cara antes de avisar',
  'horizontal_mm': 'Umbral horizontal (mm)',
  'vertical_mm': 'Umbral vertical (mm)',
  'refijacion_mm': 'Umbral de refijación (mm)',
  'apertura_min': 'Apertura palpebral mínima',
  'giro_max': 'Giro de cabeza tolerado',
};

class PantallaAjustes extends StatefulWidget {
  const PantallaAjustes(this.almacen, {super.key});

  final AlmacenConfig almacen;

  @override
  State<PantallaAjustes> createState() => _PantallaAjustesState();
}

class _PantallaAjustesState extends State<PantallaAjustes> {
  final _formulario = GlobalKey<FormState>();
  final Map<String, TextEditingController> _campos = {
    for (final k in [...rangos.keys, ...rangosUmbrales.keys]) k: TextEditingController(),
  };
  late bool _frontal, _sonido;
  late Resolucion _resolucion;
  Calibracion? _calibracion;

  @override
  void initState() {
    super.initState();
    _calibracion = widget.almacen.cargarCalibracion();
    _mostrar(widget.almacen.cargar());
  }

  @override
  void dispose() {
    for (final c in _campos.values) {
      c.dispose();
    }
    super.dispose();
  }

  void _mostrar(Configuracion cfg) {
    _frontal = cfg.camaraFrontal;
    _sonido = cfg.sonido;
    _resolucion = cfg.resolucion;
    final valores = {...cfg.toJson(), ...cfg.umbrales.toJson()};
    for (final e in _campos.entries) {
      e.value.text = '${valores[e.key]}';
    }
  }

  static double? _numero(String? texto) => double.tryParse((texto ?? '').trim().replaceAll(',', '.'));

  void _guardar() {
    if (!_formulario.currentState!.validate()) {
      _decir('Revise los valores marcados.');
      return;
    }
    num valor(String k) {
      final v = _numero(_campos[k]!.text)!;
      return rangos[k]?.entero ?? false ? v.toInt() : v;
    }

    widget.almacen.guardar(Configuracion.fromJson({
      'camara_frontal': _frontal,
      'resolucion': _resolucion.clave,
      'sonido': _sonido,
      for (final k in rangos.keys) k: valor(k),
      'umbrales': {for (final k in rangosUmbrales.keys) k: valor(k)},
    }));
    Navigator.of(context).pop();
  }

  void _decir(String texto) => ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(texto)));

  Widget _campo(String clave, Rango r) => Padding(
        padding: const EdgeInsets.only(bottom: 12),
        child: TextFormField(
          controller: _campos[clave],
          keyboardType: TextInputType.numberWithOptions(decimal: !r.entero),
          autovalidateMode: AutovalidateMode.onUserInteraction,
          decoration: InputDecoration(labelText: _etiquetas[clave], border: const OutlineInputBorder()),
          validator: (texto) => r.admite(_numero(texto))
              ? null
              : '${r.entero ? 'Entero' : 'Número'} entre ${_corto(r.min)} y ${_corto(r.max)}',
        ),
      );

  static String _corto(double v) => v == v.roundToDouble() ? '${v.toInt()}' : '$v';

  @override
  Widget build(BuildContext context) {
    final titulo = Theme.of(context).textTheme.titleMedium;
    Widget encabezado(String t) =>
        Padding(padding: const EdgeInsets.only(top: 12, bottom: 12), child: Text(t, style: titulo));
    final cal = _calibracion;
    return Scaffold(
      appBar: AppBar(
        title: const Text('Ajustes'),
        actions: [TextButton(onPressed: _guardar, child: const Text('Guardar'))],
      ),
      body: SafeArea(
        // Sin lista perezosa: todos los campos deben existir para validarse.
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(16),
          child: Form(
            key: _formulario,
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                encabezado('Cámara y avisos'),
                SwitchListTile(
                  contentPadding: EdgeInsets.zero,
                  title: const Text('Cámara frontal por defecto'),
                  value: _frontal,
                  onChanged: (v) => setState(() => _frontal = v),
                ),
                SwitchListTile(
                  contentPadding: EdgeInsets.zero,
                  title: const Text('Avisos sonoros'),
                  value: _sonido,
                  onChanged: (v) => setState(() => _sonido = v),
                ),
                const Text('Resolución pedida a la cámara'),
                const SizedBox(height: 8),
                SegmentedButton<Resolucion>(
                  segments: [for (final r in Resolucion.values) ButtonSegment(value: r, label: Text(r.etiqueta))],
                  selected: {_resolucion},
                  onSelectionChanged: (s) => setState(() => _resolucion = s.first),
                ),
                encabezado('Medición'),
                for (final e in rangos.entries) _campo(e.key, e.value),
                encabezado('Umbrales'),
                for (final e in rangosUmbrales.entries) _campo(e.key, e.value),
                encabezado('Calibración guardada'),
                Text(cal == null
                    ? 'No hay calibración. Use "Calibrar" durante una sesión.'
                    : 'Horizontal ${cal.umbrales.horizontalMm.toStringAsFixed(2)} mm, vertical '
                        '${cal.umbrales.verticalMm.toStringAsFixed(2)} mm, refijación '
                        '${cal.umbrales.refijacionMm.toStringAsFixed(2)} mm.\n'
                        'Mientras se use, sustituye a los umbrales de arriba.'),
                if (cal != null)
                  TextButton.icon(
                    onPressed: () {
                      widget.almacen.borrarCalibracion();
                      setState(() => _calibracion = null);
                    },
                    icon: const Icon(Icons.delete_outline),
                    label: const Text('Borrar calibración'),
                  ),
                const SizedBox(height: 16),
                OutlinedButton(
                  onPressed: () {
                    setState(() => _mostrar(const Configuracion()));
                    _decir('Valores por defecto cargados; pulse Guardar para aplicarlos.');
                  },
                  child: const Text('Restablecer valores por defecto'),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
