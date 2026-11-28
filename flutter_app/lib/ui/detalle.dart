/// Informe de una sesión: gráfica, capturas, resumen y exportación en ZIP.
library;

import 'dart:io';

import 'package:archive/archive_io.dart';
import 'package:flutter/material.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';
import 'package:share_plus/share_plus.dart';

import '../core/csv.dart';

/// Filas de un CSV con cabecera, como mapas columna -> valor.
List<Map<String, String>> _tabla(File archivo) {
  if (!archivo.existsSync()) return const [];
  final filas = leerCsv(archivo.readAsStringSync());
  if (filas.isEmpty) return const [];
  return [
    for (final f in filas.skip(1))
      {for (var i = 0; i < filas.first.length; i++) filas.first[i]: i < f.length ? f[i] : ''}
  ];
}

class PantallaDetalle extends StatefulWidget {
  const PantallaDetalle(this.carpeta, {super.key});

  final Directory carpeta;

  @override
  State<PantallaDetalle> createState() => _PantallaDetalleState();
}

class _PantallaDetalleState extends State<PantallaDetalle> {
  late final List<Map<String, String>> _capturas, _resumen, _incidencias;
  late final File _grafica;
  bool _exportando = false;

  Directory get _informe => Directory(p.join(widget.carpeta.path, 'Informe'));
  String get _nombre => p.basename(widget.carpeta.path);

  @override
  void initState() {
    super.initState();
    _capturas = _tabla(File(p.join(_informe.path, 'registro.csv')));
    _resumen = _tabla(File(p.join(_informe.path, 'resumen.csv')));
    _incidencias = _tabla(File(p.join(_informe.path, 'incidencias.csv')));
    _grafica = File(p.join(_informe.path, 'grafica_vergencia.png'));
    imageCache.evict(FileImage(_grafica)); // pudo reescribirse al pasar a segundo plano
  }

  /// Comparte la carpeta completa; solo sale del teléfono si el usuario elige destino.
  Future<void> _compartir() async {
    setState(() => _exportando = true);
    try {
      final temporal = await getTemporaryDirectory();
      final zip = p.join(temporal.path, '$_nombre.zip');
      await ZipFileEncoder().zipDirectory(widget.carpeta, filename: zip);
      await SharePlus.instance.share(ShareParams(files: [XFile(zip)], subject: _nombre));
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('No se pudo exportar: $e')));
      }
    } finally {
      if (mounted) setState(() => _exportando = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final titulo = Theme.of(context).textTheme.titleMedium;
    Widget encabezado(String t) =>
        Padding(padding: const EdgeInsets.fromLTRB(16, 20, 16, 8), child: Text(t, style: titulo));
    return Scaffold(
      appBar: AppBar(
        title: Text(_nombre.replaceFirst('estrabismo_', '')),
        actions: [
          IconButton(
            onPressed: _exportando ? null : _compartir,
            tooltip: 'Exportar (ZIP)',
            icon: const Icon(Icons.share),
          ),
        ],
      ),
      body: SafeArea(
        child: ListView(
          children: [
            if (_exportando) const LinearProgressIndicator(),
            encabezado('Vergencia en el tiempo'),
            if (_grafica.existsSync())
              GestureDetector(
                onTap: () => Navigator.of(context)
                    .push(MaterialPageRoute(builder: (_) => _Visor([_grafica], 'Gráfica'))),
                child: Image.file(_grafica),
              )
            else
              const ListTile(title: Text('Sin gráfica: no hubo mediciones válidas en el monitor en vivo.')),
            encabezado('Capturas (${_capturas.length})'),
            if (_capturas.isEmpty) const ListTile(title: Text('No se guardó ninguna captura.')),
            for (final c in _capturas) _captura(c),
            if (_incidencias.isNotEmpty) ...[
              encabezado('Tramos sin ver la cara'),
              for (final i in _incidencias)
                ListTile(
                  dense: true,
                  title: Text('${i['inicio_s']} s – ${i['fin_s']} s (${i['duracion_s']} s)'),
                  subtitle: Text(i['motivo'] ?? ''),
                ),
            ],
            encabezado('Resumen'),
            if (_resumen.isEmpty) const ListTile(title: Text('Sin resumen (la sesión no se cerró).')),
            for (final r in _resumen)
              Padding(
                padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 2),
                child: Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Expanded(child: Text(r['clave'] ?? '')),
                    const SizedBox(width: 8),
                    Text(r['valor'] ?? '', style: const TextStyle(fontWeight: FontWeight.bold)),
                  ],
                ),
              ),
            const SizedBox(height: 24),
          ],
        ),
      ),
    );
  }

  Widget _captura(Map<String, String> c) {
    // las rutas del CSV son relativas a Informe/
    File? imagen(String columna) {
      final ruta = c[columna] ?? '';
      if (ruta.isEmpty) return null;
      final f = File(p.normalize(p.join(_informe.path, ruta)));
      return f.existsSync() ? f : null;
    }

    final marcada = imagen('imagen_marcada'), limpia = imagen('imagen_limpia');
    final titulo = '#${c['numero']} ${c['hora']} · ${c['tipo']} ${(c['ojo'] ?? '').toUpperCase()}';
    return ListTile(
      isThreeLine: true,
      leading: marcada == null
          ? const Icon(Icons.broken_image)
          : Image.file(marcada, width: 56, height: 72, fit: BoxFit.cover, cacheWidth: 160),
      title: Text(titulo),
      subtitle: Text('${c['origen']}\n${c['descripcion']}', maxLines: 4, overflow: TextOverflow.ellipsis),
      onTap: marcada == null
          ? null
          : () => Navigator.of(context).push(MaterialPageRoute(
              builder: (_) => _Visor([marcada, ?limpia], titulo, detalle: c['descripcion']))),
    );
  }
}

/// Imagen ampliable; con dos archivos alterna entre la marcada y la limpia.
class _Visor extends StatefulWidget {
  const _Visor(this.imagenes, this.titulo, {this.detalle});

  final List<File> imagenes;
  final String titulo;
  final String? detalle;

  @override
  State<_Visor> createState() => _VisorState();
}

class _VisorState extends State<_Visor> {
  int _actual = 0;

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: Text(widget.titulo, style: const TextStyle(fontSize: 15))),
      body: SafeArea(
        child: Column(
          children: [
            Expanded(
              child: InteractiveViewer(
                maxScale: 12,
                child: Center(child: Image.file(widget.imagenes[_actual], gaplessPlayback: true)),
              ),
            ),
            if (widget.detalle != null)
              Padding(padding: const EdgeInsets.all(12), child: Text(widget.detalle!)),
            if (widget.imagenes.length > 1)
              Padding(
                padding: const EdgeInsets.only(bottom: 12),
                child: SegmentedButton<int>(
                  segments: const [
                    ButtonSegment(value: 0, label: Text('Marcada')),
                    ButtonSegment(value: 1, label: Text('Limpia')),
                  ],
                  selected: {_actual},
                  onSelectionChanged: (s) => setState(() => _actual = s.first),
                ),
              ),
          ],
        ),
      ),
    );
  }
}
