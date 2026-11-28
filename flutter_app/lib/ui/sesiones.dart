import 'dart:io';

import 'package:flutter/material.dart';
import 'package:path/path.dart' as p;

import '../core/config.dart';
import 'detalle.dart';

class PantallaSesiones extends StatefulWidget {
  const PantallaSesiones(this.almacen, {super.key});

  final AlmacenConfig almacen;

  @override
  State<PantallaSesiones> createState() => _PantallaSesionesState();
}

class _PantallaSesionesState extends State<PantallaSesiones> {
  late List<Directory> _sesiones;

  @override
  void initState() {
    super.initState();
    _listar();
  }

  void _listar() {
    final base = widget.almacen.carpetaResultados;
    _sesiones = base.existsSync() ? base.listSync().whereType<Directory>().toList() : [];
    // el nombre empieza por la fecha: orden descendente = más reciente primero
    _sesiones.sort((a, b) => p.basename(b.path).compareTo(p.basename(a.path)));
  }

  Future<void> _borrar(Directory sesion) async {
    final borrar = await showDialog<bool>(
      context: context,
      builder: (c) => AlertDialog(
        title: const Text('Borrar sesión'),
        content: Text('Se borrarán las imágenes y el informe de\n${p.basename(sesion.path)}.\n'
            'No se puede deshacer.'),
        actions: [
          TextButton(onPressed: () => Navigator.pop(c, false), child: const Text('Cancelar')),
          FilledButton(onPressed: () => Navigator.pop(c, true), child: const Text('Borrar')),
        ],
      ),
    );
    if (borrar != true || !mounted) return;
    try {
      sesion.deleteSync(recursive: true);
    } on FileSystemException catch (e) {
      ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('No se pudo borrar: $e')));
    }
    setState(_listar);
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Sesiones guardadas')),
      body: SafeArea(
        child: _sesiones.isEmpty
            ? const Center(child: Text('Todavía no hay sesiones.'))
            : ListView.builder(
                itemCount: _sesiones.length,
                itemBuilder: (context, i) {
                  final s = _sesiones[i];
                  final imagenes = s.listSync().where((f) => f.path.endsWith('_marcada.png')).length;
                  return ListTile(
                    leading: const Icon(Icons.folder),
                    title: Text(p.basename(s.path).replaceFirst('estrabismo_', '')),
                    subtitle: Text('$imagenes captura(s)'),
                    trailing: IconButton(
                        icon: const Icon(Icons.delete_outline), tooltip: 'Borrar', onPressed: () => _borrar(s)),
                    onTap: () => Navigator.of(context)
                        .push(MaterialPageRoute(builder: (_) => PantallaDetalle(s))),
                  );
                },
              ),
      ),
    );
  }
}
