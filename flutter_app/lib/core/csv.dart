/// CSV con `;` y BOM UTF-8 (se abre bien en Excel).
library;

import 'dart:convert';
import 'dart:io';

import 'package:path/path.dart' as p;

const String _bom = '﻿';

String _campo(Object? v) {
  final s = '${v ?? ''}';
  if (s.contains(';') || s.contains('"') || s.contains('\n') || s.contains('\r')) {
    return '"${s.replaceAll('"', '""')}"';
  }
  return s;
}

String lineaCsv(Iterable<Object?> valores) => '${valores.map(_campo).join(';')}\r\n';

/// Escribe un CSV completo (sustituye el contenido).
void escribirCsv(File archivo, Iterable<Iterable<Object?>> filas) {
  archivo.writeAsStringSync(_bom + filas.map(lineaCsv).join(), encoding: utf8, flush: true);
}

/// Lee un CSV escrito por esta app. Devuelve las filas, incluida la cabecera.
List<List<String>> leerCsv(String texto) {
  final s = texto.startsWith(_bom) ? texto.substring(1) : texto;
  final filas = <List<String>>[];
  var fila = <String>[];
  final campo = StringBuffer();
  var comillas = false;
  for (var i = 0; i < s.length; i++) {
    final c = s[i];
    if (comillas) {
      if (c != '"') {
        campo.write(c);
      } else if (i + 1 < s.length && s[i + 1] == '"') {
        campo.write('"');
        i++;
      } else {
        comillas = false;
      }
    } else if (c == '"') {
      comillas = true;
    } else if (c == ';') {
      fila.add(campo.toString());
      campo.clear();
    } else if (c == '\n') {
      fila.add(campo.toString());
      campo.clear();
      filas.add(fila);
      fila = <String>[];
    } else if (c != '\r') {
      campo.write(c);
    }
  }
  if (campo.isNotEmpty || fila.isNotEmpty) filas.add(fila..add(campo.toString()));
  return filas;
}

/// Añade filas a un CSV. Si la escritura falla (p. ej. sin espacio) las filas
/// quedan en cola y se reintentan después.
class CsvAppend {
  CsvAppend(this.archivo, this.campos, [this.aviso]);

  final File archivo;
  final List<String> campos;
  final void Function(String)? aviso;
  final List<Map<String, Object?>> cola = [];

  bool agregar(Map<String, Object?> fila) {
    cola.add(fila);
    return volcar();
  }

  bool volcar() {
    if (cola.isEmpty) return true;
    try {
      final nuevo = !archivo.existsSync();
      final texto = StringBuffer();
      if (nuevo) texto.write(_bom + lineaCsv(campos));
      for (final f in cola) {
        texto.write(lineaCsv(campos.map((c) => f[c])));
      }
      archivo.writeAsStringSync(texto.toString(), mode: FileMode.append, encoding: utf8, flush: true);
      cola.clear();
      return true;
    } on FileSystemException {
      aviso?.call('No se pudo escribir ${p.basename(archivo.path)}. '
          'Quedan ${cola.length} fila(s) en cola; se reintentará.');
      return false;
    }
  }
}
