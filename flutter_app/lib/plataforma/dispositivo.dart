/// Funciones nativas mínimas (ver MainActivity.kt).
library;

import 'package:flutter/services.dart';

abstract final class Dispositivo {
  static const _canal = MethodChannel('strabismus/dispositivo');

  static Future<void> _llamar(String metodo, bool valor) async {
    try {
      await _canal.invokeMethod<void>(metodo, valor);
    } on PlatformException {
      // un aviso sonoro o de pantalla que falla nunca debe detener la sesión
    } on MissingPluginException {
      // pruebas o plataforma sin implementación nativa
    }
  }

  /// Aviso sonoro discreto y no bloqueante.
  static Future<void> sonar({bool suave = false}) => _llamar('sonar', suave);

  static Future<void> mantenerPantalla(bool activa) => _llamar('mantenerPantalla', activa);

  static Future<void> atenuar(bool atenuada) => _llamar('atenuar', atenuada);
}
