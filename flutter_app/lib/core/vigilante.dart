/// Detecta que la cámara dejó de entregar frames sin dar ningún error.
library;

enum Accion { nada, reiniciar, rendirse }

class Vigilante {
  Vigilante({this.limiteS = 6.0, this.maxReinicios = 3});

  final double limiteS; // segundos sin frames antes de actuar
  final int maxReinicios; // reinicios seguidos sin recibir ningún frame

  double? _ultimo; // null mientras la cámara no está abierta
  int reinicios = 0;

  /// La cámara quedó abierta: empieza a contar.
  void abierta(double t) => _ultimo = t;

  void cerrada() => _ultimo = null;

  void frame(double t) {
    _ultimo = t;
    reinicios = 0;
  }

  /// Se llama periódicamente. Tras pedir una acción deja de contar hasta que la
  /// cámara vuelva a abrirse.
  Accion revisar(double t) {
    final ultimo = _ultimo;
    if (ultimo == null || t - ultimo < limiteS) return Accion.nada;
    _ultimo = null;
    if (reinicios >= maxReinicios) {
      reinicios = 0; // "Reintentar" empieza de cero
      return Accion.rendirse;
    }
    reinicios++;
    return Accion.reiniciar;
  }
}
