/// Contadores de la sesión: calidad de la señal, desviaciones y pérdidas de vista.
library;

import 'analisis.dart';

const Set<String> motivosSinVista = {'sin cara', 'cabeza girada', 'cara no válida'};

typedef Dato = ({double t, double vergencia, double disparidad});
typedef Marca = ({double t, String origen});
typedef Incidencia = ({double inicio, double fin, String motivo});

class Estadisticas {
  Estadisticas([this.umbralVista = 3.0, this.alRegistrar]);

  final double umbralVista;
  final void Function(String)? alRegistrar;

  double? tIni;
  double tUltimo = 0.0;
  int frames = 0, conCara = 0, validos = 0, evaluados = 0, tropia = 0;
  final List<double> devs = []; // |vergencia| de los frames con desviación
  final Map<String, int> descartes = {};
  final List<Dato> serie = []; // monitor en vivo (NaN = sin dato)
  final List<Marca> marcas = []; // capturas guardadas
  final List<Incidencia> incidencias = [];

  double? _iniVista;
  String _motivoVista = '';
  bool _alerta = false;
  bool _alertado = false;

  void frame(double t, Muestra? muestra, String motivo,
      [Hallazgo? hVivo, Resumen? resVivo, bool enSerie = true]) {
    tIni ??= t;
    tUltimo = t;
    frames++;
    if (motivo != 'sin cara') conCara++;
    if (muestra != null) {
      validos++;
    } else if (motivo.isNotEmpty) {
      descartes[motivo] = (descartes[motivo] ?? 0) + 1;
    }

    if (hVivo != null && (hVivo.tipo == TipoHallazgo.tropia || hVivo.tipo == TipoHallazgo.ninguna)) {
      evaluados++;
      if (hVivo.tipo == TipoHallazgo.tropia) {
        tropia++;
        devs.add(hVivo.vergenciaMm?.abs() ?? 0.0);
      }
    }
    if (resVivo?.vergencia != null || enSerie) {
      serie.add((
        t: t,
        vergencia: resVivo?.vergencia ?? double.nan,
        disparidad: resVivo?.disparidadVertical ?? double.nan,
      ));
    }

    _vista(t, muestra == null && motivosSinVista.contains(motivo), motivo);
  }

  void _vista(double t, bool perdida, String motivo) {
    if (perdida) {
      if (_iniVista == null) {
        _iniVista = t;
        _motivoVista = motivo;
        _alertado = false;
      } else if (t - _iniVista! >= umbralVista && !_alertado) {
        _alertado = _alerta = true;
        alRegistrar?.call('Aviso: no se ve la cara hace ${umbralVista.toStringAsFixed(0)} s ($motivo).');
      }
    } else if (_iniVista != null) {
      _cerrarVista(t);
    }
  }

  void _cerrarVista(double t) {
    if (t - _iniVista! >= umbralVista) {
      incidencias.add((inicio: _iniVista!, fin: t, motivo: _motivoVista));
    }
    _iniVista = null;
  }

  /// true una sola vez cuando se cruza el límite de "sin vista" (para sonar).
  bool consumirAlerta() {
    final a = _alerta;
    _alerta = false;
    return a;
  }

  /// Segundos que lleva la pérdida de vista actual, si supera el límite; si no, 0.
  double segundosSinVistaActual(double t) {
    final ini = _iniVista;
    if (ini == null || t - ini < umbralVista) return 0.0;
    return t - ini;
  }

  void cerrar(double t) {
    if (_iniVista != null) _cerrarVista(t);
  }

  /// Hueco en la captura: cierra la pérdida de vista y corta la línea de la gráfica.
  void interrumpir(double t) {
    cerrar(t);
    if (serie.isNotEmpty) serie.add((t: t, vergencia: double.nan, disparidad: double.nan));
  }

  double get duracion => tIni == null ? 0.0 : tUltimo - tIni!;
}
