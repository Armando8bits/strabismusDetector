/// Pantalla de sesión: cámara, monitor en vivo, pruebas y capturas.
library;

import 'dart:async';
import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';

import '../camara/detector.dart';
import '../camara/imagen.dart';
import '../core/analisis.dart';
import '../core/config.dart';
import '../core/informe.dart';
import '../core/sesion.dart';
import '../core/vigilante.dart';
import '../dibujo/captura.dart';
import '../dibujo/grafica.dart';
import '../plataforma/dispositivo.dart';
import 'detalle.dart';
import 'paneles.dart';

class PantallaMonitor extends StatefulWidget {
  const PantallaMonitor({
    super.key,
    required this.almacen,
    required this.cfg,
    required this.paciente,
    this.calibracion,
  });

  final AlmacenConfig almacen;
  final Configuracion cfg;
  final String paciente;
  final Calibracion? calibracion;

  @override
  State<PantallaMonitor> createState() => _PantallaMonitorState();
}

class _PantallaMonitorState extends State<PantallaMonitor> with WidgetsBindingObserver {
  final _detector = DetectorFacial();
  final _reloj = Stopwatch()..start();
  final _vigilante = Vigilante();
  late final Timer _revision;
  late final Sesion _ses;
  Registro? _registro; // se crea cuando la cámara abre: un fallo no deja carpetas vacías

  List<Punto>? _iris; // landmarks ya orientados como se muestran
  String _motivo = '';
  String? _error;
  bool _abriendo = false;
  bool _pausada = false;
  bool _terminando = false;
  bool _vigilancia = false;

  /// Abrir y cerrar la cámara nunca se solapan.
  Future<void> _cola = Future.value();

  double get _t => _reloj.elapsedMicroseconds / 1e6;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    final cal = widget.calibracion;
    _ses = Sesion(
      cfg: widget.cfg,
      umbrales: cal?.umbrales,
      calibrado: cal != null,
      alRegistrar: debugPrint,
    );
    _ses.alCalibrar = (u, ruido) {
      widget.almacen.guardarCalibracion(u, ruido); // para próximas sesiones
      final carpeta = _registro?.carpeta; // copia en la sesión
      if (carpeta != null) {
        widget.almacen.guardarCalibracion(u, ruido, File('${carpeta.path}/calibracion.json'));
      }
    };
    Dispositivo.mantenerPantalla(true);
    _revision = Timer.periodic(const Duration(seconds: 1), (_) => _revisarCamara());
    _abrirCamara();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _revision.cancel();
    Dispositivo.mantenerPantalla(false);
    Dispositivo.atenuar(false);
    _encolar(_detector.cerrar);
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    // `inactive` no cuenta: también ocurre al mostrar el diálogo de permisos.
    if (state == AppLifecycleState.paused && !_pausada && !_terminando) {
      _pausada = true;
      _ses.interrumpir(_t);
      _cerrarCamara();
      // Android puede cerrar la app en segundo plano: se deja el informe escrito.
      _registro?.cerrar(_ses, _t, dibujarGrafica);
    } else if (state == AppLifecycleState.resumed && _pausada) {
      _pausada = false;
      _abrirCamara();
    }
  }

  Future<void> _encolar(Future<void> Function() tarea) {
    return _cola = _cola.then((_) => tarea()).catchError((Object e) => debugPrint('Cámara: $e'));
  }

  Future<void> _cerrarCamara() {
    _vigilante.cerrada();
    return _encolar(_detector.cerrar);
  }

  /// La cámara puede dejar de entregar frames sin ningún error: se reinicia sola.
  void _revisarCamara() {
    if (!mounted || _pausada || _terminando) return;
    switch (_vigilante.revisar(_t)) {
      case Accion.nada:
        break;
      case Accion.reiniciar:
        _ses.interrumpir(_t);
        _avisar('La cámara dejó de entregar imágenes; reiniciándola...');
        _cerrarCamara();
        _abrirCamara();
      case Accion.rendirse:
        _ses.interrumpir(_t);
        _error = 'La cámara no entrega imágenes.';
        _cerrarCamara();
        if (widget.cfg.sonido) Dispositivo.sonar();
    }
    setState(() {});
  }

  Future<void> _abrirCamara() {
    setState(() {
      _abriendo = true;
      _error = null;
      _iris = null;
    });
    return _encolar(() async {
      if (!mounted || _pausada || _terminando) return;
      try {
        await _detector.abrir(
          preferirFrontal: widget.cfg.camaraFrontal,
          resolucion: widget.cfg.resolucion,
          alFrame: _alFrame,
          alError: _alError,
        );
        if (_registro == null) {
          _reloj.reset(); // los tiempos del informe se cuentan desde aquí
          _registro = Registro(
            crearCarpetaSesion(widget.almacen.carpetaResultados, widget.paciente),
            paciente: widget.paciente,
            calibrado: widget.calibracion != null,
            aviso: _avisar,
          );
        }
        _vigilante.abierta(_t);
      } on CameraException catch (e) {
        _error = e.code.contains('AccessDenied')
            ? 'Sin permiso para usar la cámara. Concédalo en los ajustes de Android y reintente.'
            : 'No se pudo abrir la cámara: ${e.description ?? e.code}';
      } catch (e) {
        _error = 'No se pudo iniciar la detección: $e';
      }
      if (mounted) setState(() => _abriendo = false);
    });
  }

  void _alError(Object e) {
    debugPrint('Inferencia: $e');
    if (!mounted || _error != null) return;
    setState(() => _error = 'Error de detección: $e');
    _ses.interrumpir(_t);
    _cerrarCamara();
  }

  void _alFrame(FrameAnalizado frame) {
    final registro = _registro;
    if (!mounted || _pausada || _terminando || registro == null) return;
    final t = _t;
    _vigilante.frame(t);
    final lm = frame.landmarks;
    Muestra? muestra;
    var motivo = 'sin cara';
    _ses.montaje = null;
    if (lm != null) {
      // Se mide SIN espejo para que OD/OI correspondan al paciente.
      final m = medir(lm, frame.ancho, frame.alto, t, _ses.umbrales);
      muestra = m.muestra;
      motivo = m.motivo;
      _ses.montaje = chequeoMontaje(lm, frame.ancho, frame.alto, widget.cfg.fovGrados, _ses.umbrales);
    }
    _ses.procesar(muestra, t, motivo);
    _motivo = motivo;
    _iris = lm == null || !_detector.frontal ? lm : [for (final p in lm) (x: 1 - p.x, y: p.y)];

    final origen = _ses.pendiente;
    if (origen != null) {
      _ses.pendiente = null;
      _capturar(registro, frame, origen, t);
    }
    if (widget.cfg.sonido && _ses.est.consumirAlerta()) Dispositivo.sonar();
    setState(() {});
  }

  void _capturar(Registro registro, FrameAnalizado frame, String origen, double t) {
    final img = frame.imagen;
    final espejo = _detector.frontal;
    final rgba = nv21ARgba(
      y: img.yPlane,
      vu: img.vuPlane,
      ancho: img.width,
      alto: img.height,
      pasoY: img.yBytesPerRow,
      pasoVu: img.vuBytesPerRow,
      rotacion: frame.rotacion,
      espejo: espejo,
    );
    final imagenes = componerCaptura(
      rgba,
      _iris,
      TextosCaptura(
        mensaje: _ses.mensaje,
        info: _info(),
        desviacion: _ses.ultimo?.hayDesviacion ?? false,
        avisos: _avisos(t),
        espejo: espejo,
      ),
    );
    registro.guardarCaptura(_ses, origen, imagenes, t);
    if (widget.cfg.sonido) Dispositivo.sonar(suave: origen == Origen.normalizado);
  }

  void _avisar(String texto) {
    debugPrint(texto);
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(texto)));
  }

  String _info() {
    var info = _ses.modo == Modo.vivo ? _ses.estadoVivo() : _ses.modo.etiqueta;
    final distancia = _ses.montaje?.distanciaCm;
    if (distancia != null) info += '   ~${distancia.toStringAsFixed(0)} cm';
    if (_motivo.isNotEmpty) info += '   [$_motivo]';
    return info;
  }

  List<String> _avisos(double t) {
    final montaje = _ses.montaje;
    final sinVista = _ses.est.segundosSinVistaActual(t);
    return [
      if (montaje != null && montaje.avisos.isNotEmpty) 'Montaje: ${montaje.avisos.join(', ')}',
      if (sinVista > 0) 'NO SE VE LA CARA hace ${sinVista.toStringAsFixed(0)} s',
    ];
  }

  void _orden(void Function() accion) => setState(accion);

  void _alternarVigilancia() {
    setState(() => _vigilancia = !_vigilancia);
    Dispositivo.atenuar(_vigilancia);
  }

  Future<void> _terminar() async {
    if (_terminando) return;
    setState(() => _terminando = true);
    Dispositivo.atenuar(false);
    await _cerrarCamara();
    final registro = _registro;
    if (registro != null) {
      try {
        await registro.cerrar(_ses, _ses.est.tUltimo, dibujarGrafica);
      } catch (e) {
        debugPrint('No se pudo generar el informe final: $e'); // nunca debe impedir salir
      }
    }
    if (!mounted) return;
    final navegador = Navigator.of(context);
    if (registro == null) {
      navegador.pop();
    } else {
      navegador.pushReplacement(MaterialPageRoute(builder: (_) => PantallaDetalle(registro.carpeta)));
    }
  }

  @override
  Widget build(BuildContext context) {
    return PopScope(
      canPop: false,
      onPopInvokedWithResult: (salio, _) {
        if (salio) return;
        if (_vigilancia) {
          _alternarVigilancia();
        } else {
          _terminar();
        }
      },
      child: Theme(
        data: ThemeData(
          colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xFF1F4E9C), brightness: Brightness.dark),
        ),
        child: Scaffold(
          backgroundColor: Colors.black,
          body: _vigilancia ? _vistaVigilancia() : SafeArea(child: _vistaNormal()),
        ),
      ),
    );
  }

  Widget _vistaNormal() {
    if (_terminando) {
      return const Center(child: Text('Generando informe...', style: TextStyle(color: Colors.white)));
    }
    final desviacion = _ses.ultimo?.hayDesviacion ?? false;
    final progreso = _ses.progreso(_t);
    return Column(
      children: [
        // barra superior: resultado, estado en vivo y aviso
        Padding(
          padding: const EdgeInsets.fromLTRB(4, 4, 12, 4),
          child: Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              IconButton(onPressed: _terminar, tooltip: 'Terminar sesión', icon: const Icon(Icons.close)),
              Expanded(
                child: CabeceraMonitor(mensaje: _ses.mensaje, info: _info(), desviacion: desviacion),
              ),
              IconButton(
                  onPressed: _alternarVigilancia,
                  tooltip: 'Modo vigilancia (pantalla atenuada)',
                  icon: const Icon(Icons.bedtime_outlined)),
            ],
          ),
        ),
        LinearProgressIndicator(
            value: progreso ?? 0, color: colorMarca, backgroundColor: Colors.transparent),
        Expanded(child: _vistaCamara()),
        PanelBotones(capturas: _registro?.filas.length ?? 0, botones: _botones()),
      ],
    );
  }

  Widget _vistaCamara() {
    final error = _error;
    if (error != null) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Text(error, textAlign: TextAlign.center, style: const TextStyle(color: Colors.white)),
              const SizedBox(height: 16),
              FilledButton(
                  onPressed: () {
                    _cerrarCamara();
                    _abrirCamara();
                  },
                  child: const Text('Reintentar')),
            ],
          ),
        ),
      );
    }
    final control = _detector.control;
    if (_abriendo || control == null || !control.value.isInitialized) {
      return const Center(child: CircularProgressIndicator());
    }
    final lm = _iris;
    final avisos = _avisos(_t);
    // El lado izquierdo/derecho del paciente depende de si la vista está en espejo.
    final (izq, der) = _detector.frontal ? ('OI', 'OD') : ('OD', 'OI');
    const estiloOjo = TextStyle(color: Colors.white, fontWeight: FontWeight.bold, fontSize: 16);
    return Center(
      child: CameraPreview(
        control,
        child: Stack(
          fit: StackFit.expand,
          children: [
            if (lm != null) CustomPaint(painter: _PintorIris(lm)),
            Positioned(
              left: 10,
              right: 10,
              bottom: 8,
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  for (final a in avisos)
                    Text(a,
                        style: const TextStyle(
                            color: colorAviso,
                            fontWeight: FontWeight.bold,
                            shadows: [Shadow(blurRadius: 4)])),
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [Text(izq, style: estiloOjo), Text(der, style: estiloOjo)],
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }

  List<Widget> _botones() {
    final activo = _error == null && !_abriendo;
    Widget boton(String texto, IconData icono, void Function() accion) => FilledButton.tonalIcon(
          onPressed: activo ? () => _orden(accion) : null,
          icon: Icon(icono),
          label: Text(texto),
        );
    Widget cancelar() => OutlinedButton(onPressed: () => _orden(_ses.cancelar), child: const Text('Cancelar'));

    return switch (_ses.modo) {
      Modo.vivo => [
          boton('Medir', Icons.straighten, () => _ses.medirBinocular(_t)),
          boton('Cover test', Icons.visibility_off, _ses.iniciarCover),
          boton('Calibrar', Icons.tune, () => _ses.calibrar(_t)),
          boton('Guardar', Icons.save, () => _ses.guardarManual(_t)),
        ],
      Modo.coverElegir => [
          // en el mismo orden en que se ven en pantalla
          for (final ojo in _detector.frontal ? [Ojo.oi, Ojo.od] : [Ojo.od, Ojo.oi])
            boton('Cubrir ${ojo.etiqueta}', Icons.back_hand, () => _ses.elegirOjo(ojo, _t)),
          cancelar(),
        ],
      Modo.coverEsperaCubrir => [
          boton('Ya cubrí', Icons.check, () => _ses.continuar(_t)),
          cancelar(),
        ],
      Modo.coverEsperaRetiro => [
          boton('Retirada', Icons.visibility, () => _ses.continuar(_t)),
          cancelar(),
        ],
      _ => [cancelar()],
    };
  }

  /// Equivale a `--sin-ventana`: sigue detectando y guardando con la pantalla casi apagada.
  Widget _vistaVigilancia() {
    final sinVista = _ses.est.segundosSinVistaActual(_t);
    return GestureDetector(
      behavior: HitTestBehavior.opaque,
      onTap: _alternarVigilancia,
      child: Center(
        child: Text(
          'Vigilando\n'
          'Capturas guardadas: ${_registro?.filas.length ?? 0}'
          '${_error == null ? '' : '\n$_error'}'
          '${sinVista > 0 ? '\nNo se ve la cara' : ''}\n\n'
          'Toque para volver',
          textAlign: TextAlign.center,
          style: const TextStyle(color: Colors.white38),
        ),
      ),
    );
  }
}

class _PintorIris extends CustomPainter {
  const _PintorIris(this.lm);

  final List<Punto> lm;

  @override
  void paint(Canvas canvas, Size size) => pintarIris(canvas, size, lm, 1);

  @override
  bool shouldRepaint(_PintorIris anterior) => anterior.lm != lm;
}
