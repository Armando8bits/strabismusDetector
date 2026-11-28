/// Cámara + MediaPipe FaceMesh. Es la única parte que depende del hardware.
library;

import 'dart:async';

import 'package:camera/camera.dart';
import 'package:flutter/services.dart';
import 'package:mediapipe_face_mesh/mediapipe_face_mesh.dart';

import '../core/analisis.dart';
import '../core/config.dart';

class FrameAnalizado {
  const FrameAnalizado(this.imagen, this.rotacion, this.landmarks);

  final FaceMeshNv21Image imagen; // buffer de la cámara, tal cual llegó
  final int rotacion; // giro horario que lo deja derecho
  final List<Punto>? landmarks; // normalizados, imagen derecha y SIN espejo

  bool get _girada => rotacion == 90 || rotacion == 270;
  int get ancho => _girada ? imagen.height : imagen.width;
  int get alto => _girada ? imagen.width : imagen.height;
}

/// Se ejecuta dentro del isolate de inferencia.
Future<FaceMeshInferencePipeline> _crearPipeline(Object? _) async => FaceMeshInferencePipeline(
      detector: await FaceDetectorProcessor.create(),
      // El mismo modelo de 478 puntos que usa la versión Python (refine_landmarks=True).
      mesh: await FaceMeshProcessor.create(model: FaceMeshModel.attention),
      // Sin suavizado: retrasaría la refijación que mide el cover test.
      landmarkSmoothing: null,
    );

FaceMeshNv21Image? _aNv21(CameraImage img) {
  if (img.width.isOdd || img.height.isOdd) return null;
  FaceMeshImagePlane plano(Plane p) =>
      FaceMeshImagePlane(bytes: p.bytes, bytesPerRow: p.bytesPerRow, bytesPerPixel: p.bytesPerPixel);
  final p = img.planes;
  return switch (p.length) {
    1 => FaceMeshNv21Image.tryFromSinglePlane(
        bytes: p[0].bytes, width: img.width, height: img.height, bytesPerRow: p[0].bytesPerRow),
    2 => FaceMeshNv21Image.tryFromYAndInterleavedVuPlanes(
        width: img.width, height: img.height, yPlane: plano(p[0]), vuPlane: plano(p[1])),
    >= 3 => FaceMeshNv21Image.tryFromYuv420Planes(
        width: img.width, height: img.height, yPlane: plano(p[0]), uPlane: plano(p[1]), vPlane: plano(p[2])),
    _ => null,
  };
}

class DetectorFacial {
  CameraController? control;
  FaceMeshIsolatePipeline? _pipeline;
  Future<void>? _enCurso;
  bool _activo = false;

  bool frontal = true;

  Future<void> abrir({
    required bool preferirFrontal,
    required Resolucion resolucion,
    required void Function(FrameAnalizado frame) alFrame,
    required void Function(Object error) alError,
  }) async {
    final camaras = await availableCameras();
    if (camaras.isEmpty) throw CameraException('SinCamara', 'El dispositivo no tiene cámara.');
    final direccion = preferirFrontal ? CameraLensDirection.front : CameraLensDirection.back;
    final camara = camaras.firstWhere((c) => c.lensDirection == direccion, orElse: () => camaras.first);
    frontal = camara.lensDirection == CameraLensDirection.front;

    final c = CameraController(
      camara,
      switch (resolucion) {
        Resolucion.media => ResolutionPreset.medium,
        Resolucion.alta => ResolutionPreset.high,
        Resolucion.muyAlta => ResolutionPreset.veryHigh,
      },
      enableAudio: false,
      imageFormatGroup: ImageFormatGroup.nv21,
    );
    try {
      await c.initialize();
      // La interfaz está fija en vertical: la imagen derecha depende solo del sensor.
      await c.lockCaptureOrientation(DeviceOrientation.portraitUp);
      _pipeline = await FaceMeshIsolatePipeline.spawn<Object?>(_crearPipeline, null);
      control = c;
      _activo = true;
      final rotacion = camara.sensorOrientation;
      await c.startImageStream((img) {
        // Si la inferencia sigue ocupada, este frame se descarta.
        if (!_activo || _enCurso != null) return;
        final nv21 = _aNv21(img);
        if (nv21 == null) return;
        _enCurso = _analizar(nv21, rotacion, alFrame, alError).whenComplete(() => _enCurso = null);
      });
    } catch (_) {
      control = c;
      await cerrar();
      rethrow;
    }
  }

  Future<void> _analizar(FaceMeshNv21Image imagen, int rotacion, void Function(FrameAnalizado) alFrame,
      void Function(Object) alError) async {
    try {
      final r = await _pipeline!.process(imagen, rotationDegrees: rotacion);
      if (!_activo) return;
      final malla = r.meshResult;
      alFrame(FrameAnalizado(
        imagen,
        rotacion,
        malla == null ? null : [for (final p in malla.landmarks) (x: p.x, y: p.y)],
      ));
    } catch (e) {
      if (_activo) alError(e);
    }
  }

  /// Libera la cámara y el isolate. Se puede llamar varias veces.
  Future<void> cerrar() async {
    _activo = false;
    final c = control, pipeline = _pipeline;
    control = null;
    _pipeline = null;
    try {
      if (c != null && c.value.isInitialized && c.value.isStreamingImages) await c.stopImageStream();
      // una inferencia atascada no debe impedir liberar la cámara
      await _enCurso?.timeout(const Duration(seconds: 2), onTimeout: () {});
    } finally {
      _enCurso = null;
      await pipeline?.close();
      await c?.dispose();
    }
  }
}
