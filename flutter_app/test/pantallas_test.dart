// Recorrido básico de las pantallas que no usan la cámara.
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:strabismus_detector/core/config.dart';
import 'package:strabismus_detector/core/informe.dart';
import 'package:strabismus_detector/core/sesion.dart';
import 'package:strabismus_detector/main.dart';
import 'package:strabismus_detector/ui/detalle.dart';
import 'package:strabismus_detector/ui/paneles.dart';

void main() {
  late Directory tmp;
  late AlmacenConfig almacen;
  setUp(() {
    tmp = Directory.systemTemp.createTempSync('estrabismo_ui');
    almacen = AlmacenConfig(tmp);
  });
  tearDown(() => tmp.deleteSync(recursive: true));

  void pantallaDeTelefono(WidgetTester tester) {
    tester.view
      ..physicalSize = const Size(1080, 2400)
      ..devicePixelRatio = 2.625;
    addTearDown(tester.view.reset);
  }

  testWidgets('inicio: aviso de cribado y sin calibración', (tester) async {
    pantallaDeTelefono(tester);
    await tester.pumpWidget(DetectorApp(almacen));
    expect(find.textContaining('no es un dispositivo médico'), findsOneWidget);
    expect(find.textContaining('Sin calibración'), findsOneWidget);
    expect(find.text('Iniciar sesión'), findsOneWidget);
  });

  testWidgets('ajustes: no guarda valores fuera de rango y sí los válidos', (tester) async {
    pantallaDeTelefono(tester);
    await tester.pumpWidget(DetectorApp(almacen));
    await tester.ensureVisible(find.text('Ajustes'));
    await tester.tap(find.text('Ajustes'));
    await tester.pumpAndSettle();

    final persistencia = find.widgetWithText(TextFormField, 'Frames seguidos para marcar un evento');
    await tester.ensureVisible(persistencia);
    await tester.enterText(persistencia, '0');
    await tester.tap(find.text('Guardar'));
    await tester.pumpAndSettle();
    expect(find.textContaining('Entero entre 1 y 600'), findsOneWidget);
    expect(almacen.archivoConfig.existsSync(), isFalse);

    await tester.enterText(persistencia, '30');
    final umbral = find.widgetWithText(TextFormField, 'Umbral horizontal (mm)');
    await tester.ensureVisible(umbral);
    await tester.enterText(umbral, '1,5'); // coma decimal del teclado en español
    await tester.tap(find.text('Guardar'));
    await tester.pumpAndSettle();
    expect(almacen.cargar().framesPersistencia, 30);
    expect(almacen.cargar().umbrales.horizontalMm, 1.5);
    expect(find.text('Iniciar sesión'), findsOneWidget);
  });

  testWidgets('sesiones: vacío', (tester) async {
    pantallaDeTelefono(tester);
    await tester.pumpWidget(DetectorApp(almacen));
    await tester.ensureVisible(find.text('Sesiones guardadas'));
    await tester.tap(find.text('Sesiones guardadas'));
    await tester.pumpAndSettle();
    expect(find.text('Todavía no hay sesiones.'), findsOneWidget);
  });

  testWidgets('monitor: la zona de la cámara no se mueve al cambiar textos o botones', (tester) async {
    pantallaDeTelefono(tester);
    const hueco = Key('camara');
    Future<Rect> medir(String mensaje, String info, int botones, [double escala = 1]) async {
      await tester.pumpWidget(MaterialApp(
        home: MediaQuery(
          data: MediaQueryData(textScaler: TextScaler.linear(escala)),
          child: Scaffold(
            body: Column(children: [
              CabeceraMonitor(mensaje: mensaje, info: info),
              const Expanded(child: SizedBox(key: hueco)),
              PanelBotones(capturas: 3, botones: [
                for (var i = 0; i < botones; i++)
                  FilledButton.tonalIcon(
                      onPressed: () {}, icon: const Icon(Icons.save), label: Text('Cover test $i')),
              ]),
            ]),
          ),
        ),
      ));
      expect(tester.takeException(), isNull);
      return tester.getRect(find.byKey(hueco));
    }

    for (final escala in [1.0, 1.6]) {
      final base = await medir('Listo', 'vergencia: --', 4, escala);
      final largo = 'TROPÍA (manifiesta): exotropía, ojo desviado: OD | ' * 6;
      expect(await medir(largo, 'vergencia -3.4 mm   ~32 cm   [parpadeo / ojos no visibles] ' * 3, 1, escala),
          base);
      expect(await medir('', '', 0, escala), base);
    }
  });

  testWidgets('detalle: muestra el informe escrito por la sesión', (tester) async {
    pantallaDeTelefono(tester);
    final carpeta = crearCarpetaSesion(almacen.carpetaResultados, 'P01');
    await tester.runAsync(() => Registro(carpeta, paciente: 'P01').cerrar(Sesion(), 0));
    await tester.pumpWidget(MaterialApp(home: PantallaDetalle(carpeta)));
    expect(find.text('No se guardó ninguna captura.'), findsOneWidget);
    await tester.scrollUntilVisible(find.text('paciente'), 200);
    expect(find.text('P01'), findsOneWidget);
  });
}
