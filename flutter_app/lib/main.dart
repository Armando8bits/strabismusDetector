/// Detector de estrabismo (prototipo de cribado / apoyo a profesionales).
///
/// No es un dispositivo médico: el resultado es una ayuda previa a la revisión.
library;

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:path_provider/path_provider.dart';

import 'core/config.dart';
import 'ui/inicio.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await SystemChrome.setPreferredOrientations([DeviceOrientation.portraitUp]);
  // Carpeta privada de la app: las fotos de pacientes no van a la galería.
  final base = await getApplicationDocumentsDirectory();
  runApp(DetectorApp(AlmacenConfig(base, aviso: debugPrint)));
}

class DetectorApp extends StatelessWidget {
  const DetectorApp(this.almacen, {super.key});

  final AlmacenConfig almacen;

  @override
  Widget build(BuildContext context) {
    ThemeData tema(Brightness brillo) => ThemeData(
          colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xFF1F4E9C), brightness: brillo),
        );
    return MaterialApp(
      title: 'Detector de Estrabismo',
      debugShowCheckedModeBanner: false,
      theme: tema(Brightness.light),
      darkTheme: tema(Brightness.dark),
      home: PantallaInicio(almacen),
    );
  }
}
