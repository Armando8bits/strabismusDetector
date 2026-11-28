package com.armando8bits.strabismus_detector

import android.media.AudioManager
import android.media.ToneGenerator
import android.view.WindowManager
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel

class MainActivity : FlutterActivity() {
    private var tonos: ToneGenerator? = null

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, "strabismus/dispositivo")
            .setMethodCallHandler { llamada, resultado ->
                val valor = llamada.arguments as? Boolean ?: false
                when (llamada.method) {
                    "sonar" -> sonar(valor)
                    "mantenerPantalla" -> mantenerPantalla(valor)
                    "atenuar" -> atenuar(valor)
                    else -> {
                        resultado.notImplemented()
                        return@setMethodCallHandler
                    }
                }
                resultado.success(null)
            }
    }

    private fun sonar(suave: Boolean) {
        try {
            val generador = tonos ?: ToneGenerator(AudioManager.STREAM_NOTIFICATION, 70).also { tonos = it }
            val tono = if (suave) ToneGenerator.TONE_PROP_BEEP else ToneGenerator.TONE_PROP_BEEP2
            generador.startTone(tono)
        } catch (e: RuntimeException) {
            // ToneGenerator puede fallar si el audio no está disponible
        }
    }

    private fun mantenerPantalla(activa: Boolean) {
        if (activa) {
            window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        } else {
            window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        }
    }

    private fun atenuar(atenuada: Boolean) {
        val atributos = window.attributes
        atributos.screenBrightness =
            if (atenuada) 0.01f else WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE
        window.attributes = atributos
    }

    override fun onDestroy() {
        tonos?.release()
        tonos = null
        super.onDestroy()
    }
}
