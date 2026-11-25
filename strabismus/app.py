"""Detector de estrabismo (prototipo de cribado / apoyo a profesionales).

Teclas:
  q        salir (también cerrando la ventana)
  m        medición binocular de 5 s (detecta tropía manifiesta)
  c        prueba de cobertura guiada (distingue tropía de foria)
  k        calibrar el ruido del montaje (3 s, el sujeto fija la cámara); se guarda en calibracion.json
  s        guardar el estado actual (marcada + limpia en Informe/ + fila en registro.csv)
  ESC      cancelar la prueba en curso

Opciones: --paciente COD  --camara N  --sin-ventana  --sin-calibracion  --config RUTA
No es un dispositivo médico: el resultado es una ayuda previa a la revisión profesional.
"""
import argparse
import datetime
import os
import sys
import time

for _s in (sys.stdout, sys.stderr):  # la consola de Windows (cp1252) no soporta ≈ ni Δ
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

os.environ.setdefault("GLOG_minloglevel", "2")       # silencia INFO/WARNING internos de MediaPipe
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import mediapipe as mp

from . import analisis as A
from . import config
from .informe import Registro, sonar
from .sesion import Sesion

nombreAPP = "Detector de Estrabismo by Armando8bits"
AVISO = "Cribado: no es diagnostico. Confirmar con un profesional."


def ascii_(s):
    """cv2.putText no dibuja acentos/ñ."""
    tabla = str.maketrans("áéíóúñÁÉÍÓÚÑ°Δ≈", "aeiounAEIOUNo?~")
    return s.translate(tabla)


def dibujar(frame, lm, ses, t, motivo):
    h, w = frame.shape[:2]
    if lm is not None:
        for o in (A.OD, A.OI):
            for idx in (o["iris"],) + tuple(o["anillo"]):
                x, y = int(lm[idx][0] * w), int(lm[idx][1] * h)
                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)
    cv2.rectangle(frame, (0, 0), (w, 70), (0, 0, 0), -1)
    color = (0, 0, 255) if (ses.ultimo and ses.ultimo.hay_desviacion) else (255, 255, 255)
    cv2.putText(frame, ascii_(ses.mensaje)[:110], (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
    info = ses.estado_vivo() if ses.modo == "vivo" else ses.modo
    if ses.montaje and ses.montaje.distancia_cm:
        info += f"   ~{ses.montaje.distancia_cm:.0f} cm"
    if motivo:
        info += f"   [{motivo}]"
    cv2.putText(frame, ascii_(info), (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 0), 1)
    cv2.putText(frame, AVISO, (10, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1)
    acc = ses.acc[1] if isinstance(ses.acc, tuple) else ses.acc
    if acc is not None:
        cv2.rectangle(frame, (10, 74), (10 + int(300 * acc.progreso(t)), 82), (0, 255, 0), -1)
    # avisos de montaje y de pérdida de vista
    avisos = []
    if ses.montaje and ses.montaje.avisos:
        avisos.append("Montaje: " + ", ".join(ses.montaje.avisos))
    sin_vista = ses.est.segundos_sin_vista_actual(t)
    if sin_vista:
        avisos.append(f"NO SE VE LA CARA hace {sin_vista:.0f} s")
    for i, texto in enumerate(avisos):
        cv2.putText(frame, ascii_(texto), (10, h - 40 - 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2)
    # etiquetas de ojos (vista espejo: OD del paciente queda a la derecha de la pantalla)
    cv2.putText(frame, "OI", (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, "OD", (w - 50, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def crear_carpeta(base, paciente=""):
    """Una carpeta por ejecución (un paciente/sesión), para no mezclar resultados."""
    nombre = "estrabismo_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    if paciente:
        nombre += "_" + "".join(c if c.isalnum() or c in "-_" else "_" for c in paciente)
    carpeta, n = os.path.join(base, nombre), 1
    while os.path.exists(carpeta):          # dos arranques en el mismo segundo
        n += 1
        carpeta = os.path.join(base, f"{nombre}_{n}")
    os.makedirs(carpeta)
    return carpeta


def main(args):
    cfg = config.cargar(args.config) if args.config else config.cargar()
    camara = cfg["camara"] if args.camara is None else args.camara

    cap = cv2.VideoCapture(camara)
    if not cap.isOpened():
        print(f"No se pudo abrir la cámara {camara}. Pruebe con --camara N.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["resolucion"][0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["resolucion"][1])
    print(f"Resolución de la cámara {camara}: "
          f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    face_mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)

    umbrales, calibrado = config.umbrales_de(cfg), False
    if not args.sin_calibracion:
        guardada = config.cargar_calibracion()
        if guardada:
            umbrales, calibrado = guardada, True
            print(f"Calibración cargada: horizontal {umbrales.horizontal_mm:.2f} mm, "
                  f"vertical {umbrales.vertical_mm:.2f} mm (pulse k para repetirla).")
        else:
            print("Sin calibración guardada: se usan los umbrales por defecto (pulse k para calibrar).")

    carpeta = crear_carpeta(config.carpeta_resultados(cfg), args.paciente)
    print(f"Carpeta de esta sesión: {carpeta}")
    reg = Registro(carpeta, cfg, args.paciente, calibrado)
    ses = Sesion(cfg, umbrales, calibrado)

    def al_calibrar(u, ruido):
        config.guardar_calibracion(u, ruido)                                  # para próximas sesiones
        config.guardar_calibracion(u, ruido, os.path.join(carpeta, "calibracion.json"))  # copia en la sesión
    ses.al_calibrar = al_calibrar

    if not args.sin_ventana:
        cv2.namedWindow(nombreAPP, cv2.WINDOW_NORMAL)
    else:
        print("Modo sin ventana: vigilando y guardando desviaciones. Ctrl+C para salir.")

    t0 = time.monotonic()
    t = 0.0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            t = time.monotonic() - t0
            h, w = frame.shape[:2]
            # Se procesa SIN espejo para que OD/OI correspondan al paciente; solo se muestra en espejo.
            res = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            lm, muestra, motivo = None, None, "sin cara"
            ses.montaje = None
            if res.multi_face_landmarks:
                lm = [(p.x, p.y) for p in res.multi_face_landmarks[0].landmark]
                muestra, motivo = A.medir(lm, w, h, t, ses.umbrales)
                ses.montaje = A.chequeo_montaje(lm, w, h, cfg["fov_horizontal_grados"], ses.umbrales)
            ses.procesar(muestra, t, motivo)

            vista = cv2.flip(frame, 1)
            limpia = vista.copy()
            if lm is not None:
                lm = [(1 - x, y) for x, y in lm]  # espejar coordenadas para dibujar
            dibujar(vista, lm, ses, t, motivo)

            if ses.pendiente:
                origen, ses.pendiente = ses.pendiente, None
                reg.guardar_captura(vista, limpia, ses, origen, t)
                if cfg["sonido"]:
                    sonar(suave=(origen == "automatico_normalizado"))
            if cfg["sonido"] and ses.est.consumir_alerta():
                sonar()
            if args.sin_ventana:
                continue
            cv2.imshow(nombreAPP, vista)

            # 'q' o la X de la ventana terminan el programa (minimizar no: sigue "visible").
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q") or cv2.getWindowProperty(nombreAPP, cv2.WND_PROP_VISIBLE) < 1:
                break
            if k != 255:
                ses.tecla(k, t)
    finally:
        face_mesh.close()
        cap.release()
        cv2.destroyAllWindows()
        try:
            reg.cerrar(ses, t)
        except Exception as e:  # el informe final nunca debe impedir salir
            print(f"No se pudo generar el informe final: {e}")


def leer_args(argv=None):
    p = argparse.ArgumentParser(description="Detector de estrabismo (cribado).")
    p.add_argument("--paciente", default="", help="código/nombre corto que se añade al nombre de la carpeta")
    p.add_argument("--camara", type=int, default=None, help="índice de la cámara (por defecto, el de config.json)")
    p.add_argument("--sin-ventana", action="store_true", help="vigila y guarda sin abrir ventana (Ctrl+C para salir)")
    p.add_argument("--sin-calibracion", action="store_true", help="ignora calibracion.json y usa umbrales de config")
    p.add_argument("--config", default=None, help="ruta de un config.json alternativo")
    return p.parse_args(argv)


def ejecutar(argv=None):
    try:
        main(leer_args(argv))
    except KeyboardInterrupt:
        pass
