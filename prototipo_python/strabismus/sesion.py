"""Máquina de estados de una sesión (sin cámara ni OpenCV: se puede probar con muestras sintéticas)."""
import collections
import datetime

from . import analisis as A
from . import config
from .informe import Estadisticas

MENSAJE_INICIAL = "m: medir | c: cover test | k: calibrar | s: guardar | q: salir"
CADUCIDAD_S = 1.0   # más tiempo sin medir ambos ojos y las muestras en vivo dejan de valer


class Sesion:
    def __init__(self, cfg=None, umbrales=None, calibrado=False):
        self.cfg = cfg or config.DEFECTO
        self.umbrales = umbrales or config.umbrales_de(self.cfg)
        self.calibrado = calibrado
        self.ventana = int(self.cfg["ventana_vivo"])
        self.persistencia = int(self.cfg["frames_persistencia"])
        self.modo = "vivo"
        self.acc = None
        self.fases = {}
        self.ojo_cubierto = None
        self.mensaje = MENSAJE_INICIAL
        self.ultimo = None                 # último Hallazgo
        self.montaje = None                # último A.Montaje (lo fija quien captura)
        self.vivo = collections.deque(maxlen=self.ventana)   # solo muestras con ambos ojos
        self.t_binocular = None            # instante de la última muestra de self.vivo
        self.racha = 0
        self.racha_normal = 0
        self.evento_activo = False
        self.cierre_pendiente = False      # hubo desviación guardada: falta UN caso "sin desviación"
        self.pendiente = None              # origen de la captura a guardar, o None
        self.al_calibrar = None            # callback(umbrales, ruido_mm)
        self.est = Estadisticas(self.cfg["segundos_sin_vista"])

    # ---------------- entrada de teclas ----------------
    def tecla(self, k, t):
        if k == ord("k") and self.modo == "vivo":
            self.modo, self.acc = "ruido", A.Acumulador(t, self.cfg["duracion_ruido_s"], 0.5)
            self.mensaje = "Calibrando ruido: fije la camara sin mover la cabeza..."
        elif k == ord("m") and self.modo == "vivo":
            self.modo, self.acc = "binocular", A.Acumulador(t, self.cfg["duracion_medicion_s"], 0.7)
            self.mensaje = "Midiendo: mire a la camara, ambos ojos abiertos..."
        elif k == ord("c") and self.modo == "vivo":
            self.modo = "cover_elegir"
            self.mensaje = "Cover test: ojo a cubrir -> [o] OD (derecho del paciente)  [i] OI"
        elif self.modo == "cover_elegir" and k in (ord("o"), ord("i")):
            self.ojo_cubierto = "od" if k == ord("o") else "oi"
            self.modo, self.acc = "cover_basal", A.Acumulador(t, 3.0, 0.7)
            self.mensaje = "Fase 1/3: ambos ojos abiertos, mire un punto fijo..."
        elif self.modo == "cover_espera_cubrir" and k == ord(" "):
            self.modo, self.acc = "cover_cubierto", A.Acumulador(t, 2.5, 0.9)
            self.mensaje = "Fase 2/3: mantenga cubierto..."
        elif self.modo == "cover_espera_retiro" and k == ord(" "):
            self.modo = "cover_recuperacion"
            self.acc = (A.Acumulador(t, 0.6, 0.1), A.Acumulador(t, 1.9, 1.2))
            self.mensaje = "Fase 3/3: sin cubierta, no mueva la mirada..."
        elif k == ord("s") and self.modo == "vivo":  # guarda el estado actual (también "sin desviación")
            self._caducar(t)
            self.ultimo = A.evaluar_binocular(self._resumen_vivo(), self.umbrales)
            self.pendiente = "manual"
        elif k == 27 and self.modo != "vivo":  # ESC cancela
            self._volver_a_vivo()
            self.mensaje = "Cancelado."

    # ---------------- por frame ----------------
    def procesar(self, m, t, motivo=""):
        """m: Muestra o None; motivo: por qué no hay muestra. Avanza la máquina de estados."""
        self._caducar(t)
        nueva = self.modo == "vivo" and m is not None and m.vergencia is not None
        if nueva:
            self.vivo.append(m)
            self.t_binocular = t
        if m is not None and self.modo != "vivo":
            if isinstance(self.acc, tuple):
                for a in self.acc:
                    a.agregar(m)
            elif self.acc is not None:
                self.acc.agregar(m)

        acc = self.acc
        if self.modo == "ruido" and acc.terminado(t):
            r = acc.resumen(15)
            if r is None:
                self.mensaje = "Calibracion fallida: ojos poco visibles. Repita (k)."
            else:
                # base = umbrales de config: la calibración solo los sube, nunca los baja
                self.umbrales = A.calibrar_ruido(r, base=config.umbrales_de(self.cfg))
                self.calibrado = True
                self.mensaje = (f"Ruido {r.ruido_vergencia:.2f} mm -> umbral horizontal "
                                f"{self.umbrales.horizontal_mm:.2f} mm, vertical {self.umbrales.vertical_mm:.2f} mm")
                if self.al_calibrar:
                    self.al_calibrar(self.umbrales, r.ruido_vergencia)
            self._volver_a_vivo()
        elif self.modo == "binocular" and acc.terminado(t):
            self._resultado(A.evaluar_binocular(acc.resumen(), self.umbrales), "medicion_m")
        elif self.modo == "cover_basal" and acc.terminado(t):
            self.fases["basal"] = acc.resumen()
            self.modo, self.acc = "cover_espera_cubrir", None
            self.mensaje = f"Cubra {self.ojo_cubierto.upper()} (con paleta, sin tocar la cara) y pulse ESPACIO"
        elif self.modo == "cover_cubierto" and acc.terminado(t):
            self.fases["durante"] = acc.resumen()
            self.modo, self.acc = "cover_espera_retiro", None
            self.mensaje = "Retire la cubierta y pulse ESPACIO en ese momento"
        elif self.modo == "cover_recuperacion" and acc[1].terminado(t):
            f = self.fases
            r_ini, r_fin = acc[0].resumen(3), acc[1].resumen(5)
            if None in (f.get("basal"), f.get("durante"), r_ini, r_fin):
                self._resultado(A.Hallazgo("insuficiente", ["datos insuficientes en alguna fase; repita (c)"]),
                                "cover_c")
            else:
                self._resultado(A.analizar_cover(self.ojo_cubierto, f["basal"], f["durante"],
                                                 r_ini, r_fin, self.umbrales), "cover_c")

        h, res = self._monitor_vivo(nueva)
        # un frame suelto sin medición (parpadeo) no corta la gráfica; un hueco caducado sí
        en_serie = nueva or self.modo != "vivo" or self.t_binocular is None
        self.est.frame(t, m, motivo, h, res, en_serie)

    def _resultado(self, h, origen):
        self.ultimo = h
        self.mensaje = h.texto()
        print(f"[{datetime.datetime.now():%H:%M:%S}] {h.tipo.upper()}: {h.texto()}")
        self._volver_a_vivo()
        if h.hay_desviacion:
            self.pendiente = origen
            self.cierre_pendiente = True

    def _volver_a_vivo(self):
        """Fin o cancelación de una prueba: se descartan las muestras previas a ella."""
        self.modo, self.acc = "vivo", None
        self._olvidar()
        self.evento_activo = False

    def _olvidar(self):
        self.vivo.clear()
        self.t_binocular = None
        self.racha = self.racha_normal = 0

    def _caducar(self, t):
        """Sin ver ambos ojos durante CADUCIDAD_S, lo medido antes ya no describe el presente.
        El evento activo se mantiene: solo una medición normal lo da por terminado."""
        if self.t_binocular is not None and t - self.t_binocular > CADUCIDAD_S:
            self._olvidar()

    def _resumen_vivo(self):
        n = self.ventana // 2
        return A.resumir(list(self.vivo), minimo=n) if len(self.vivo) >= n else None

    def _monitor_vivo(self, nueva):
        """Detección continua con persistencia (evita falsos positivos por ruido/parpadeo).
        Solo avanza con una medición nueva de ambos ojos: los demás frames ni suman ni reinician.
        Devuelve (Hallazgo, Resumen) del frame, o (None, None) si no se evaluó."""
        if self.modo != "vivo":
            self.racha = self.racha_normal = 0
            return None, None
        if not nueva:
            return None, None
        res = self._resumen_vivo()
        h = A.evaluar_binocular(res, self.umbrales)
        if h.tipo == "tropia":
            self.racha += 1
            self.racha_normal = 0
        else:
            self.racha = 0
            if h.tipo == "ninguna":
                self.evento_activo = False
                self.racha_normal += 1
        # Tras una desviación guardada, se guarda UN caso "sin desviación" cuando se normaliza
        # de forma sostenida; no se guardan más hasta que haya otra desviación (o se pulse 's').
        if self.cierre_pendiente and self.racha_normal >= self.persistencia:
            self.cierre_pendiente = False
            self.ultimo = h
            self.pendiente = "automatico_normalizado"
            print(f"Sin desviacion (se normalizo): {h.texto()}")
        if self.racha >= self.persistencia and not self.evento_activo:
            self.evento_activo = True
            self.ultimo = h
            self.pendiente = "automatico_desviacion"
            self.cierre_pendiente = True
            print(f"Desviacion sostenida detectada en vivo: {h.texto()}")
        return h, res

    def estado_vivo(self):
        res = self._resumen_vivo()
        if res is None or res.vergencia is None:
            return "vergencia: --   vertical: --"
        return f"vergencia {res.vergencia:+.1f} mm   vertical {res.disparidad_vertical:+.1f} mm"
