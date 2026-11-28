"""Registro de la sesión: capturas en la carpeta de la sesión; CSV y gráfica en su subcarpeta Informe/.

No depende de la cámara; OpenCV y matplotlib se importan solo cuando hacen falta.
"""
import csv
import datetime
import math
import os
import statistics
from collections import Counter

from . import analisis as A

SIN_VISTA = ("sin cara", "cabeza girada", "cara no válida")
NAN = float("nan")

CAMPOS_REGISTRO = [
    "numero", "fecha", "hora", "origen", "tipo", "ojo",
    "desv_horizontal_mm", "desv_horizontal_grados", "desv_horizontal_dp",
    "desv_vertical_mm", "desv_vertical_grados", "desv_vertical_dp",
    "vergencia_mm", "disparidad_vertical_mm", "distancia_est_cm", "iris_px", "aviso_montaje",
    "descripcion", "umbral_horizontal_mm", "umbral_vertical_mm", "umbral_refijacion_mm",
    "imagen_marcada", "imagen_limpia",
]
CAMPOS_INCIDENCIAS = ["inicio_s", "fin_s", "duracion_s", "motivo"]


def sonar(suave=False):
    """Aviso sonoro discreto y no bloqueante."""
    try:
        import winsound
        winsound.MessageBeep(winsound.MB_OK if suave else winsound.MB_ICONEXCLAMATION)
    except ImportError:
        print("\a", end="", flush=True)


class CsvAppend:
    """Añade filas a un CSV (utf-8-sig, ';': se abre bien en Excel). Si el archivo está
    bloqueado (p. ej. abierto en Excel) las filas quedan en cola y se reintentan después."""

    def __init__(self, ruta, campos):
        self.ruta, self.campos, self.cola = ruta, campos, []

    def agregar(self, fila):
        self.cola.append(fila)
        return self.volcar()

    def volcar(self):
        if not self.cola:
            return True
        try:
            nuevo = not os.path.exists(self.ruta)
            with open(self.ruta, "a", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, self.campos, delimiter=";")
                if nuevo:
                    w.writeheader()
                w.writerows(self.cola)
            self.cola = []
            return True
        except PermissionError:
            print(f"No se pudo escribir {os.path.basename(self.ruta)} (¿abierto en Excel?). "
                  f"Quedan {len(self.cola)} fila(s) en cola; se reintentará.")
            return False


class Estadisticas:
    """Contadores de la sesión: calidad de la señal, desviaciones y pérdidas de vista."""

    def __init__(self, segundos_sin_vista=3.0):
        self.umbral_vista = segundos_sin_vista
        self.t_ini = None
        self.t_ultimo = 0.0
        self.frames = self.con_cara = self.validos = 0
        self.evaluados = self.tropia = 0
        self.devs = []            # |vergencia| de los frames con desviación
        self.descartes = Counter()
        self.serie = []           # (t, vergencia, disparidad) del monitor en vivo (NaN = sin dato)
        self.marcas = []          # (t, origen) de cada captura guardada
        self.incidencias = []     # (inicio, fin, motivo)
        self._ini_vista = None
        self._motivo_vista = ""
        self._alerta = False
        self._alertado = False

    def frame(self, t, muestra, motivo, h_vivo=None, res_vivo=None, en_serie=True):
        if self.t_ini is None:
            self.t_ini = t
        self.t_ultimo = t
        self.frames += 1
        if motivo != "sin cara":
            self.con_cara += 1
        if muestra is not None:
            self.validos += 1
        elif motivo:
            self.descartes[motivo] += 1

        if h_vivo is not None and h_vivo.tipo in ("tropia", "ninguna"):
            self.evaluados += 1
            if h_vivo.tipo == "tropia":
                self.tropia += 1
                self.devs.append(abs(h_vivo.vergencia_mm) if h_vivo.vergencia_mm is not None else 0.0)
        if res_vivo is not None and res_vivo.vergencia is not None:
            self.serie.append((t, res_vivo.vergencia, res_vivo.disparidad_vertical))
        elif en_serie:
            self.serie.append((t, NAN, NAN))

        self._vista(t, muestra is None and motivo in SIN_VISTA, motivo)

    def _vista(self, t, perdida, motivo):
        if perdida:
            if self._ini_vista is None:
                self._ini_vista, self._motivo_vista, self._alertado = t, motivo, False
            elif t - self._ini_vista >= self.umbral_vista and not self._alertado:
                self._alertado = self._alerta = True
                print(f"Aviso: no se ve la cara hace {self.umbral_vista:.0f} s ({motivo}).")
        elif self._ini_vista is not None:
            self._cerrar_vista(t)

    def _cerrar_vista(self, t):
        if t - self._ini_vista >= self.umbral_vista:
            self.incidencias.append((self._ini_vista, t, self._motivo_vista))
        self._ini_vista = None

    def consumir_alerta(self):
        """True una sola vez cuando se cruza el límite de 'sin vista' (para sonar)."""
        a, self._alerta = self._alerta, False
        return a

    def segundos_sin_vista_actual(self, t):
        """Segundos que lleva la pérdida de vista actual, si ya supera el límite; si no, 0."""
        if self._ini_vista is None or t - self._ini_vista < self.umbral_vista:
            return 0.0
        return t - self._ini_vista

    def cerrar(self, t):
        if self._ini_vista is not None:
            self._cerrar_vista(t)

    @property
    def duracion(self):
        return 0.0 if self.t_ini is None else self.t_ultimo - self.t_ini


def _pct(a, b):
    return f"{100.0 * a / b:.1f}" if b else ""


class Registro:
    """Carpeta de una sesión: capturas .png; Informe/ con registro.csv, resumen.csv, incidencias.csv y gráfica."""

    def __init__(self, carpeta, cfg, paciente="", calibrado=False):
        self.carpeta = carpeta
        self.dir_informe = os.path.join(carpeta, "Informe")
        os.makedirs(self.dir_informe, exist_ok=True)
        self.cfg, self.paciente, self.calibrado = cfg, paciente, calibrado
        self.inicio = datetime.datetime.now()
        self.contador = 1
        self.filas = []
        self.csv = CsvAppend(os.path.join(self.dir_informe, "registro.csv"), CAMPOS_REGISTRO)

    # ------------------------------------------------------------ capturas
    def guardar_captura(self, marcada, limpia, ses, origen, t=None):
        import cv2
        ahora = datetime.datetime.now()
        base = f"estrabismo # {self.contador} a_{ahora.strftime('%H%M%S_%f')[:-3]}"
        f_marc, f_limp = base + "_marcada.png", base + "_limpia.png"
        cv2.imwrite(os.path.join(self.carpeta, f_marc), marcada)
        cv2.imwrite(os.path.join(self.carpeta, f_limp), limpia)

        fila = self._fila(ahora, origen, ses, "../" + f_marc, "../" + f_limp)   # rutas relativas al CSV
        self.filas.append(fila)
        self.csv.agregar(fila)
        self.contador += 1
        if t is not None:
            ses.est.marcas.append((t, origen))
        print(f"Guardado: {os.path.join(self.carpeta, f_marc)}")
        return fila

    @staticmethod
    def _num(v, dec=2):
        return "" if v is None else f"{v:.{dec}f}"

    def _componente(self, mm):
        """(mm, grados, dp) con el signo de mm; vacío si no hay dato."""
        if mm is None:
            return "", "", ""
        s = -1.0 if mm < 0 else 1.0
        return (f"{mm:.2f}", f"{s * A.mm_a_grados(mm):.1f}", f"{s * A.mm_a_dioptrias(mm):.1f}")

    def _fila(self, ahora, origen, ses, f_marc, f_limp):
        h, u, mo = ses.ultimo, ses.umbrales, getattr(ses, "montaje", None)
        medida = h is not None and h.tipo in ("tropia", "foria", "ninguna")
        hh = self._componente(h.dev_h_mm if medida else None)
        vv = self._componente(h.dev_v_mm if medida else None)
        return {
            "numero": self.contador, "fecha": f"{ahora:%Y-%m-%d}", "hora": f"{ahora:%H:%M:%S.%f}"[:-3],
            "origen": origen, "tipo": h.tipo if h else "", "ojo": (h.ojo or "") if h else "",
            "desv_horizontal_mm": hh[0], "desv_horizontal_grados": hh[1], "desv_horizontal_dp": hh[2],
            "desv_vertical_mm": vv[0], "desv_vertical_grados": vv[1], "desv_vertical_dp": vv[2],
            "vergencia_mm": self._num(h.vergencia_mm) if h else "",
            "disparidad_vertical_mm": self._num(h.disparidad_mm) if h else "",
            "distancia_est_cm": self._num(mo.distancia_cm, 0) if mo else "",
            "iris_px": self._num(mo.iris_px, 1) if mo else "",
            "aviso_montaje": "; ".join(mo.avisos) if mo else "",
            "descripcion": h.texto() if h else "",
            "umbral_horizontal_mm": f"{u.horizontal_mm:.2f}", "umbral_vertical_mm": f"{u.vertical_mm:.2f}",
            "umbral_refijacion_mm": f"{u.refijacion_mm:.2f}",
            "imagen_marcada": f_marc, "imagen_limpia": f_limp,
        }

    # ------------------------------------------------------------ cierre
    def cerrar(self, ses, t_fin):
        """Escribe incidencias.csv, resumen.csv y la gráfica. Se llama al terminar la sesión."""
        est = ses.est
        est.cerrar(t_fin)
        self.csv.volcar()
        if est.incidencias:
            inc = CsvAppend(os.path.join(self.dir_informe, "incidencias.csv"), CAMPOS_INCIDENCIAS)
            for ini, fin, motivo in est.incidencias:
                inc.agregar({"inicio_s": f"{ini:.1f}", "fin_s": f"{fin:.1f}",
                             "duracion_s": f"{fin - ini:.1f}", "motivo": motivo})
        self._resumen(ses)
        self._grafica(ses)

    def filas_resumen(self, ses):
        est, u = ses.est, ses.umbrales
        fin = datetime.datetime.now()
        r = [("sesion_inicio", f"{self.inicio:%Y-%m-%d %H:%M:%S}"), ("sesion_fin", f"{fin:%Y-%m-%d %H:%M:%S}"),
             ("duracion_s", f"{est.duracion:.0f}")]
        if self.paciente:
            r.append(("paciente", self.paciente))
        r += [("frames_total", est.frames),
              ("frames_con_cara_pct", _pct(est.con_cara, est.frames)),
              ("frames_validos_pct", _pct(est.validos, est.frames)),
              ("frames_evaluados_en_vivo", est.evaluados),
              ("frames_con_desviacion_pct", _pct(est.tropia, est.evaluados)),
              ("desviacion_media_mm", f"{statistics.mean(est.devs):.2f}" if est.devs else ""),
              ("desviacion_max_mm", f"{max(est.devs):.2f}" if est.devs else "")]
        r.append(("capturas_total", len(self.filas)))
        por_tipo, por_ojo = Counter(), Counter()
        for f in self.filas:
            por_tipo[f["tipo"] or "sin_dato"] += 1
            if f["tipo"] in ("tropia", "foria") and f["ojo"]:
                por_ojo[(f["tipo"], f["ojo"])] += 1
        for tipo, n in sorted(por_tipo.items()):
            r.append((f"capturas_{tipo}", n))
        for (tipo, ojo), n in sorted(por_ojo.items()):
            r.append((f"capturas_{tipo}_{ojo}", n))
        r.append(("capturas_manuales", sum(1 for f in self.filas if f["origen"] == "manual")))
        dist = [float(f["distancia_est_cm"]) for f in self.filas if f["distancia_est_cm"]]
        r.append(("distancia_mediana_est_cm", f"{statistics.median(dist):.0f}" if dist else ""))
        r.append(("sin_vista_incidencias", len(est.incidencias)))
        r.append(("sin_vista_segundos", f"{sum(b - a for a, b, _ in est.incidencias):.0f}"))
        for motivo, n in est.descartes.most_common():
            r.append((f"frames_descartados[{motivo}]", n))
        r += [("calibrado", "si" if self.calibrado or ses.calibrado else "no"),
              ("umbral_horizontal_mm", f"{u.horizontal_mm:.2f}"), ("umbral_vertical_mm", f"{u.vertical_mm:.2f}"),
              ("umbral_refijacion_mm", f"{u.refijacion_mm:.2f}")]
        return r

    def _resumen(self, ses):
        ruta = os.path.join(self.dir_informe, "resumen.csv")
        try:
            with open(ruta, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f, delimiter=";")
                w.writerow(["clave", "valor"])
                w.writerows(self.filas_resumen(ses))
            print(f"Resumen: {ruta}")
        except PermissionError:
            print("No se pudo escribir resumen.csv (¿abierto en Excel?).")

    def _grafica(self, ses):
        est, u = ses.est, ses.umbrales
        if not any(not math.isnan(v) for _, v, _ in est.serie):
            return
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib no instalado: se omite la gráfica.")
            return
        serie = est.serie
        paso = max(1, len(serie) // 20000)
        t0 = est.t_ini or 0.0
        x = [(s[0] - t0) for s in serie[::paso]]
        fig, ax = plt.subplots(figsize=(11, 4.5))
        ax.axhspan(-u.horizontal_mm, u.horizontal_mm, color="#2e7d32", alpha=0.10,
                   label=f"zona normal (±{u.horizontal_mm:.1f} mm)")
        ax.plot(x, [s[1] for s in serie[::paso]], color="#1f4e9c", lw=1.2, label="vergencia (mm)")
        ax.plot(x, [s[2] for s in serie[::paso]], color="#e08a1e", lw=0.8, alpha=0.8,
                label="disparidad vertical (mm)")
        for ini, fin, _ in est.incidencias:
            ax.axvspan(ini - t0, fin - t0, color="#888888", alpha=0.25)
        for tm, origen in est.marcas:
            color = "#2e7d32" if origen == "automatico_normalizado" else "#c62828"
            ax.axvline(tm - t0, color=color, lw=0.8, ls=":")
        ax.axhline(0, color="#444444", lw=0.5)
        ax.set_xlabel("tiempo (s)")
        ax.set_ylabel("mm")
        ax.set_title("Vergencia en el tiempo (gris: sin ver la cara; líneas: capturas guardadas)")
        ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        ruta = os.path.join(self.dir_informe, "grafica_vergencia.png")
        fig.savefig(ruta, dpi=110)
        plt.close(fig)
        print(f"Gráfica: {ruta}")
