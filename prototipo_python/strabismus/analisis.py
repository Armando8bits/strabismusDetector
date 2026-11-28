"""Lógica de medición de desviación ocular (sin dependencias de cámara ni de OpenCV).

Principios de diseño
--------------------
* Se mide la posición del IRIS (landmarks 468-477 de MediaPipe FaceMesh con
  refine_landmarks=True) dentro de cada ojo, no la altura de los párpados.
* Las posiciones se expresan en milímetros usando el diámetro del iris (~11.7 mm,
  casi constante entre personas) como regla. Así no dependen de la distancia a la
  cámara ni de la resolución.
* Los ejes se rotan según la línea de los pómulos, por lo que inclinar la cabeza
  (roll) no altera la medida. Se descartan frames con parpadeo o cabeza girada (yaw).
* Convención por ojo: h = desplazamiento NASAL (+) / TEMPORAL (-); v = ARRIBA (+).
  - vergencia = h_od + h_oi: es 0 en cualquier mirada conjugada (versión), >0 si hay
    convergencia (eso) y <0 si hay divergencia (exo). No depende de dónde mire el sujeto.
  - disparidad vertical = v_od - v_oi: también es 0 en versiones.
* Foria vs tropía mediante prueba de cobertura (cover test), ver `analizar_cover`.

Todo valor en grados / dioptrías prismáticas es una ESTIMACIÓN de cribado, no una
medida clínica.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import median
from typing import Optional

import numpy as np

IRIS_MM = 11.7          # diámetro medio del iris humano
RADIO_GLOBO_MM = 11.0   # distancia aprox. centro de rotación -> pupila

# Índices FaceMesh. OD = ojo derecho del SUJETO (aparece a la izquierda en la imagen sin espejo).
OD = dict(externo=33, interno=133, sup=159, inf=145, iris=468,
          anillo=(469, 470, 471, 472), signo_nasal=1)
OI = dict(externo=263, interno=362, sup=386, inf=374, iris=473,
          anillo=(474, 475, 476, 477), signo_nasal=-1)
BORDE_OD, BORDE_OI, NARIZ = 234, 454, 1

OJOS = {"od": OD, "oi": OI}


@dataclass(frozen=True)
class Umbrales:
    horizontal_mm: float = 1.0   # ~5° / ~9 Δ de vergencia
    vertical_mm: float = 0.8
    refijacion_mm: float = 0.7   # movimiento de refijación en el cover test
    apertura_min: float = 0.18   # apertura palpebral / ancho del ojo; menor => parpadeo
    giro_max: float = 0.20       # tolerancia de asimetría nariz-pómulos (yaw)


UMBRALES_DEFECTO = Umbrales()


# ----------------------------------------------------------------------------
# Muestras
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Muestra:
    """Medición de un frame. od/oi = (h_nasal_mm, v_arriba_mm) o None si ese ojo no es válido."""
    t: float
    od: Optional[tuple]
    oi: Optional[tuple]

    @property
    def vergencia(self):
        return None if self.od is None or self.oi is None else self.od[0] + self.oi[0]

    @property
    def disparidad_vertical(self):
        return None if self.od is None or self.oi is None else self.od[1] - self.oi[1]


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else None


def medir(lm, ancho: int, alto: int, t: float, u: Umbrales = UMBRALES_DEFECTO):
    """Convierte landmarks normalizados (N x >=2) en una Muestra.

    Devuelve (Muestra | None, motivo). motivo es "" si hubo muestra.
    """
    if len(lm) < 478:
        return None, "sin iris (use refine_landmarks=True)"
    p = np.asarray(lm)[:, :2] * np.array([ancho, alto], dtype=float)

    borde = p[BORDE_OI] - p[BORDE_OD]
    ejex = _unit(borde)
    if ejex is None:
        return None, "cara no válida"
    arriba = np.array([ejex[1], -ejex[0]])  # perpendicular, "arriba" respecto a la cabeza

    d_od = float(np.linalg.norm(p[NARIZ] - p[BORDE_OD]))
    d_oi = float(np.linalg.norm(p[NARIZ] - p[BORDE_OI]))
    if d_od < 1e-9 or d_oi < 1e-9 or abs(d_od / d_oi - 1.0) > u.giro_max:
        return None, "cabeza girada"

    crudo = {}
    for nombre, o in OJOS.items():
        ext, inte = p[o["externo"]], p[o["interno"]]
        ancho_ojo = float(np.linalg.norm(ext - inte))
        if ancho_ojo < 1e-9:
            continue
        apertura = float(np.linalg.norm(p[o["sup"]] - p[o["inf"]])) / ancho_ojo
        if apertura < u.apertura_min:
            continue  # parpadeo / ojo cerrado u ocluido
        iris = p[o["iris"]]
        eje = inte - ext
        proy = float(np.dot(iris - ext, eje) / np.dot(eje, eje))
        if not 0.05 < proy < 0.95:
            continue  # iris fuera de la abertura: landmarks no fiables
        d_iris = 2.0 * float(np.mean([np.linalg.norm(p[i] - iris) for i in o["anillo"]]))
        if d_iris < 1e-9:
            continue
        crudo[nombre] = (iris - (ext + inte) / 2.0, d_iris, o["signo_nasal"])

    if not crudo:
        return None, "parpadeo / ojos no visibles"
    if len(crudo) == 2:
        a, b = crudo["od"][1], crudo["oi"][1]
        if abs(a / b - 1.0) > 0.25:
            return None, "iris inconsistentes"

    mm_px = IRIS_MM / float(np.mean([c[1] for c in crudo.values()]))
    res = {}
    for nombre, (d, _, signo) in crudo.items():
        res[nombre] = (float(np.dot(d, ejex)) * signo * mm_px, float(np.dot(d, arriba)) * mm_px)
    return Muestra(t, res.get("od"), res.get("oi")), ""


# ----------------------------------------------------------------------------
# Resúmenes
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Resumen:
    od: Optional[tuple]          # mediana (h, v) del ojo derecho
    oi: Optional[tuple]
    n_od: int
    n_oi: int
    vergencia: Optional[float]   # mediana, solo frames con ambos ojos
    disparidad_vertical: Optional[float]
    n_bin: int
    ruido_vergencia: float       # MAD escalada (≈ desviación típica robusta)

    def ojo(self, nombre):
        return self.od if nombre == "od" else self.oi


def _mediana2(vals):
    return (median(v[0] for v in vals), median(v[1] for v in vals))


def resumir(muestras, minimo: int = 8) -> Optional[Resumen]:
    """Mediana robusta de una lista de Muestras. None si no hay suficientes frames válidos."""
    ods = [m.od for m in muestras if m.od is not None]
    ois = [m.oi for m in muestras if m.oi is not None]
    bins = [m for m in muestras if m.od is not None and m.oi is not None]
    if len(ods) < minimo and len(ois) < minimo:
        return None
    verg = [m.vergencia for m in bins]
    vert = [m.disparidad_vertical for m in bins]
    med_verg = median(verg) if len(bins) >= minimo else None
    med_vert = median(vert) if len(bins) >= minimo else None
    ruido = 1.4826 * median(abs(v - med_verg) for v in verg) if med_verg is not None else 0.0
    return Resumen(
        od=_mediana2(ods) if len(ods) >= minimo else None,
        oi=_mediana2(ois) if len(ois) >= minimo else None,
        n_od=len(ods), n_oi=len(ois),
        vergencia=med_verg, disparidad_vertical=med_vert,
        n_bin=len(bins), ruido_vergencia=ruido,
    )


class Acumulador:
    """Recoge muestras entre inicio+descartar e inicio+duracion (segundos)."""

    def __init__(self, inicio: float, duracion: float, descartar: float = 0.0):
        self.inicio, self.duracion, self.descartar = inicio, duracion, descartar
        self.muestras = []

    def agregar(self, m: Muestra):
        if self.inicio + self.descartar <= m.t <= self.inicio + self.duracion:
            self.muestras.append(m)

    def terminado(self, t: float) -> bool:
        return t >= self.inicio + self.duracion

    def progreso(self, t: float) -> float:
        return min(max((t - self.inicio) / self.duracion, 0.0), 1.0)

    def resumen(self, minimo: int = 8) -> Optional[Resumen]:
        return resumir(self.muestras, minimo)


# ----------------------------------------------------------------------------
# Magnitudes
# ----------------------------------------------------------------------------
def mm_a_grados(mm: float) -> float:
    return math.degrees(math.asin(min(abs(mm) / RADIO_GLOBO_MM, 1.0)))


def mm_a_dioptrias(mm: float) -> float:
    return 100.0 * math.tan(math.radians(mm_a_grados(mm)))


def _magnitud(mm: float) -> str:
    return f"{abs(mm):.1f} mm ≈ {mm_a_grados(mm):.0f}° ≈ {mm_a_dioptrias(mm):.0f} Δ"


def calibrar_ruido(res: Resumen, base: Umbrales = UMBRALES_DEFECTO, k: float = 4.0) -> Umbrales:
    """Ajusta los umbrales al ruido real del montaje (cámara, luz, distancia).

    Se mide con un sujeto que fija la cámara. Nunca baja de los umbrales por defecto:
    solo los sube si el ruido del montaje lo exige. No normaliza al paciente (hacerlo
    ocultaría un estrabismo real).
    """
    ruido = res.ruido_vergencia
    return Umbrales(
        horizontal_mm=max(base.horizontal_mm, k * ruido),
        vertical_mm=max(base.vertical_mm, k * ruido),
        refijacion_mm=max(base.refijacion_mm, k * ruido),
        apertura_min=base.apertura_min,
        giro_max=base.giro_max,
    )


# ----------------------------------------------------------------------------
# Hallazgos
# ----------------------------------------------------------------------------
@dataclass
class Hallazgo:
    tipo: str                      # "ninguna" | "tropia" | "foria" | "insuficiente"
    lineas: list = field(default_factory=list)
    ojo: Optional[str] = None      # ojo desviado ("od"/"oi") si se pudo determinar
    dev_h_mm: float = 0.0          # + eso / - exo (desviación del ojo desviado)
    dev_v_mm: float = 0.0          # + hiper / - hipo (del ojo desviado)
    vergencia_mm: Optional[float] = None   # medida bruta (solo evaluación binocular)
    disparidad_mm: Optional[float] = None

    @property
    def hay_desviacion(self) -> bool:
        return self.tipo in ("tropia", "foria")

    def texto(self) -> str:
        return " | ".join(self.lineas)


def _nombre_ojo(o):
    return {"od": "OD", "oi": "OI", None: "ojo indeterminado"}[o]


def _descripcion(dev_h, dev_v, ojo, sufijo, u_h, u_v):
    """Texto de la desviación por componentes. sufijo: 'tropía' o 'foria'."""
    partes, lineas = [], []
    if abs(dev_h) >= u_h:
        if sufijo == "tropía":
            partes.append("endotropía" if dev_h > 0 else "exotropía")
        else:
            partes.append("endoforia" if dev_h > 0 else "exoforia")
        lineas.append(f"componente horizontal: {_magnitud(dev_h)}")
    if abs(dev_v) >= u_v:
        if sufijo == "tropía":
            partes.append("hipertropía" if dev_v > 0 else "hipotropía")
        else:
            partes.append("hiperforia" if dev_v > 0 else "hipoforia")
        lineas.append(f"componente vertical: {_magnitud(dev_v)}")
    return partes, lineas


def evaluar_binocular(res: Optional[Resumen], u: Umbrales = UMBRALES_DEFECTO) -> Hallazgo:
    """Evaluación con ambos ojos abiertos: detecta tropía (desviación manifiesta)."""
    if res is None or res.vergencia is None:
        return Hallazgo("insuficiente", ["datos insuficientes: ambos ojos deben verse bien"])
    verg, disp = res.vergencia, res.disparidad_vertical
    h_manifiesta = abs(verg) >= u.horizontal_mm
    v_manifiesta = abs(disp) >= u.vertical_mm
    if not (h_manifiesta or v_manifiesta):
        return Hallazgo("ninguna", [f"sin tropía manifiesta (vergencia {verg:+.1f} mm, vertical {disp:+.1f} mm)"],
                        vergencia_mm=verg, disparidad_mm=disp)

    # Ojo desviado (heurística): el que más se aleja de la mirada conjugada.
    # Con solo la medición binocular es PROBABLE, no seguro; el cover test lo confirma.
    if h_manifiesta:
        ojo = "od" if abs(res.od[0]) > abs(res.oi[0]) else "oi"
    else:
        ojo = "od" if disp > 0 else "oi"  # el más alto se toma como desviado
    dev_h = verg if h_manifiesta else 0.0
    dev_v = (disp if ojo == "od" else -disp) if v_manifiesta else 0.0
    partes, lineas = _descripcion(dev_h, dev_v, ojo, "tropía", u.horizontal_mm, u.vertical_mm)
    lineas.insert(0, f"posible {' + '.join(partes)} (ojo probable: {_nombre_ojo(ojo)}; confirmar con cover test)")
    return Hallazgo("tropia", lineas, ojo, dev_h, dev_v, vergencia_mm=verg, disparidad_mm=disp)


def analizar_cover(cubierto: str, basal: Resumen, durante: Resumen,
                   inicio_rec: Resumen, fin_rec: Resumen,
                   u: Umbrales = UMBRALES_DEFECTO) -> Hallazgo:
    """Cover / uncover test.

    cubierto: 'od' u 'oi', el ojo que se tapó.
    basal:       ambos ojos abiertos, antes de tapar.
    durante:     mientras `cubierto` está tapado (solo el otro ojo es visible).
    inicio_rec / fin_rec: el ojo `cubierto` justo tras destaparlo y ya estabilizado.

    Lógica:
      * Si al tapar un ojo el OTRO se mueve para fijar -> el otro estaba desviado: TROPÍA.
      * Si hay desviación manifiesta pero tapar no mueve al otro -> el desviado es el tapado.
      * Si no hay tropía pero el ojo tapado se mueve para refijar al destaparlo -> FORIA.
    """
    otro = "oi" if cubierto == "od" else "od"
    b_otro, d_otro = basal.ojo(otro), durante.ojo(otro)
    if b_otro is None or d_otro is None or inicio_rec.ojo(cubierto) is None or fin_rec.ojo(cubierto) is None:
        return Hallazgo("insuficiente", ["datos insuficientes en alguna fase de la prueba; repita"])

    manifiesta = evaluar_binocular(basal, u)
    d_h, d_v = d_otro[0] - b_otro[0], d_otro[1] - b_otro[1]
    mueve_otro = math.hypot(d_h, d_v) >= u.refijacion_mm

    if manifiesta.tipo == "tropia" or mueve_otro:
        if mueve_otro:
            ojo = otro
            if manifiesta.tipo == "tropia":
                dev_h, dev_v = manifiesta.dev_h_mm, manifiesta.dev_v_mm
                # alinear el signo vertical con el ojo realmente desviado
                if manifiesta.ojo != ojo:
                    dev_v = -dev_v
            else:  # tropía intermitente/pequeña: se infiere del movimiento de refijación
                dev_h, dev_v = -d_h, -d_v
        else:
            ojo = cubierto
            dev_h, dev_v = manifiesta.dev_h_mm, manifiesta.dev_v_mm
            if manifiesta.ojo != ojo:
                dev_v = -dev_v
        partes, lineas = _descripcion(dev_h, dev_v, ojo, "tropía", u.refijacion_mm, u.refijacion_mm)
        if not partes:
            partes = ["desviación pequeña"]
        lineas.insert(0, f"TROPÍA (manifiesta): {' + '.join(partes)}, ojo desviado: {_nombre_ojo(ojo)}")
        return Hallazgo("tropia", lineas, ojo, dev_h, dev_v)

    ini, fin = inicio_rec.ojo(cubierto), fin_rec.ojo(cubierto)
    r_h, r_v = fin[0] - ini[0], fin[1] - ini[1]
    if math.hypot(r_h, r_v) >= u.refijacion_mm:
        # El ojo se movió para recuperar la fusión: la desviación latente es opuesta a ese movimiento.
        dev_h, dev_v = -r_h, -r_v
        partes, lineas = _descripcion(dev_h, dev_v, cubierto, "foria", u.refijacion_mm, u.refijacion_mm)
        if partes:
            lineas.insert(0, f"FORIA (latente): {' + '.join(partes)}, ojo: {_nombre_ojo(cubierto)}")
            return Hallazgo("foria", lineas, cubierto, dev_h, dev_v)

    return Hallazgo("ninguna", ["sin desviación significativa: no hay tropía ni foria por encima del umbral"],
                    None, 0.0, 0.0)


# ----------------------------------------------------------------------------
# Chequeo del montaje (encuadre, distancia, postura)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Montaje:
    avisos: tuple                      # textos cortos; vacío si el montaje es adecuado
    iris_px: Optional[float] = None    # diámetro medio del iris en píxeles
    distancia_cm: Optional[float] = None   # estimación aproximada a la cámara


IRIS_PX_MIN = 9.0        # por debajo, el iris tiene muy pocos píxeles para medir en mm
ANCHO_CARA_MIN = 0.18    # fracción del ancho de imagen
ANCHO_CARA_MAX = 0.75
ROLL_MAX_GRADOS = 20.0


def chequeo_montaje(lm, ancho: int, alto: int, fov_grados: float = 65.0,
                    u: Umbrales = UMBRALES_DEFECTO) -> Montaje:
    """Avisa si el encuadre/distancia/postura pueden degradar la medición.

    La distancia se estima con el diámetro del iris y un campo de visión horizontal
    típico de webcam (`fov_grados`): es solo orientativa.
    """
    if len(lm) < 478:
        return Montaje(("sin iris detectado",))
    p = np.asarray(lm)[:, :2] * np.array([ancho, alto], dtype=float)
    avisos = []

    borde = p[BORDE_OI] - p[BORDE_OD]
    ancho_cara = float(np.linalg.norm(borde)) / ancho
    cx = float((p[BORDE_OD][0] + p[BORDE_OI][0]) / 2) / ancho
    cy = float(p[NARIZ][1]) / alto
    if abs(cx - 0.5) > 0.25 or abs(cy - 0.5) > 0.30:
        avisos.append("cara descentrada")
    if ancho_cara < ANCHO_CARA_MIN:
        avisos.append("muy lejos")
    elif ancho_cara > ANCHO_CARA_MAX:
        avisos.append("muy cerca")

    roll = abs(math.degrees(math.atan2(borde[1], borde[0])))
    if roll > ROLL_MAX_GRADOS:
        avisos.append("cabeza inclinada")

    d_od = float(np.linalg.norm(p[NARIZ] - p[BORDE_OD]))
    d_oi = float(np.linalg.norm(p[NARIZ] - p[BORDE_OI]))
    if d_od > 1e-9 and d_oi > 1e-9 and abs(d_od / d_oi - 1.0) > 0.6 * u.giro_max:
        avisos.append("cabeza girada")

    iris = []
    for o in (OD, OI):
        d = 2.0 * float(np.mean([np.linalg.norm(p[i] - p[o["iris"]]) for i in o["anillo"]]))
        if d > 1e-9:
            iris.append(d)
    iris_px = float(np.mean(iris)) if iris else None
    distancia = None
    if iris_px:
        if iris_px < IRIS_PX_MIN:
            avisos.append("iris muy pequeno (acerquese)")
        f_px = (ancho / 2.0) / math.tan(math.radians(fov_grados) / 2.0)
        distancia = f_px * IRIS_MM / iris_px / 10.0
    return Montaje(tuple(avisos), iris_px, distancia)
