"""Configuración (config.json) y calibración guardada (calibracion.json)."""
import copy
import dataclasses
import datetime
import json
import os

from . import analisis as A

DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # carpeta del prototipo
RUTA_CONFIG = os.path.join(DIR, "config.json")
RUTA_CALIBRACION = os.path.join(DIR, "calibracion.json")

DEFECTO = {
    "camara": 0,
    "resolucion": [1280, 960],
    "fov_horizontal_grados": 65.0,   # para estimar la distancia a la cámara (orientativo)
    "ventana_vivo": 20,              # frames para la mediana del monitor en vivo
    "frames_persistencia": 12,       # frames consecutivos para marcar un evento
    "duracion_ruido_s": 3.0,
    "duracion_medicion_s": 5.0,
    "segundos_sin_vista": 3.0,       # aviso si no se ve la cara (o está girada) tanto tiempo
    "sonido": True,
    "carpeta_resultados": "resultados",   # relativa a la carpeta del prototipo (o ruta absoluta)
    "umbrales": dataclasses.asdict(A.UMBRALES_DEFECTO),
}


def _fusionar(base, extra):
    """Copia de `base` con los valores de `extra`; ignora claves desconocidas y tipos incorrectos."""
    out = copy.deepcopy(base)
    for k, v in extra.items():
        if k not in base:
            continue
        if isinstance(base[k], dict):
            if isinstance(v, dict):
                out[k] = _fusionar(base[k], v)
        elif isinstance(base[k], bool):
            if isinstance(v, bool):
                out[k] = v
        elif isinstance(base[k], (int, float)):
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[k] = v
        elif isinstance(base[k], str):
            if isinstance(v, str) and v.strip():
                out[k] = v
        elif isinstance(base[k], list):
            if isinstance(v, list) and len(v) == len(base[k]):
                out[k] = v
    return out


# Rangos válidos (mín, máx, entero). Fuera de rango -> se usa el valor por defecto de esa clave.
RANGOS = {
    "camara": (0, 20, True),
    "fov_horizontal_grados": (20.0, 150.0, False),
    "ventana_vivo": (4, 300, True),
    "frames_persistencia": (1, 600, True),
    "duracion_ruido_s": (1.0, 60.0, False),
    "duracion_medicion_s": (1.0, 60.0, False),
    "segundos_sin_vista": (0.5, 600.0, False),
}
RANGOS_UMBRALES = {
    "horizontal_mm": (0.1, 20.0), "vertical_mm": (0.1, 20.0), "refijacion_mm": (0.1, 20.0),
    "apertura_min": (0.01, 0.9), "giro_max": (0.01, 0.9),
}


def _en_rango(v, mn, mx, entero=False):
    ok = isinstance(v, (int, float)) and not isinstance(v, bool) and mn <= v <= mx   # NaN -> False
    return ok and (not entero or float(v).is_integer())


def _validar(cfg):
    """Sustituye por el valor por defecto lo que esté fuera de rango; avisa por consola."""
    def corregir(d, clave, defecto, ok):
        if not ok:
            print(f"config: valor inválido para '{clave}' ({d[clave]!r}); se usa {defecto!r}.")
            d[clave] = defecto

    for k, (mn, mx, entero) in RANGOS.items():
        corregir(cfg, k, DEFECTO[k], _en_rango(cfg[k], mn, mx, entero))
        if entero:
            cfg[k] = int(cfg[k])
    for k, (mn, mx) in RANGOS_UMBRALES.items():
        corregir(cfg["umbrales"], k, DEFECTO["umbrales"][k], _en_rango(cfg["umbrales"][k], mn, mx))
    res = cfg["resolucion"]
    corregir(cfg, "resolucion", DEFECTO["resolucion"],
             all(_en_rango(v, 160, 8192, True) for v in res))
    cfg["resolucion"] = [int(v) for v in cfg["resolucion"]]
    return cfg


def cargar(ruta=RUTA_CONFIG):
    """Lee la configuración; si falta o es inválida, usa los valores por defecto."""
    try:
        with open(ruta, encoding="utf-8") as f:
            datos = json.load(f)
        if not isinstance(datos, dict):
            raise ValueError("el JSON debe ser un objeto")
        return _validar(_fusionar(DEFECTO, datos))
    except FileNotFoundError:
        return copy.deepcopy(DEFECTO)
    except (OSError, ValueError) as e:
        print(f"config.json inválido ({e}); se usan valores por defecto.")
        return copy.deepcopy(DEFECTO)


def carpeta_resultados(cfg) -> str:
    """Carpeta donde se crean las sesiones (se crea si no existe)."""
    ruta = cfg["carpeta_resultados"]
    if not os.path.isabs(ruta):
        ruta = os.path.join(DIR, ruta)
    os.makedirs(ruta, exist_ok=True)
    return ruta


def umbrales_de(cfg) -> A.Umbrales:
    return A.Umbrales(**cfg["umbrales"])


def guardar_calibracion(u: A.Umbrales, ruido_mm, ruta=RUTA_CALIBRACION):
    datos = dataclasses.asdict(u)
    datos["ruido_vergencia_mm"] = round(float(ruido_mm), 4)
    datos["fecha"] = datetime.datetime.now().isoformat(timespec="seconds")
    try:
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(datos, f, indent=2, ensure_ascii=False)
        return True
    except OSError as e:
        print(f"No se pudo guardar la calibración en {ruta}: {e}")
        return False


def cargar_calibracion(ruta=RUTA_CALIBRACION):
    """Umbrales calibrados guardados, o None si no hay/ son inválidos."""
    try:
        with open(ruta, encoding="utf-8") as f:
            datos = json.load(f)
        campos = {f.name for f in dataclasses.fields(A.Umbrales)}
        u = A.Umbrales(**{k: float(v) for k, v in datos.items() if k in campos})
        if not all(_en_rango(getattr(u, k), mn, mx) for k, (mn, mx) in RANGOS_UMBRALES.items()):
            print("calibracion.json con valores fuera de rango; se ignora.")
            return None
        return u
    except (OSError, ValueError, TypeError):
        return None
