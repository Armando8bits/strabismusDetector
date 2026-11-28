"""Genera test/datos/paridad.json ejecutando la versión Python (la referencia).

Uso, desde flutter_app/:  python tool/generar_paridad.py
Repetirlo cada vez que cambie analisis.py o sesion.py en prototipo_python/strabismus/.
"""
import contextlib
import io
import json
import math
import os
import sys

import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAIZ = os.path.join(os.path.dirname(APP), "prototipo_python")
sys.path[:0] = [RAIZ, os.path.join(RAIZ, "tests")]

from strabismus import analisis as A          # noqa: E402
from strabismus.sesion import Sesion          # noqa: E402
from test_analisis import H, W, cara          # noqa: E402

USADOS = sorted({A.NARIZ, A.BORDE_OD, A.BORDE_OI} | {
    i for o in (A.OD, A.OI)
    for i in (o["externo"], o["interno"], o["sup"], o["inf"], o["iris"], *o["anillo"])})


def caras(rng, n=300):
    casos = []
    for _ in range(n):
        lm = cara(h_od=rng.uniform(-4, 4), h_oi=rng.uniform(-4, 4),
                  v_od=rng.uniform(-2, 2), v_oi=rng.uniform(-2, 2),
                  roll=rng.uniform(-0.6, 0.6), yaw_nariz=rng.uniform(-25, 25),
                  apertura_mm=rng.uniform(1, 12), escala=rng.uniform(0.12, 1.6))
        lm = lm + np.array([rng.uniform(-0.35, 0.35), rng.uniform(-0.35, 0.35)])
        lm[USADOS] += rng.normal(0, rng.choice([0.0, 0.0004, 0.002]), (len(USADOS), 2))
        m, motivo = A.medir(lm, W, H, 0.0)
        mo = A.chequeo_montaje(lm, W, H)
        casos.append({
            "lm": {str(i): [float(lm[i][0]), float(lm[i][1])] for i in USADOS},
            "motivo": motivo,
            "od": None if m is None else m.od,
            "oi": None if m is None else m.oi,
            "avisos": list(mo.avisos),
            "iris_px": mo.iris_px,
            "distancia_cm": mo.distancia_cm,
        })
    return casos


def sesion(rng, frames=6000):
    """Frames y órdenes aleatorios; se anota todo lo que la sesión decide."""
    ses, t = Sesion(), 0.0
    pasos, capturas = [], []
    od, oi = (0.0, 0.0), (0.0, 0.0)
    siguiente = {"cover_elegir": ("o", "i"), "cover_espera_cubrir": (" ",), "cover_espera_retiro": (" ",)}
    for n in range(frames):
        t += 0.033
        if rng.random() < 0.012:       # cambia la "posición real" de los ojos
            v = float(rng.choice([0.0, 0.0, -3.0, 2.5]))
            od = (v / 2 + rng.normal(0, 0.5), float(rng.choice([0.0, 0.0, 1.5])))
            oi = (v / 2 + rng.normal(0, 0.5), 0.0)
        tecla = None
        if ses.modo in siguiente and rng.random() < 0.08:
            tecla = str(rng.choice(siguiente[ses.modo]))
        elif rng.random() < 0.006:
            tecla = str(rng.choice(["m", "c", "k", "s", "esc"], p=[0.25, 0.3, 0.15, 0.25, 0.05]))
        if tecla:
            ses.tecla(27 if tecla == "esc" else ord(tecla), t)

        r, m, motivo = rng.random(), None, ""
        ruido = rng.normal(0, 0.15, 4)
        a = (float(od[0] + ruido[0]), float(od[1] + ruido[1]))
        b = (float(oi[0] + ruido[2]), float(oi[1] + ruido[3]))
        if r < 0.04:
            motivo = str(rng.choice(["sin cara", "cabeza girada", "parpadeo / ojos no visibles"]))
        elif (n % 1500) < 160 and n > 200:    # tramo largo sin cara
            motivo = "sin cara"
        elif ses.modo == "cover_cubierto" or r < 0.07:
            cubierto = ses.ojo_cubierto if ses.modo == "cover_cubierto" else "oi"
            m = A.Muestra(t, None, b) if cubierto == "od" else A.Muestra(t, a, None)
        else:
            m = A.Muestra(t, a, b)
        ses.procesar(m, t, motivo)
        pasos.append({"t": t, "tecla": tecla, "od": m and m.od, "oi": m and m.oi, "motivo": motivo,
                      "modo": ses.modo})
        if ses.pendiente:
            h = ses.ultimo
            capturas.append({"frame": n, "origen": ses.pendiente, "tipo": h.tipo, "ojo": h.ojo,
                             "dev_h": h.dev_h_mm, "dev_v": h.dev_v_mm, "texto": h.texto()})
            ses.pendiente = None
    e = ses.est
    e.cerrar(t)
    return {"pasos": pasos, "capturas": capturas, "estadisticas": {
        "frames": e.frames, "con_cara": e.con_cara, "validos": e.validos, "evaluados": e.evaluados,
        "tropia": e.tropia, "suma_devs": math.fsum(e.devs), "incidencias": e.incidencias,
        "serie": len(e.serie), "serie_con_dato": sum(not math.isnan(s[1]) for s in e.serie),
        "umbral_horizontal": ses.umbrales.horizontal_mm, "umbral_vertical": ses.umbrales.vertical_mm,
    }}


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    with contextlib.redirect_stdout(io.StringIO()):
        datos = {"ancho": W, "alto": H, "caras": caras(rng), "sesiones": [sesion(rng) for _ in range(3)]}
    ruta = os.path.join(APP, "test", "datos", "paridad.json")
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w", encoding="utf-8", newline="\n") as f:
        json.dump(datos, f, separators=(",", ":"))
    for s in datos["sesiones"]:
        print("capturas:", sorted({(c["origen"], c["tipo"]) for c in s["capturas"]}))
    print("motivos:", sorted({c["motivo"] for c in datos["caras"]}))
    print(ruta, os.path.getsize(ruta), "bytes")
