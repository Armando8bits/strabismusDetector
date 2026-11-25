"""Prueba de extremo a extremo de app.main con cámara y MediaPipe simulados (modo sin ventana)."""
import csv
import json
import sys
import types

import numpy as np
import pytest

from test_analisis import H, W, cara


class Punto:
    def __init__(self, x, y):
        self.x, self.y = x, y


class Resultado:
    def __init__(self, lm):
        self.multi_face_landmarks = [types.SimpleNamespace(landmark=[Punto(x, y) for x, y in lm])]


@pytest.fixture
def app(monkeypatch):
    """Importa strabismus.app con un 'mediapipe' falso (así no se carga el real)."""
    falso = types.ModuleType("mediapipe")
    falso.solutions = types.SimpleNamespace(face_mesh=types.SimpleNamespace(FaceMesh=None))
    monkeypatch.setitem(sys.modules, "mediapipe", falso)
    sys.modules.pop("strabismus.app", None)
    import strabismus.app as a
    yield a
    sys.modules.pop("strabismus.app", None)


def simular(app, monkeypatch, guion):
    """guion: lista de landmarks (o None = sin cara), uno por frame."""
    frames = iter(guion)
    actual = {}

    class Cam:
        def __init__(self, idx):
            self.idx = idx
        def isOpened(self): return True
        def set(self, *a): pass
        def get(self, *a): return 1280
        def release(self): actual["liberada"] = True
        def read(self):
            try:
                actual["lm"] = next(frames)
            except StopIteration:
                return False, None
            return True, np.zeros((H, W, 3), np.uint8)

    class Malla:
        def __init__(self, **k): pass
        def process(self, rgb):
            lm = actual["lm"]
            return Resultado(lm) if lm is not None else types.SimpleNamespace(multi_face_landmarks=None)
        def close(self): actual["cerrada"] = True

    monkeypatch.setattr(app.cv2, "VideoCapture", Cam)
    monkeypatch.setattr(app.mp.solutions.face_mesh, "FaceMesh", Malla)
    monkeypatch.setattr(app, "sonar", lambda *a, **k: None)
    return actual


def test_sesion_completa_sin_ventana(app, monkeypatch, tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"carpeta_resultados": str(tmp_path / "res"), "sonido": False}), encoding="utf-8")
    normal, desviada = cara(), cara(h_od=-1.5, h_oi=-1.5)      # vergencia -3 mm
    guion = [normal] * 40 + [desviada] * 40 + [normal] * 50 + [None] * 5
    estado = simular(app, monkeypatch, guion)

    app.main(app.leer_args(["--sin-ventana", "--sin-calibracion", "--paciente", "P 01", "--config", str(cfg)]))

    assert estado.get("liberada") and estado.get("cerrada")
    (sesion,) = (tmp_path / "res").iterdir()
    assert sesion.name.endswith("_P_01")
    informe = sesion / "Informe"
    with open(informe / "registro.csv", encoding="utf-8-sig", newline="") as f:
        filas = list(csv.DictReader(f, delimiter=";"))
    assert [(r["origen"], r["tipo"]) for r in filas] == [("automatico_desviacion", "tropia"),
                                                         ("automatico_normalizado", "ninguna")]
    for r in filas:
        assert (informe / r["imagen_marcada"]).exists() and (informe / r["imagen_limpia"]).exists()
    assert (informe / "resumen.csv").exists() and (informe / "grafica_vergencia.png").exists()
    assert not (sesion / "calibracion.json").exists()           # no se calibró


def test_dos_arranques_el_mismo_segundo_no_comparten_carpeta(app, tmp_path, monkeypatch):
    import datetime
    real = datetime.datetime
    fijo = real(2026, 1, 1, 12, 0, 0)

    class Reloj:
        @staticmethod
        def now():
            return fijo
    monkeypatch.setattr(app.datetime, "datetime", Reloj)
    a, b = app.crear_carpeta(str(tmp_path)), app.crear_carpeta(str(tmp_path))
    assert a != b and (tmp_path / "estrabismo_20260101_120000").exists()


def test_camara_que_no_abre_termina_sin_error(app, monkeypatch, capsys):
    class Cam:
        def __init__(self, i): pass
        def isOpened(self): return False
    monkeypatch.setattr(app.cv2, "VideoCapture", Cam)
    app.main(app.leer_args(["--sin-ventana"]))
    assert "No se pudo abrir la cámara" in capsys.readouterr().out
