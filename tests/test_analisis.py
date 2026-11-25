import math

import numpy as np
import pytest

from strabismus import analisis as A

W, H = 1280, 960
PX_MM = 4.0  # píxeles por mm en la cara sintética


def cara(h_od=0.0, h_oi=0.0, v_od=0.0, v_oi=0.0, roll=0.0, yaw_nariz=0.0,
         apertura_mm=10.0, escala=1.0):
    """Landmarks sintéticos (478x2 normalizados). h nasal+, v arriba+, en mm."""
    lm = np.zeros((478, 2))
    # Coordenadas en mm, origen en el centro de la cara, y hacia abajo (como la imagen).
    def poner(i, x, y):
        lm[i] = (x, y)

    poner(A.BORDE_OD, -70, 0)
    poner(A.BORDE_OI, 70, 0)
    poner(A.NARIZ, yaw_nariz, 20)
    for o, cx in ((A.OD, -31), (A.OI, 31)):
        poner(o["externo"], cx + (-12 if cx < 0 else 12), 0)
        poner(o["interno"], cx + (12 if cx < 0 else -12), 0)
        poner(o["sup"], cx, -apertura_mm / 2)
        poner(o["inf"], cx, apertura_mm / 2)
    for o, cx, h, v in ((A.OD, -31, h_od, v_od), (A.OI, 31, h_oi, v_oi)):
        nasal_x = 1 if cx < 0 else -1
        ix, iy = cx + nasal_x * h, -v
        poner(o["iris"], ix, iy)
        r = A.IRIS_MM / 2
        for k, (dx, dy) in zip(o["anillo"], ((r, 0), (0, -r), (-r, 0), (0, r))):
            poner(k, ix + dx, iy + dy)
    lm *= escala
    c, s = math.cos(roll), math.sin(roll)
    rot = np.array([[c, -s], [s, c]])
    lm = lm @ rot.T
    px = lm * PX_MM + np.array([W / 2, H / 2])
    return px / np.array([W, H])


def muestra(**kw):
    m, motivo = A.medir(cara(**kw), W, H, 0.0)
    assert m is not None, motivo
    return m


def test_ortotropia_mide_cero():
    m = muestra()
    assert m.od[0] == pytest.approx(0, abs=1e-6) and m.oi[0] == pytest.approx(0, abs=1e-6)
    assert m.vergencia == pytest.approx(0, abs=1e-6)
    assert m.disparidad_vertical == pytest.approx(0, abs=1e-6)


def test_mide_en_mm_independiente_de_la_distancia():
    m1 = muestra(h_oi=2.0)
    m2 = muestra(h_oi=2.0, escala=0.5)  # cara el doble de lejos
    assert m1.oi[0] == pytest.approx(2.0, abs=1e-6)
    assert m2.oi[0] == pytest.approx(2.0, abs=1e-6)


@pytest.mark.parametrize("grados", [0, 10, 25, -30])
def test_invariante_a_inclinacion_de_cabeza(grados):
    m = muestra(h_od=0.5, h_oi=2.5, v_od=0.3, v_oi=-0.4, roll=math.radians(grados))
    assert m.od[0] == pytest.approx(0.5, abs=1e-6)
    assert m.oi[0] == pytest.approx(2.5, abs=1e-6)
    assert m.od[1] == pytest.approx(0.3, abs=1e-6)
    assert m.oi[1] == pytest.approx(-0.4, abs=1e-6)


def test_mirada_conjugada_no_genera_vergencia():
    # Mirar a la derecha del sujeto: OD temporal (-), OI nasal (+), misma magnitud.
    m = muestra(h_od=-3.0, h_oi=3.0)
    assert m.vergencia == pytest.approx(0, abs=1e-6)
    assert A.evaluar_binocular(A.resumir([m] * 10)).tipo == "ninguna"


def test_mirada_conjugada_vertical_no_genera_disparidad():
    m = muestra(v_od=2.0, v_oi=2.0)
    assert m.disparidad_vertical == pytest.approx(0, abs=1e-6)


def test_endotropia_y_exotropia():
    eso = A.evaluar_binocular(A.resumir([muestra(h_oi=2.5)] * 10))
    assert eso.tipo == "tropia" and eso.dev_h_mm > 0 and eso.ojo == "oi"
    assert "endotropía" in eso.texto()
    exo = A.evaluar_binocular(A.resumir([muestra(h_od=-2.5)] * 10))
    assert exo.tipo == "tropia" and exo.dev_h_mm < 0 and exo.ojo == "od"
    assert "exotropía" in exo.texto()


def test_hipertropia():
    r = A.evaluar_binocular(A.resumir([muestra(v_od=1.5)] * 10))
    assert r.tipo == "tropia" and r.ojo == "od" and r.dev_v_mm > 0
    assert "hipertropía" in r.texto()
    r2 = A.evaluar_binocular(A.resumir([muestra(v_oi=1.5)] * 10))
    assert r2.ojo == "oi" and r2.dev_v_mm > 0


def test_parpadeo_se_descarta():
    m, motivo = A.medir(cara(apertura_mm=1.0), W, H, 0.0)
    assert m is None and "parpadeo" in motivo


def test_cabeza_girada_se_descarta():
    m, motivo = A.medir(cara(yaw_nariz=30.0), W, H, 0.0)
    assert m is None and "girada" in motivo


def test_sin_iris_pide_refine():
    m, motivo = A.medir(np.zeros((468, 3)), W, H, 0.0)
    assert m is None and "refine" in motivo


def test_un_solo_ojo_valido_da_muestra_parcial():
    lm = cara(h_od=1.0)
    # Ocluir el OI: cerrar su apertura
    lm[A.OI["sup"]][1] = lm[A.OI["inf"]][1]
    m, _ = A.medir(lm, W, H, 0.0)
    assert m is not None and m.oi is None and m.od[0] == pytest.approx(1.0, abs=1e-6)


def test_ruido_calibrado_sube_umbrales_pero_no_los_baja():
    rng = np.random.default_rng(0)
    ms = [A.Muestra(0, (rng.normal(0, 0.6), 0), (rng.normal(0, 0.6), 0)) for _ in range(200)]
    u = A.calibrar_ruido(A.resumir(ms))
    assert u.horizontal_mm > A.UMBRALES_DEFECTO.horizontal_mm
    ms0 = [A.Muestra(0, (0, 0), (0, 0))] * 20
    assert A.calibrar_ruido(A.resumir(ms0)).horizontal_mm == A.UMBRALES_DEFECTO.horizontal_mm


def test_acumulador():
    ac = A.Acumulador(10.0, 2.0, descartar=0.5)
    for t in (9.9, 10.2, 10.6, 11.9, 12.1):
        ac.agregar(A.Muestra(t, (0, 0), (0, 0)))
    assert len(ac.muestras) == 2 and ac.terminado(12.0) and not ac.terminado(11.0)


# ---------------- cover test ----------------
def R(od, oi, n=20):
    return A.resumir([A.Muestra(0, od, oi)] * n)


def test_cover_ortoforia():
    b = R((0, 0), (0, 0))
    h = A.analizar_cover("od", b, R(None, (0, 0)), R((0, 0), None), R((0, 0), None))
    assert h.tipo == "ninguna"


def test_cover_tropia_mueve_el_otro_ojo():
    # OI endotropico (nasal +2.5). Al tapar OD (fijador), OI se mueve hacia temporal (-2.5) para fijar.
    b = R((0, 0), (2.5, 0))
    h = A.analizar_cover("od", b, R(None, (0, 0)), R((0, 0), None), R((0, 0), None))
    assert h.tipo == "tropia" and h.ojo == "oi" and h.dev_h_mm > 0
    assert "endotropía" in h.texto()


def test_cover_tropia_ojo_desviado_es_el_tapado():
    b = R((0, 0), (2.5, 0))
    h = A.analizar_cover("oi", b, R((0, 0), None), R(None, (2.5, 0)), R(None, (2.5, 0)))
    assert h.tipo == "tropia" and h.ojo == "oi"


def test_cover_exoforia():
    # Binocular recto. Al destapar OD, se mueve nasal (+) para refijar => estaba en exo.
    b = R((0, 0), (0, 0))
    h = A.analizar_cover("od", b, R(None, (0, 0)), R((-2.0, 0), None), R((0, 0), None))
    assert h.tipo == "foria" and h.dev_h_mm < 0 and h.ojo == "od"
    assert "exoforia" in h.texto()


def test_cover_endoforia_e_hiperforia():
    b = R((0, 0), (0, 0))
    eso = A.analizar_cover("oi", b, R((0, 0), None), R(None, (2.0, 0)), R(None, (0, 0)))
    assert eso.tipo == "foria" and "endoforia" in eso.texto()
    hiper = A.analizar_cover("od", b, R(None, (0, 0)), R((0, 1.5), None), R((0, 0), None))
    assert hiper.tipo == "foria" and hiper.dev_v_mm > 0 and "hiperforia" in hiper.texto()


def test_cover_datos_insuficientes():
    b = R((0, 0), (0, 0))
    h = A.analizar_cover("od", b, R(None, (0, 0)), None_res(), R((0, 0), None))
    assert h.tipo == "insuficiente"


def None_res():
    return A.Resumen(None, None, 0, 0, None, None, 0, 0.0)


def test_magnitudes():
    assert A.mm_a_grados(1.0) == pytest.approx(5.2, abs=0.2)
    assert A.mm_a_dioptrias(1.0) == pytest.approx(9.1, abs=0.5)
