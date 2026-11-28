import csv
import json
import os

import numpy as np
import pytest

from strabismus import analisis as A
from strabismus import config, informe
from strabismus.sesion import Sesion
from test_analisis import H, W, cara

NAN = float("nan")


# ----------------------------------------------------------------- config
def test_config_por_defecto_si_no_existe(tmp_path):
    assert config.cargar(str(tmp_path / "no_existe.json")) == config.DEFECTO


def test_config_parcial_se_fusiona_y_ignora_basura(tmp_path):
    ruta = tmp_path / "c.json"
    ruta.write_text(json.dumps({"camara": 2, "sonido": False, "umbrales": {"horizontal_mm": 1.5},
                                "frames_persistencia": "mucho", "inventada": 1}), encoding="utf-8")
    cfg = config.cargar(str(ruta))
    assert cfg["camara"] == 2 and cfg["sonido"] is False
    assert cfg["umbrales"]["horizontal_mm"] == 1.5 and cfg["umbrales"]["vertical_mm"] == 0.8
    assert cfg["frames_persistencia"] == config.DEFECTO["frames_persistencia"]
    assert "inventada" not in cfg


def test_config_acepta_ruta_de_resultados_y_rechaza_texto_vacio(tmp_path):
    ruta = tmp_path / "c.json"
    ruta.write_text(json.dumps({"carpeta_resultados": "D:/e/r"}), encoding="utf-8")
    assert config.cargar(str(ruta))["carpeta_resultados"] == "D:/e/r"
    ruta.write_text(json.dumps({"carpeta_resultados": "  "}), encoding="utf-8")
    assert config.cargar(str(ruta))["carpeta_resultados"] == "resultados"


def test_config_json_roto_usa_defecto(tmp_path):
    ruta = tmp_path / "c.json"
    ruta.write_text("{no es json", encoding="utf-8")
    assert config.cargar(str(ruta)) == config.DEFECTO


def test_config_json_del_repo_equivale_al_defecto():
    assert config.cargar() == config.DEFECTO


def test_calibracion_ida_y_vuelta(tmp_path):
    ruta = str(tmp_path / "cal.json")
    assert config.cargar_calibracion(ruta) is None
    u = A.Umbrales(horizontal_mm=1.7, vertical_mm=1.2, refijacion_mm=1.1)
    assert config.guardar_calibracion(u, 0.4, ruta)
    assert config.cargar_calibracion(ruta) == u


# ----------------------------------------------------------------- chequeo de montaje
def test_montaje_correcto_sin_avisos():
    m = A.chequeo_montaje(cara(), W, H)
    assert m.avisos == ()
    assert m.iris_px == pytest.approx(A.IRIS_MM * 4.0, rel=1e-6)   # PX_MM = 4 en la cara sintética
    assert 20 < m.distancia_cm < 30   # cara sintética muy ampliada (4 px/mm)


def test_montaje_avisa_lejos_y_iris_pequeno():
    m = A.chequeo_montaje(cara(escala=0.15), W, H)
    assert "muy lejos" in m.avisos and any("iris" in a for a in m.avisos)


def test_montaje_avisa_cabeza_inclinada_y_girada():
    assert "cabeza inclinada" in A.chequeo_montaje(cara(roll=np.radians(30)), W, H).avisos
    assert "cabeza girada" in A.chequeo_montaje(cara(yaw_nariz=15), W, H).avisos


def test_montaje_avisa_descentrada():
    lm = cara() + np.array([0.35, 0.0])
    assert "cara descentrada" in A.chequeo_montaje(lm, W, H).avisos


# ----------------------------------------------------------------- Sesion
def muestra_verg(t, v):
    return A.Muestra(t, (v / 2, 0.0), (v / 2, 0.0))


def correr(ses, v, n, t, motivo="", dt=0.03):
    """Alimenta n frames con vergencia v (None = sin muestra). Devuelve (t, [(origen, tipo)])."""
    caps = []
    for _ in range(n):
        t += dt
        ses.procesar(None if v is None else muestra_verg(t, v), t, motivo)
        if ses.pendiente:
            caps.append((ses.pendiente, ses.ultimo.tipo))
            ses.pendiente = None
    return t, caps


def test_guarda_desviacion_y_un_solo_caso_normal():
    ses, t = Sesion(), 0.0
    t, c = correr(ses, 0.0, 60, t)
    assert c == []                                           # normal sin evento previo: nada
    t, c = correr(ses, -3.0, 60, t)
    assert c == [("automatico_desviacion", "tropia")]
    t, c = correr(ses, -3.0, 60, t)
    assert c == []                                           # sigue igual: no repite
    t, c = correr(ses, 0.0, 80, t)
    assert c == [("automatico_normalizado", "ninguna")]
    t, c = correr(ses, 0.0, 200, t)
    assert c == []                                           # no hay más sin nueva desviación


def test_tecla_s_guarda_estado_actual_sin_desviacion():
    ses, t = Sesion(), 0.0
    t, _ = correr(ses, 0.0, 40, t)
    ses.tecla(ord("s"), t)
    assert ses.pendiente == "manual" and ses.ultimo.tipo == "ninguna"
    assert ses.ultimo.vergencia_mm == pytest.approx(0.0)


def test_calibrar_llama_al_callback_y_marca_calibrado():
    ses, t = Sesion(), 0.0
    recibido = []
    ses.al_calibrar = lambda u, r: recibido.append((u, r))
    ses.tecla(ord("k"), t)
    t, _ = correr(ses, 0.0, 200, t)
    assert ses.calibrado and len(recibido) == 1
    assert ses.umbrales.horizontal_mm >= config.DEFECTO["umbrales"]["horizontal_mm"]


def test_perdida_de_vista_se_registra_y_avisa():
    ses, t = Sesion(), 0.0
    t, _ = correr(ses, 0.0, 30, t)
    t, _ = correr(ses, None, 150, t, motivo="sin cara")      # ~4.5 s sin cara
    assert ses.est.consumir_alerta() is True
    assert ses.est.consumir_alerta() is False                # solo una vez
    assert ses.est.segundos_sin_vista_actual(t) > 3
    t, _ = correr(ses, 0.0, 5, t)
    assert len(ses.est.incidencias) == 1 and ses.est.incidencias[0][2] == "sin cara"


def test_parpadeo_corto_no_es_incidencia():
    ses, t = Sesion(), 0.0
    t, _ = correr(ses, None, 10, t, motivo="sin cara")
    t, _ = correr(ses, 0.0, 5, t)
    assert ses.est.incidencias == []


# ----------------------------------------------------------------- mediciones antiguas
def test_sin_cara_no_confirma_ni_repite_mediciones_antiguas():
    ses, t = Sesion(), 0.0
    t, c = correr(ses, -3.0, 10, t)                      # lo justo para evaluar
    assert c == [] and ses.racha == 1
    t, c = correr(ses, None, 600, t, motivo="sin cara")
    assert c == [] and ses.pendiente is None
    assert (ses.est.evaluados, ses.est.tropia) == (1, 1)
    assert ses.estado_vivo().startswith("vergencia: --")
    ses.tecla(ord("s"), t)
    assert ses.ultimo.tipo == "insuficiente"


def test_parpadeo_corto_ni_suma_ni_reinicia():
    ses, t = Sesion(), 0.0
    t, _ = correr(ses, -3.0, 15, t)
    racha = ses.racha
    t, c = correr(ses, None, 20, t, motivo="parpadeo / ojos no visibles")   # 0.6 s
    assert c == [] and ses.racha == racha and len(ses.vivo) == 15
    assert not any(np.isnan(v) for _, v, _ in ses.est.serie[9:])            # la gráfica no se corta
    t, c = correr(ses, -3.0, ses.persistencia - racha, t)
    assert c == [("automatico_desviacion", "tropia")]


def test_tras_un_hueco_hacen_falta_mediciones_nuevas():
    ses, t = Sesion(), 0.0
    t, _ = correr(ses, -3.0, 15, t)
    t, _ = correr(ses, None, 40, t, motivo="cabeza girada")                 # 1.2 s
    assert len(ses.vivo) == 0 and ses.racha == 0 and np.isnan(ses.est.serie[-1][1])
    t, _ = correr(ses, 0.0, ses.ventana // 2 - 1, t)
    assert ses.estado_vivo().startswith("vergencia: --")
    t, _ = correr(ses, 0.0, 1, t)
    assert ses.estado_vivo().startswith("vergencia +0.0")


def test_caduca_tambien_al_pulsar_s_sin_frames_nuevos():
    ses, t = Sesion(), 0.0
    t, _ = correr(ses, 0.0, 30, t)
    ses.tecla(ord("s"), t + 2.0)
    assert ses.ultimo.tipo == "insuficiente"


def test_un_solo_ojo_no_cuenta_para_el_monitor_en_vivo():
    ses, t = Sesion(), 0.0
    t, _ = correr(ses, -3.0, 10, t)
    for _ in range(100):
        t += 0.03
        ses.procesar(A.Muestra(t, (0.0, 0.0), None), t)
    assert ses.pendiente is None and ses.racha == 0 and ses.est.evaluados == 1


def test_un_hueco_no_duplica_la_captura_si_la_desviacion_sigue():
    ses, t = Sesion(), 0.0
    t, c = correr(ses, -3.0, 40, t)
    assert c == [("automatico_desviacion", "tropia")]
    t, _ = correr(ses, None, 60, t, motivo="sin cara")
    t, c = correr(ses, -3.0, 60, t)
    assert c == []
    t, c = correr(ses, 0.0, 60, t)
    assert c == [("automatico_normalizado", "ninguna")]


# ----------------------------------------------------------------- Registro / informe
def sesion_con_desviacion():
    ses, t = Sesion(), 0.0
    ses.montaje = A.chequeo_montaje(cara(), W, H)
    t, _ = correr(ses, 0.0, 40, t)
    t, c = correr(ses, -3.0, 40, t)
    assert c
    return ses, t


def test_guardar_captura_crea_imagenes_en_informe_y_csv(tmp_path):
    ses, t = sesion_con_desviacion()
    reg = informe.Registro(str(tmp_path), ses.cfg, "P01")
    img = np.zeros((20, 20, 3), np.uint8)
    fila = reg.guardar_captura(img, img, ses, "automatico_desviacion", t)

    assert (tmp_path / fila["imagen_marcada"][3:]).exists() and (tmp_path / fila["imagen_limpia"][3:]).exists()
    assert fila["imagen_marcada"].startswith("../") and fila["imagen_marcada"].endswith("_marcada.png")
    assert os.listdir(tmp_path / "Informe") == ["registro.csv"]
    with open(tmp_path / "Informe" / "registro.csv", encoding="utf-8-sig", newline="") as f:
        filas = list(csv.DictReader(f, delimiter=";"))
    assert list(filas[0].keys()) == informe.CAMPOS_REGISTRO
    r = filas[0]
    assert r["tipo"] == "tropia" and r["origen"] == "automatico_desviacion"
    assert float(r["desv_horizontal_mm"]) < 0 and float(r["desv_horizontal_grados"]) < 0
    assert float(r["desv_horizontal_dp"]) < 0
    assert float(r["vergencia_mm"]) == pytest.approx(-3.0)
    assert r["distancia_est_cm"] != "" and r["iris_px"] != ""


def test_csv_bloqueado_deja_en_cola_y_reintenta(tmp_path, monkeypatch):
    c = informe.CsvAppend(str(tmp_path / "x.csv"), ["a"])
    real_open = open

    def bloqueado(*a, **k):
        raise PermissionError

    monkeypatch.setattr("builtins.open", bloqueado)
    assert c.agregar({"a": 1}) is False and len(c.cola) == 1
    monkeypatch.setattr("builtins.open", real_open)
    assert c.agregar({"a": 2}) is True and c.cola == []
    with open(tmp_path / "x.csv", encoding="utf-8-sig") as f:
        assert f.read().split() == ["a", "1", "2"]


def test_cerrar_genera_resumen_incidencias_y_grafica(tmp_path):
    ses, t = sesion_con_desviacion()
    reg = informe.Registro(str(tmp_path), ses.cfg)
    img = np.zeros((20, 20, 3), np.uint8)
    reg.guardar_captura(img, img, ses, "automatico_desviacion", t)
    t, _ = correr(ses, None, 150, t, motivo="cabeza girada")
    t, _ = correr(ses, 0.0, 5, t)
    reg.cerrar(ses, t)

    with open(tmp_path / "Informe" / "resumen.csv", encoding="utf-8-sig", newline="") as f:
        resumen = {k: v for k, v in csv.reader(f, delimiter=";")}
    assert resumen["capturas_total"] == "1"
    assert resumen["capturas_tropia"] == "1" and resumen["capturas_tropia_oi"] + "" in ("1",) or \
        resumen["capturas_tropia_od"] == "1"
    assert resumen["sin_vista_incidencias"] == "1"
    assert float(resumen["desviacion_media_mm"]) == pytest.approx(3.0, abs=0.1)
    assert resumen["calibrado"] == "no"
    assert (tmp_path / "Informe" / "incidencias.csv").exists()
    assert (tmp_path / "Informe" / "grafica_vergencia.png").stat().st_size > 1000


# ----------------------------------------------------------------- validación de config
@pytest.mark.parametrize("clave,valor", [
    ("ventana_vivo", 0), ("ventana_vivo", 20.5), ("frames_persistencia", 0), ("camara", -1),
    ("camara", 1.5), ("fov_horizontal_grados", 0), ("fov_horizontal_grados", float("nan")),
    ("duracion_medicion_s", 0), ("segundos_sin_vista", -3), ("resolucion", ["a", "b"]),
    ("resolucion", [-1, 0]), ("resolucion", [1280.5, 960]),
])
def test_config_fuera_de_rango_usa_defecto(tmp_path, clave, valor):
    ruta = tmp_path / "c.json"
    ruta.write_text(json.dumps({clave: valor}), encoding="utf-8")   # json admite NaN
    assert config.cargar(str(ruta))[clave] == config.DEFECTO[clave]


@pytest.mark.parametrize("umbral,valor", [("horizontal_mm", -1), ("vertical_mm", 0), ("apertura_min", 5),
                                          ("giro_max", 0)])
def test_config_umbral_fuera_de_rango_usa_defecto(tmp_path, umbral, valor):
    ruta = tmp_path / "c.json"
    ruta.write_text(json.dumps({"umbrales": {umbral: valor}}), encoding="utf-8")
    assert config.cargar(str(ruta))["umbrales"][umbral] == config.DEFECTO["umbrales"][umbral]


def test_config_valores_validos_se_respetan_y_enteros_son_int(tmp_path):
    ruta = tmp_path / "c.json"
    ruta.write_text(json.dumps({"camara": 2.0, "ventana_vivo": 30, "resolucion": [640, 480]}), encoding="utf-8")
    cfg = config.cargar(str(ruta))
    assert cfg["camara"] == 2 and isinstance(cfg["camara"], int)
    assert cfg["ventana_vivo"] == 30 and cfg["resolucion"] == [640, 480]


def test_calibracion_fuera_de_rango_se_ignora(tmp_path):
    ruta = tmp_path / "cal.json"
    ruta.write_text(json.dumps({"horizontal_mm": -5, "vertical_mm": 1, "refijacion_mm": 1,
                                "apertura_min": 0.18, "giro_max": 0.2}), encoding="utf-8")
    assert config.cargar_calibracion(str(ruta)) is None


# ----------------------------------------------------------------- robustez de la máquina de estados
def test_s_se_ignora_fuera_del_modo_vivo():
    ses, t = Sesion(), 0.0
    ses.tecla(ord("m"), t)
    ses.tecla(ord("s"), t)
    assert ses.pendiente is None


def test_al_terminar_o_cancelar_una_prueba_se_descartan_las_muestras_previas():
    ses, t = Sesion(), 0.0
    t, _ = correr(ses, -3.0, 11, t)           # ventana con datos desviados, aún sin evento
    assert len(ses.vivo) == 11
    ses.tecla(ord("m"), t)
    ses.tecla(27, t)                          # ESC cancela
    assert ses.modo == "vivo" and len(ses.vivo) == 0 and ses.racha == 0
    t, _ = correr(ses, -3.0, 11, t)
    ses.tecla(ord("m"), t)
    t, _ = correr(ses, 0.0, 200, t)           # la medición termina sola
    assert ses.modo == "vivo" and ses.vivo[0].t > 0.03 * 12


def test_estados_aleatorios_no_fallan():
    rng = np.random.default_rng(0)
    ses, t = Sesion(), 0.0
    teclas = [ord(c) for c in "mckso i"] + [27, 32]
    for i in range(4000):
        t += 0.03
        if rng.random() < 0.02:
            ses.tecla(int(rng.choice(teclas)), t)
        r = rng.random()
        if r < 0.15:
            ses.procesar(None, t, str(rng.choice(["sin cara", "cabeza girada", "parpadeo / ojos no visibles"])))
        elif r < 0.2:
            ses.procesar(A.Muestra(t, (0.0, 0.0), None), t)       # un solo ojo válido
        else:
            ses.procesar(muestra_verg(t, float(rng.normal(-1.5, 2.0))), t)
        ses.pendiente = None
    assert ses.est.frames == 4000
