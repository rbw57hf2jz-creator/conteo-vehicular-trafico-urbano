"""
Sistema de conteo y clasificacion vehicular para el monitoreo del trafico urbano.

Pipeline por video:
  1. YOLO11 (preentrenado en COCO) detecta autos, motos, buses y camiones en cada fotograma.
  2. ByteTrack asigna un ID a cada vehiculo y lo sigue entre fotogramas.
  3. Cuando el punto inferior-central del recuadro de un ID cruza la linea virtual,
     el vehiculo se cuenta una sola vez, con su clase y su sentido.
  4. En ventanas de tiempo se mide, para cada calzada, la densidad (vehiculos en la via)
     y la velocidad aparente de los vehiculos, y se clasifica el trafico en
     Fluido / Moderado / Congestionado.

Uso:
  python contar_vehiculos.py                  # procesa los 4 videos de config.json
  python contar_vehiculos.py --video 09_00_am # solo un video
  python contar_vehiculos.py --segundos 15    # solo los primeros 15 s (prueba rapida, se guarda en pruebas/)
  python contar_vehiculos.py --mostrar        # muestra la ventana mientras procesa
"""

import argparse
import csv
import json
import os
import statistics
import time
from collections import Counter, defaultdict, deque

import cv2
import torch
from ultralytics import YOLO

AQUI = os.path.dirname(os.path.abspath(__file__))

COLORES_CLASE = {  # BGR
    "Auto": (255, 170, 0),
    "Moto": (0, 200, 255),
    "Bus": (0, 140, 255),
    "Camion": (240, 90, 240),
}
COLORES_NIVEL = {
    "Fluido": (60, 180, 60),
    "Moderado": (0, 200, 255),
    "Congestionado": (40, 40, 230),
}
NIVELES = ["Fluido", "Moderado", "Congestionado"]


# ----------------------------------------------------------------------------
# Geometria de la linea virtual
# ----------------------------------------------------------------------------
def lado(p1, p2, punto):
    """Producto cruz: >0 si el punto esta debajo de la linea (trazada de izq. a der.), <0 si esta arriba."""
    return (p2[0] - p1[0]) * (punto[1] - p1[1]) - (p2[1] - p1[1]) * (punto[0] - p1[0])


def cruza_segmento(a, b, p1, p2):
    """True si el segmento a->b (movimiento del vehiculo) corta al segmento p1->p2 (linea de conteo)."""
    d1, d2 = lado(p1, p2, a), lado(p1, p2, b)
    d3, d4 = lado(a, b, p1), lado(a, b, p2)
    return (d1 * d2 < 0) and (d3 * d4 <= 0)


# ----------------------------------------------------------------------------
# Nivel de trafico
# ----------------------------------------------------------------------------
def nivel_trafico(vehiculos_prom, velocidad_mediana, cfg_t):
    """
    vehiculos_prom: vehiculos promedio presentes en la calzada (densidad).
    velocidad_mediana: velocidad aparente en "largos de vehiculo por segundo"
                       (desplazamiento / alto del recuadro), lo que compensa la perspectiva.
    """
    if vehiculos_prom < 1 or velocidad_mediana is None:
        return "Fluido"
    if velocidad_mediana < cfg_t["velocidad_lenta"] and vehiculos_prom >= cfg_t["min_vehiculos_congestion"]:
        return "Congestionado"
    if velocidad_mediana < cfg_t["velocidad_media"]:
        return "Moderado"
    return "Fluido"


class MedidorTrafico:
    """Acumula densidad y velocidad por calzada, en ventanas fijas y en una ventana movil (en vivo)."""

    def __init__(self, calzadas, ventana_s, fps, cfg_t):
        self.calzadas = calzadas
        self.ventana_s = ventana_s
        self.cfg_t = cfg_t
        self.vivo = {c: deque(maxlen=max(1, int(3 * fps))) for c in calzadas}  # ultimos 3 s
        self.reset_ventana(0.0)
        self.filas = []

    def reset_ventana(self, t_inicio):
        self.t_inicio = t_inicio
        self.n_frames = 0
        self.suma_veh = {c: 0 for c in self.calzadas}
        self.velocidades = {c: [] for c in self.calzadas}
        self.cruces = {c: 0 for c in self.calzadas}

    def agregar_frame(self, conteo, velocidades):
        self.n_frames += 1
        for c in self.calzadas:
            self.suma_veh[c] += conteo[c]
            self.velocidades[c].extend(velocidades[c])
            med = statistics.median(velocidades[c]) if velocidades[c] else None
            self.vivo[c].append((conteo[c], med))

    def agregar_cruce(self, calzada):
        self.cruces[calzada] += 1

    def nivel_vivo(self, calzada):
        datos = self.vivo[calzada]
        if not datos:
            return "Fluido"
        prom = sum(d[0] for d in datos) / len(datos)
        vels = [d[1] for d in datos if d[1] is not None]
        return nivel_trafico(prom, statistics.median(vels) if vels else None, self.cfg_t)

    def cerrar_ventana(self, t_fin, final=False):
        if self.n_frames == 0:
            return
        dur = max(t_fin - self.t_inicio, 1e-6)
        if final and dur < self.ventana_s / 2:
            # el resto al final del video (menos de la mitad de una ventana) no se reporta
            return
        for c in self.calzadas:
            prom = self.suma_veh[c] / self.n_frames
            vel = statistics.median(self.velocidades[c]) if self.velocidades[c] else None
            self.filas.append({
                "inicio_s": round(self.t_inicio, 1),
                "fin_s": round(t_fin, 1),
                "calzada": c,
                "vehiculos_promedio": round(prom, 3),
                "velocidad_mediana": round(vel, 4) if vel is not None else "",
                "flujo_veh_min": round(self.cruces[c] * 60.0 / dur, 1),
                "nivel": nivel_trafico(prom, vel, self.cfg_t),
            })
        self.reset_ventana(t_fin)


# ----------------------------------------------------------------------------
# Dibujo
# ----------------------------------------------------------------------------
def texto(img, txt, org, escala=0.55, color=(255, 255, 255), grosor=1):
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), grosor + 2, cv2.LINE_AA)
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor, cv2.LINE_AA)


def dibujar_panel(img, conteos, sentidos, clases, niveles, calzadas_nombres, t):
    x0, y0 = 10, 10
    ancho, alto = 360, 40 + 22 * (len(clases) + 2) + 30 * len(niveles)
    capa = img.copy()
    cv2.rectangle(capa, (x0, y0), (x0 + ancho, y0 + alto), (20, 20, 20), -1)
    cv2.addWeighted(capa, 0.65, img, 0.35, 0, img)

    y = y0 + 22
    texto(img, f"t = {t:6.1f} s", (x0 + 8, y), 0.5, (200, 200, 200))
    y += 24
    col1, col2, col3 = x0 + 8, x0 + 150, x0 + 260
    texto(img, "Clase", (col1, y), 0.5, (200, 200, 200))
    texto(img, sentidos[0][:12], (col2, y), 0.45, (200, 200, 200))
    texto(img, sentidos[1][:12], (col3, y), 0.45, (200, 200, 200))
    for clase in clases:
        y += 22
        texto(img, clase, (col1, y), 0.55, COLORES_CLASE[clase])
        texto(img, str(conteos[(clase, sentidos[0])]), (col2, y), 0.55)
        texto(img, str(conteos[(clase, sentidos[1])]), (col3, y), 0.55)
    y += 22
    tot0 = sum(conteos[(c, sentidos[0])] for c in clases)
    tot1 = sum(conteos[(c, sentidos[1])] for c in clases)
    texto(img, f"TOTAL ({tot0 + tot1})", (col1, y), 0.55, (255, 255, 255), 2)
    texto(img, str(tot0), (col2, y), 0.55, (255, 255, 255), 2)
    texto(img, str(tot1), (col3, y), 0.55, (255, 255, 255), 2)

    for calzada, nivel in niveles.items():
        y += 30
        texto(img, f"{calzadas_nombres[calzada][:16]}:", (col1, y), 0.5, (200, 200, 200))
        (w, h), _ = cv2.getTextSize(nivel, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(img, (col2 + 20, y - h - 5), (col2 + 30 + w, y + 5), COLORES_NIVEL[nivel], -1)
        cv2.putText(img, nivel, (col2 + 25, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)


# ----------------------------------------------------------------------------
# Procesamiento de un video
# ----------------------------------------------------------------------------
def abrir_writer(ruta, fps, tam):
    # 1) H.264 con el codificador de Windows (Media Foundation): se reproduce en cualquier PC.
    # 2) Respaldo: MPEG-4 con el backend por defecto (se abre con VLC).
    intentos = [(cv2.CAP_MSMF, "avc1"), (cv2.CAP_ANY, "mp4v")] if os.name == "nt" else [(cv2.CAP_ANY, "mp4v")]
    for backend, codec in intentos:
        w = cv2.VideoWriter(ruta, backend, cv2.VideoWriter_fourcc(*codec), fps, tam)
        if w.isOpened():
            return w
    raise RuntimeError("No se pudo crear el video de salida")


def procesar_video(cfg, vcfg, modelo, dispositivo, max_segundos=None, mostrar=False, salida="resultados"):
    ruta = os.path.normpath(os.path.join(AQUI, vcfg["archivo"]))
    nombre = vcfg["nombre"]
    carpeta = os.path.join(AQUI, salida, nombre)
    os.makedirs(carpeta, exist_ok=True)

    cap = cv2.VideoCapture(ruta)
    if not cap.isOpened():
        raise FileNotFoundError(f"No se pudo abrir el video: {ruta}")
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30
    total_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    paso = max(1, round(fps_src / cfg["fps_procesamiento"]))  # 60 fps -> se procesa 1 de cada 2
    fps = fps_src / paso
    total = total_src // paso
    if max_segundos:
        total = min(total, int(max_segundos * fps))

    clases = list(cfg["clases_coco"].values())
    ids_coco = [int(k) for k in cfg["clases_coco"]]
    sentidos = [cfg["nombres_sentido"]["bajando"], cfg["nombres_sentido"]["subiendo"]]
    calzadas_nombres = cfg["nombres_calzada"]
    calzadas = list(calzadas_nombres)
    cfg_t = cfg["trafico"]

    p1 = (vcfg["linea"][0][0] * W, vcfg["linea"][0][1] * H)
    p2 = (vcfg["linea"][1][0] * W, vcfg["linea"][1][1] * H)
    x_sep = vcfg["x_separador"] * W
    y_zona = cfg_t["zona_y_min"] * H

    escala = cfg["ancho_video_salida"] / W
    tam_salida = (cfg["ancho_video_salida"], int(H * escala))
    writer = abrir_writer(os.path.join(carpeta, f"{nombre}_anotado.mp4"), fps, tam_salida)

    historia = {}  # id -> estado del vehiculo
    conteos = Counter()
    eventos = []
    medidor = MedidorTrafico(calzadas, cfg_t["ventana_segundos"], fps, cfg_t)

    print(f"\n=== {nombre}: {W}x{H} @ {fps_src:.1f} fps -> se procesan {total} fotogramas a {fps:.1f} fps ===")
    t_ini = time.time()
    i = 0
    while i < total:
        for _ in range(paso - 1):
            cap.grab()
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps

        res = modelo.track(frame, persist=True, tracker="bytetrack.yaml", classes=ids_coco,
                           conf=cfg["confianza"], imgsz=cfg["imgsz"], device=dispositivo,
                           verbose=False)[0]

        salida = cv2.resize(frame, tam_salida, interpolation=cv2.INTER_AREA)
        conteo_frame = {c: 0 for c in calzadas}
        vel_frame = {c: [] for c in calzadas}

        if res.boxes is not None and res.boxes.id is not None:
            cajas = res.boxes.xyxy.cpu().numpy()
            ids = res.boxes.id.int().cpu().tolist()
            cls = res.boxes.cls.int().cpu().tolist()
            for (x1, y1, x2, y2), tid, c in zip(cajas, ids, cls):
                clase_det = cfg["clases_coco"][str(c)]
                punto = ((x1 + x2) / 2, y2)  # centro inferior (contacto con la pista)
                alto = max(y2 - y1, 1.0)
                calzada = calzadas[0] if punto[0] < x_sep else calzadas[1]

                est = historia.get(tid)
                if est is None:
                    est = historia[tid] = {"clases": Counter(), "contado": False,
                                           "prev": None, "pos": deque(maxlen=int(fps))}
                est["clases"][clase_det] += 1
                clase = est["clases"].most_common(1)[0][0]  # clase por voto mayoritario

                # --- conteo por cruce de linea ---
                if est["prev"] is not None and not est["contado"] and cruza_segmento(est["prev"], punto, p1, p2):
                    sentido = sentidos[0] if lado(p1, p2, punto) > 0 else sentidos[1]
                    est["contado"] = True
                    conteos[(clase, sentido)] += 1
                    medidor.agregar_cruce(calzada)
                    eventos.append({"tiempo_s": round(t, 2), "id": tid, "clase": clase,
                                    "sentido": sentido, "calzada": calzada})
                est["prev"] = punto

                # --- velocidad aparente (largos de vehiculo por segundo) ---
                est["pos"].append((t, punto, alto))
                if punto[1] >= y_zona:
                    conteo_frame[calzada] += 1
                    t0, pt0, h0 = est["pos"][0]
                    if t - t0 >= 0.5:
                        dist = ((punto[0] - pt0[0]) ** 2 + (punto[1] - pt0[1]) ** 2) ** 0.5
                        vel_frame[calzada].append(dist / ((alto + h0) / 2) / (t - t0))

                # --- dibujo ---
                color = COLORES_CLASE[clase]
                if est["contado"]:
                    color = tuple(int(v * 0.6) for v in color)
                a = (int(x1 * escala), int(y1 * escala))
                b = (int(x2 * escala), int(y2 * escala))
                cv2.rectangle(salida, a, b, color, 2)
                texto(salida, f"{tid} {clase}", (a[0], max(a[1] - 5, 12)), 0.45, color)

        medidor.agregar_frame(conteo_frame, vel_frame)
        if t + 1 / fps - medidor.t_inicio >= cfg_t["ventana_segundos"] - 1e-6:
            medidor.cerrar_ventana(t + 1 / fps)

        # linea de conteo
        cv2.line(salida, (int(p1[0] * escala), int(p1[1] * escala)),
                 (int(p2[0] * escala), int(p2[1] * escala)), (0, 255, 255), 2)
        niveles = {c: medidor.nivel_vivo(c) for c in calzadas}
        dibujar_panel(salida, conteos, sentidos, clases, niveles, calzadas_nombres, t)
        writer.write(salida)

        if mostrar:
            cv2.imshow("Conteo vehicular", salida)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC para salir
                break

        i += 1
        if i % max(1, total // 20) == 0:
            vel = i / (time.time() - t_ini)
            print(f"  {100 * i / total:5.1f}%  ({vel:.1f} fps, faltan ~{(total - i) / vel / 60:.1f} min)")

    medidor.cerrar_ventana(i / fps, final=True)
    cap.release()
    writer.release()
    if mostrar:
        cv2.destroyAllWindows()

    duracion = i / fps
    guardar_resultados(carpeta, nombre, eventos, conteos, medidor.filas, clases, sentidos)
    print(f"  Listo en {(time.time() - t_ini) / 60:.1f} min. Total contado: {sum(conteos.values())}")
    return resumen_video(nombre, duracion, conteos, medidor.filas, clases, sentidos, calzadas_nombres)


# ----------------------------------------------------------------------------
# Salidas CSV
# ----------------------------------------------------------------------------
def escribir_csv(ruta, filas, columnas):
    with open(ruta, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=columnas)
        w.writeheader()
        w.writerows(filas)


def guardar_resultados(carpeta, nombre, eventos, conteos, filas_trafico, clases, sentidos):
    escribir_csv(os.path.join(carpeta, "eventos.csv"), eventos,
                 ["tiempo_s", "id", "clase", "sentido", "calzada"])
    filas = []
    for c in clases + ["TOTAL"]:
        fila = {"clase": c}
        for s in sentidos:
            fila[s] = sum(conteos[(x, s)] for x in clases) if c == "TOTAL" else conteos[(c, s)]
        fila["total"] = sum(fila[s] for s in sentidos)
        filas.append(fila)
    escribir_csv(os.path.join(carpeta, "resumen.csv"), filas, ["clase"] + sentidos + ["total"])
    escribir_csv(os.path.join(carpeta, "trafico.csv"), filas_trafico,
                 ["inicio_s", "fin_s", "calzada", "vehiculos_promedio", "velocidad_mediana",
                  "flujo_veh_min", "nivel"])


def resumen_video(nombre, duracion, conteos, filas_trafico, clases, sentidos, calzadas_nombres):
    minutos = max(duracion / 60, 1e-6)
    fila = {"video": nombre, "duracion_s": round(duracion, 1)}
    for c in clases:
        fila[c] = sum(conteos[(c, s)] for s in sentidos)
    for s in sentidos:
        fila[f"total {s}"] = sum(conteos[(c, s)] for c in clases)
    fila["total"] = sum(conteos.values())
    fila["veh_por_min"] = round(fila["total"] / minutos, 1)
    for calzada, etiqueta in calzadas_nombres.items():
        niveles = [f["nivel"] for f in filas_trafico if f["calzada"] == calzada]
        n = max(len(niveles), 1)
        for nivel in NIVELES:
            fila[f"% {nivel} ({etiqueta})"] = round(100 * niveles.count(nivel) / n, 1)
        fila[f"nivel predominante ({etiqueta})"] = Counter(niveles).most_common(1)[0][0] if niveles else ""
    return fila


# ----------------------------------------------------------------------------
def cargar_config(ruta=os.path.join(AQUI, "config.json")):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def procesar(videos=None, segundos=None, mostrar=False, salida=None, config=None):
    """
    Procesa uno o varios videos. Se puede llamar desde la terminal (main) o desde Jupyter.
      videos:   lista de nombres de config.json (ej. ["06_00_pm"]); None = todos.
      segundos: procesar solo los primeros N segundos (prueba rapida).
      salida:   carpeta de resultados. Por defecto "resultados", o "pruebas" si se usa `segundos`,
                para no reemplazar los resultados completos con una prueba.
    Devuelve la lista de resumenes (una fila por video).
    """
    cfg = config or cargar_config()
    salida = salida or ("pruebas" if segundos else "resultados")
    if isinstance(videos, str):
        videos = [videos]

    dispositivo = 0 if torch.cuda.is_available() else "cpu"
    print("Dispositivo:", torch.cuda.get_device_name(0) if dispositivo == 0 else "CPU")

    lista = [v for v in cfg["videos"] if not videos or v["nombre"] in videos]
    if not lista:
        raise ValueError(f"No existen los videos {videos} en config.json")

    ruta_modelo = os.path.join(AQUI, cfg["modelo"])
    resumenes = []
    for v in lista:
        modelo = YOLO(ruta_modelo if os.path.exists(ruta_modelo) else cfg["modelo"])  # tracker nuevo por video
        resumenes.append(procesar_video(cfg, v, modelo, dispositivo, segundos, mostrar, salida))

    # Actualiza resumen_general.csv: reemplaza las filas de los videos procesados y conserva las demas
    ruta = os.path.join(AQUI, salida, "resumen_general.csv")
    filas = {}
    if os.path.exists(ruta):
        with open(ruta, encoding="utf-8-sig") as f:
            filas = {r["video"]: r for r in csv.DictReader(f)}
    filas.update({r["video"]: r for r in resumenes})
    orden = [v["nombre"] for v in cfg["videos"]]
    filas = sorted(filas.values(), key=lambda r: orden.index(r["video"]) if r["video"] in orden else 99)
    escribir_csv(ruta, filas, list(resumenes[0].keys()))
    print("\nResumen general guardado en", ruta)
    return resumenes


def main():
    ap = argparse.ArgumentParser(description="Conteo y clasificacion vehicular con YOLO11 + ByteTrack")
    ap.add_argument("--config", default=os.path.join(AQUI, "config.json"))
    ap.add_argument("--video", help="nombre del video en config.json (por defecto, todos)")
    ap.add_argument("--segundos", type=float, help="procesar solo los primeros N segundos (se guarda en 'pruebas')")
    ap.add_argument("--mostrar", action="store_true", help="mostrar la ventana mientras procesa")
    ap.add_argument("--salida", help="carpeta de resultados (por defecto 'resultados', o 'pruebas' con --segundos)")
    args = ap.parse_args()
    try:
        procesar([args.video] if args.video else None, args.segundos, args.mostrar, args.salida,
                 cargar_config(args.config))
    except ValueError as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
