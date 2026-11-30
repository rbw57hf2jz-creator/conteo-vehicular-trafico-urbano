# Sistema de conteo y clasificación vehicular para el monitoreo del tráfico urbano

Proyecto final – Inteligencia Artificial Aplicada (Universidad de Lima, 2026-2) · ODS 11.

El programa procesa videos de tráfico y, para cada uno:

1. **Detecta** autos, motos, buses y camiones con **YOLO11** (modelo `yolo11n.pt` preentrenado en COCO, sin reentrenamiento).
2. **Sigue** cada vehículo entre fotogramas con **ByteTrack**, asignándole un ID.
3. **Cuenta** cada vehículo una sola vez cuando cruza una **línea virtual**, registrando su clase y su **sentido** (hacia la cámara / alejándose).
4. **Mide el nivel de tráfico** de cada calzada (Fluido / Moderado / Congestionado) a partir de la densidad de vehículos y su velocidad aparente.

> El código fue desarrollado con apoyo de herramientas de IA (permitido por las bases del curso, sección 8).

> Los videos (originales y anotados) no están en este repositorio por su tamaño; están en Google Drive (enlace en el Anexo 01 del informe). Para ejecutar el programa, colocar los videos originales en la carpeta superior al repositorio, como indica `config.json`.

## Requisitos

- Windows 10/11, Python 3.10 – 3.12.
- Recomendado: GPU NVIDIA (probado con GTX 1050, 3 GB). Sin GPU funciona en CPU, pero mucho más lento.

## Instalación

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

(Sin GPU NVIDIA: `pip install torch torchvision` y luego `pip install -r requirements.txt`.)

La primera ejecución descarga automáticamente los pesos `yolo11n.pt` (~6 MB).

## Ejecución

Los videos deben estar en la carpeta superior (`../9_00 am.mov`, etc.; las rutas se configuran en `config.json`). Procesar los 4 videos toma unos 16 minutos con una GTX 1050.

### Opción A: Jupyter Notebook

```powershell
cd conteo_vehicular
python -m notebook conteo_vehicular.ipynb
```

Ejecutar las celdas en orden (*Run → Run All Cells*). El notebook procesa los videos y muestra el resumen general, los videos anotados, los conteos y el nivel de tráfico.

Para procesar solo un video o hacer una prueba, en una celda:

```python
cv.procesar(["06_00_pm"])                # un solo video
cv.procesar(["06_00_pm"], segundos=15)   # prueba rápida (se guarda en pruebas/)
```

### Opción B: terminal

```powershell
cd conteo_vehicular
python contar_vehiculos.py                    # procesa los 4 videos
python contar_vehiculos.py --video 12_30_pm   # solo un video
python contar_vehiculos.py --segundos 15      # prueba rápida con los primeros 15 s (se guarda en pruebas/)
python contar_vehiculos.py --mostrar          # muestra el video mientras procesa (ESC para salir)
```

Las pruebas con `--segundos` se guardan en `pruebas/` para no reemplazar los resultados completos de `resultados/`.

## Resultados (`resultados/`)

| Archivo | Contenido |
|---|---|
| `<video>/<video>_anotado.mp4` | Video con recuadros, ID y clase de cada vehículo, la línea de conteo, contadores por clase y sentido, y el nivel de tráfico en vivo de cada calzada. |
| `<video>/resumen.csv` | Conteo final por clase y sentido. |
| `<video>/eventos.csv` | Cada cruce de la línea: tiempo, ID, clase, sentido. |
| `<video>/trafico.csv` | Cada 10 s y por calzada: vehículos promedio, velocidad mediana, flujo (veh/min) y nivel de tráfico. |
| `resumen_general.csv` | Comparación de los 4 horarios: conteos por clase y sentido, vehículos por minuto, % del tiempo en cada nivel y nivel predominante. |

## Cómo funciona

**Detección (YOLO11).** Se analizan 15 fotogramas por segundo (de los videos de 60 fps se toma uno de cada cuatro); cada uno se pasa a YOLO11 con `imgsz=640` y confianza mínima `0.35`. Solo se conservan las clases COCO 2 (car), 3 (motorcycle), 5 (bus) y 7 (truck).

**Seguimiento (ByteTrack).** `model.track(..., tracker="bytetrack.yaml", persist=True)` mantiene el ID de cada vehículo. La clase final de un ID es la más frecuente a lo largo de su trayectoria (voto mayoritario), lo que reduce cambios auto↔camión entre fotogramas.

**Conteo con línea virtual.** Para cada ID se toma el punto inferior central del recuadro (donde toca la pista). Si el segmento entre su posición anterior y la actual corta la línea de conteo, se cuenta una vez. El signo del producto cruz indica de qué lado venía, es decir, el sentido.

**Nivel de tráfico.** Por calzada (izquierda / derecha del separador central, `x_separador`) y solo en la zona de la vía (`zona_y_min`):

- *Densidad*: número promedio de vehículos presentes.
- *Velocidad aparente*: desplazamiento del vehículo en 1 s dividido entre el alto de su recuadro ("largos de vehículo por segundo"), lo que compensa la perspectiva (los autos lejanos se ven pequeños y se mueven pocos píxeles).

- *Flujo*: vehículos que cruzan la línea por minuto. Se reporta en `trafico.csv` como dato complementario; no interviene en la regla.

Cada 10 s se calcula un nivel por calzada (12 ventanas por video; el resto final de menos de 5 s no se reporta).

| Nivel | Regla, en este orden (umbrales en `config.json` → `trafico`) |
|---|---|
| Fluido | menos de 1 vehículo promedio, o sin velocidad medible |
| Congestionado | velocidad < `velocidad_lenta` (0,45) **y** vehículos ≥ `min_vehiculos_congestion` (6) |
| Moderado | velocidad < `velocidad_media` (0,95) |
| Fluido | en cualquier otro caso (velocidad ≥ 0,95) |

### Calibración de los umbrales

Los umbrales iniciales (0,6 / 1,5 / 6) se ajustaron con la clasificación manual del grupo (`validacion/validacion_clasificacion.xlsx`, 96 intervalos de 10 s):

```powershell
python calibrar_umbrales.py validacion\validacion_clasificacion.xlsx           # solo calcula
python calibrar_umbrales.py validacion\validacion_clasificacion.xlsx --aplicar # además actualiza config.json
```

El script prueba una grilla de umbrales sobre los valores guardados en `trafico.csv` y elige la combinación con mayor exactitud. Para estimar la exactitud sin sesgo usa validación cruzada dejando un video fuera. El detalle queda en `resultados/calibracion_umbrales.xlsx`. Los CSV obtenidos con los umbrales iniciales se guardaron en `resultados_umbrales_iniciales/`.

Nota: el script toma como "programa inicial" el nivel guardado en `trafico.csv`; si se vuelve a ejecutar después de reprocesar, ese nivel ya es el calibrado.

## Configuración (`config.json`)

- `linea`: dos puntos en coordenadas relativas (0–1) del ancho y alto del video, trazados de izquierda a derecha.
- `x_separador`: posición relativa del separador central entre las dos calzadas.
- `modelo`, `imgsz`, `fps_procesamiento`: se eligieron `yolo11n.pt`, 640 y 15 fps por velocidad. Con `yolo11s.pt`, 960 y 30 fps se detectan mejor los vehículos lejanos, pero el procesamiento tarda el doble.
