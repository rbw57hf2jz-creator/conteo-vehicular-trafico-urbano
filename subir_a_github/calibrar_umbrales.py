"""
Calibracion de los umbrales del nivel de trafico con la clasificacion manual.

Usa los valores que el programa ya guardo en resultados/<video>/trafico.csv
(vehiculos promedio y velocidad mediana de cada ventana de 10 s) y el
"Nivel final (consenso)" de la clasificacion manual (Excel de validacion).
Prueba una grilla de umbrales y elige la que mas coincide con la clasificacion
manual. Para estimar la exactitud de forma honesta se usa validacion cruzada
dejando un video fuera: se calibra con 3 videos y se evalua en el cuarto.

Uso:
    python calibrar_umbrales.py "ruta/al/excel_de_validacion.xlsx"
"""
import itertools
import json
import os
import sys

import numpy as np
import openpyxl
import pandas as pd

AQUI = os.path.dirname(os.path.abspath(__file__))
VIDEOS = {"9:00 a. m.": "09_00_am", "12:30 p. m.": "12_30_pm", "6:00 p. m.": "06_00_pm", "7:30 p. m.": "07_30_pm"}
CALZADAS = {"Hacia la cámara": "izquierda", "Alejándose": "derecha"}
NIVELES = ["Fluido", "Moderado", "Congestionado"]


def nivel(veh, vel, vl, vm, nmin):
    if veh < 1 or pd.isna(vel):
        return "Fluido"
    if vel < vl and veh >= nmin:
        return "Congestionado"
    if vel < vm:
        return "Moderado"
    return "Fluido"


def cargar(excel):
    ws = openpyxl.load_workbook(excel, data_only=True)["Clasificar"]
    manual = [r for r in ws.iter_rows(min_row=5, values_only=True) if r[0]]
    filas = []
    for horario, carpeta in VIDEOS.items():
        t = pd.read_csv(os.path.join(AQUI, "resultados", carpeta, "trafico.csv"))
        t = t[(t.fin_s - t.inicio_s) >= 5]  # se excluye la ultima ventana (< 1 s)
        for calzada_txt, calzada in CALZADAS.items():
            prog = t[t.calzada == calzada].reset_index(drop=True)
            man = [r for r in manual if r[0] == horario and r[1] == calzada_txt]
            assert len(prog) == len(man) == 12, (horario, calzada_txt, len(prog), len(man))
            for i in range(12):
                filas.append({"horario": horario, "calzada": calzada_txt,
                              "inicio_s": prog.inicio_s[i], "fin_s": prog.fin_s[i],
                              "vehiculos": prog.vehiculos_promedio[i], "velocidad": prog.velocidad_mediana[i],
                              "programa_inicial": prog.nivel[i], "manual": man[i][8]})
    return pd.DataFrame(filas)


def exactitud(df, u):
    pred = [nivel(v, s, *u) for v, s in zip(df.vehiculos, df.velocidad)]
    return float(np.mean(np.array(pred) == df.manual.values))


def mejor(df, grilla, inicial):
    # mayor exactitud; en empate, la mas cercana a los umbrales iniciales
    return max(grilla, key=lambda u: (round(exactitud(df, u), 6),
                                      -abs(u[0] - inicial[0]) - abs(u[1] - inicial[1]) - abs(u[2] - inicial[2]) / 10))


def matriz(real, pred):
    m = pd.crosstab(pd.Categorical(real, NIVELES), pd.Categorical(pred, NIVELES),
                    rownames=["Manual"], colnames=["Programa"], dropna=False)
    m["Total"] = m.sum(axis=1)
    m.loc["Total"] = m.sum()
    return m


def main():
    excel = sys.argv[1]
    cfg_path = os.path.join(AQUI, "config.json")
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    ct = cfg["trafico"]
    inicial = (ct["velocidad_lenta"], ct["velocidad_media"], ct["min_vehiculos_congestion"])

    df = cargar(excel)
    grilla = [(round(float(vl), 2), round(float(vm), 2), n)
              for vl, vm, n in itertools.product(np.arange(0.2, 1.51, 0.05), np.arange(0.5, 3.01, 0.05), range(2, 13))
              if vl < vm]

    # validacion cruzada dejando un video fuera
    cv = []
    for horario in VIDEOS:
        entren, prueba = df[df.horario != horario], df[df.horario == horario]
        u = mejor(entren, grilla, inicial)
        cv.append({"video_evaluado": horario, "umbrales_calibrados_con_los_otros_3": u,
                   "exactitud_inicial_%": round(100 * float(np.mean(prueba.programa_inicial == prueba.manual)), 1),
                   "exactitud_calibrada_%": round(100 * exactitud(prueba, u), 1)})
    cv = pd.DataFrame(cv)
    pred_cv = []
    for horario in VIDEOS:
        u = cv.loc[cv.video_evaluado == horario, "umbrales_calibrados_con_los_otros_3"].iloc[0]
        sub = df[df.horario == horario]
        pred_cv += [nivel(v, s, *u) for v, s in zip(sub.vehiculos, sub.velocidad)]
    df["programa_validacion_cruzada"] = pred_cv

    final = mejor(df, grilla, inicial)
    df["programa_calibrado"] = [nivel(v, s, *final) for v, s in zip(df.vehiculos, df.velocidad)]

    # exactitud inicial con los niveles que dio el programa (los del Excel de validacion)
    acc_ini = float(np.mean(df.programa_inicial == df.manual))
    acc_cv = float(np.mean(df.programa_validacion_cruzada == df.manual))
    acc_fin = exactitud(df, final)

    print("Umbrales iniciales  (lenta, media, min_veh):", inicial, f"-> exactitud {100*acc_ini:.1f} %")
    print("Umbrales calibrados (lenta, media, min_veh):", final, f"-> exactitud {100*acc_fin:.1f} % (sobre los mismos 96 intervalos)")
    print(f"Exactitud con validacion cruzada (dejando un video fuera): {100*acc_cv:.1f} %")
    print(cv.to_string(index=False))

    salida = os.path.join(AQUI, "resultados", "calibracion_umbrales.xlsx")
    with pd.ExcelWriter(salida) as w:
        pd.DataFrame([
            ["Velocidad lenta (largos/s)", inicial[0], final[0]],
            ["Velocidad media (largos/s)", inicial[1], final[1]],
            ["Mínimo de vehículos para congestión", inicial[2], final[2]],
            ["Exactitud sobre los 96 intervalos (%)", round(100 * acc_ini, 1), round(100 * acc_fin, 1)],
            ["Exactitud con validación cruzada, dejando un video fuera (%)", round(100 * acc_ini, 1), round(100 * acc_cv, 1)],
        ], columns=["", "Inicial", "Calibrado"]).to_excel(w, sheet_name="resumen", index=False)
        cv.assign(umbrales_calibrados_con_los_otros_3=cv.umbrales_calibrados_con_los_otros_3.astype(str)) \
          .to_excel(w, sheet_name="validacion_cruzada", index=False)
        matriz(df.manual, df.programa_inicial).to_excel(w, sheet_name="matriz_inicial")
        matriz(df.manual, df.programa_calibrado).to_excel(w, sheet_name="matriz_calibrada")
        matriz(df.manual, df.programa_validacion_cruzada).to_excel(w, sheet_name="matriz_validacion_cruzada")
        fila = 0
        for horario in VIDEOS:
            sub = df[df.horario == horario]
            for nombre, col in [("inicial", "programa_inicial"), ("calibrado", "programa_calibrado")]:
                pd.DataFrame([[f"{horario} – umbrales {nombre} – exactitud "
                               f"{100*np.mean(sub[col]==sub.manual):.1f} %"]]).to_excel(
                    w, sheet_name="matrices_por_horario", startrow=fila, index=False, header=False)
                matriz(sub.manual, sub[col]).to_excel(w, sheet_name="matrices_por_horario", startrow=fila + 1)
                fila += 8
        df.to_excel(w, sheet_name="intervalos", index=False)
    print("Guardado:", salida)

    if "--aplicar" in sys.argv:
        ct["velocidad_lenta"], ct["velocidad_media"], ct["min_vehiculos_congestion"] = final[0], final[1], int(final[2])
        txt = open(cfg_path, encoding="utf-8").read()
        import re
        txt = re.sub(r'"velocidad_lenta": [0-9.]+', f'"velocidad_lenta": {final[0]}', txt)
        txt = re.sub(r'"velocidad_media": [0-9.]+', f'"velocidad_media": {final[1]}', txt)
        txt = re.sub(r'"min_vehiculos_congestion": [0-9]+', f'"min_vehiculos_congestion": {int(final[2])}', txt)
        open(cfg_path, "w", encoding="utf-8").write(txt)
        print("config.json actualizado.")


if __name__ == "__main__":
    main()
