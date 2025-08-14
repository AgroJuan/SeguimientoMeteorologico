# %% Imports
import os
import glob
import csv
import gc
import logging
import cv2
import numpy as np
import pandas as pd
import concurrent.futures
import matplotlib
# usar backend sin display para entornos headless (GH Actions)
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
from scipy.ndimage import label, convolve1d
import argparse

BANDA2_DIR  = r"C:\Users\Juan Camilo\CONESTUDIOS\Interventoria Catastro Cartografia - Imagenes GOES\2025-08-06"  # carpeta raíz que contiene subcarpetas YYYY-MM-DD o YYYYMMDD
MASCARA_DIR = r"C:\Users\Juan Camilo\CONESTUDIOS\Interventoria Catastro Cartografia - Imagenes GOES\Mascaras"  # carpeta con máscaras .jpg
OUTPUT_DIR  = BANDA2_DIR  # donde se guardan resultados (se sincroniza a SharePoint)

RESOL_M = 500
UMBRAL_NUBE = 100

CLOUD_COVER_MAX      = 20
MIN_CLUSTER_AREA_HA  = 5000

INTERVALO_MIN = 10
MIN_VENTANA   = 9

ALTO_PX  = 900
ANCHO_PX = 900

ha_por_px = (RESOL_M ** 2) / 10000

HORA_INI, HORA_FIN = 8, 16
horas = [f"{h:02d}:{m:02d}" for h in range(HORA_INI, HORA_FIN) for m in range(0, 60, INTERVALO_MIN)]

# ajustar max_workers
DEFAULT_MAX_WORKERS =  min(os.cpu_count() or 4, 4)


# %% Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

# %% Funciones de procesamiento
def cargar_imagenes_paralelo(rutas, max_workers=DEFAULT_MAX_WORKERS):
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(cv2.imread, p, cv2.IMREAD_GRAYSCALE) for p in rutas]
        return [f.result() for f in futures]

def cargar_mascaras(mascara_dir, shape):
    mascaras = {}
    for fp in Path(mascara_dir).glob("*.jpg"):
        m = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)
        if m is None:
            logger.error(f"No se pudo cargar máscara: {fp}")
            continue
        if m.shape != shape:
            m = cv2.resize(m, shape[::-1], interpolation=cv2.INTER_NEAREST)
        _, mbin = cv2.threshold(m, 128, 1, cv2.THRESH_BINARY_INV)
        mascaras[fp.stem] = mbin.astype(bool)
    return mascaras

def frames_to_cluster_masks(frames, umbral_nube, min_cluster_px, mask_union):
    T, H, W = len(frames), *frames[0].shape
    valid = np.zeros((T,H,W), dtype=bool)
    for t, img in enumerate(frames):
        # ignorar fuera de ROI
        roi = mask_union
        img_roi = img.copy()
        img_roi[~roi] = 255
        # cluster de despejados
        mask_n = img_roi <= umbral_nube
        comp, ncomp = label(mask_n)
        for cid in range(1, ncomp+1):
            coords = (comp == cid)
            if coords.sum() >= min_cluster_px:
                valid[t][coords] = True
    return valid

def temporal_sliding_window(valid3d, min_frames):
    arr = valid3d.astype(int)
    kernel = np.ones(min_frames, dtype=int)
    summed = convolve1d(arr, kernel, axis=0, mode='constant', cval=0)
    return (summed >= min_frames)

def build_heatmap_by_cluster(frames, umbral_nube, min_cluster_px, min_frames, intervalo_min, mask_union):
    valid3d = frames_to_cluster_masks(frames, umbral_nube, min_cluster_px, mask_union)
    windows3d = temporal_sliding_window(valid3d, min_frames)
    count = windows3d.sum(axis=0)
    return count * (intervalo_min / 60.0)

def guardar_heatmap(heatmap, path, title="Disponibilidad", max_valor=None, mask_union=None):
    hm = heatmap.astype(float)
    if mask_union is not None:
        hm[~mask_union] = np.nan
    plt.figure(figsize=(10, 8))
    max_valor = max_valor or (np.nanmax(hm) if np.nanmax(hm)>0 else 1)
    cmap = plt.cm.hot
    cmap.set_bad(color='black')
    plt.imshow(hm, cmap=cmap, vmin=0, vmax=max_valor, interpolation='nearest')
    plt.colorbar(label='Horas válidas acumuladas')
    plt.title(title)
    plt.axis('off')
    plt.savefig(path, dpi=600, bbox_inches='tight')
    plt.close()
    logger.info(f"Heatmap guardado: {path}")

def procesar_dia(dia_dir):
    fecha = Path(dia_dir).name
    rutas = sorted(glob.glob(os.path.join(dia_dir, "*.jpg")))[:len(horas)]
    if not rutas:
        return [], []
    imgs = cargar_imagenes_paralelo(rutas, max_workers=DEFAULT_MAX_WORKERS)
    resultados, ventanas = [], []
    # combinada para detalle
    mask_comb = np.zeros((ALTO_PX, ANCHO_PX), dtype=bool)
    for m in regiones.values(): mask_comb |= m

    areas_por_region = {r: [] for r in regiones}
    for idx, img in enumerate(imgs):
        if img is None: continue
        hora = horas[idx]
        for region, mask in regiones.items():
            pix = img[mask]
            if pix.size == 0:
                pct, area, despejado = np.nan, 0, 0
            else:
                pct = 100 * (pix > UMBRAL_NUBE).sum() / pix.size
                area = (pix <= UMBRAL_NUBE).sum() * ha_por_px
                despejado = int(pct <= CLOUD_COVER_MAX and area >= MIN_CLUSTER_AREA_HA)
            resultados.append({
                "Fecha": fecha, "Hora": hora, "Región": region,
                "% nubes": round(pct,2), "Despejado": despejado,
                "Area_despejada_ha": round(area,2)
            })
            areas_por_region[region].append(area)

    df = pd.DataFrame(resultados)
    for region, areas in areas_por_region.items():
        df_reg = df[df['Región']==region]
        if df_reg.empty: continue
        start, count = None, 0
        for i, val in enumerate(df_reg['Despejado'].values):
            if val:
                count += 1
                if start is None: start = i
            else:
                if count >= MIN_VENTANA:
                    sub = df_reg.iloc[start:i]
                    ventanas.append({
                        "Fecha": fecha, "Región": region,
                        "Hora_inicio": sub['Hora'].iat[0],
                        "Hora_fin":    sub['Hora'].iat[-1],
                        "Duracion_min": count * INTERVALO_MIN
                    })
                start, count = None, 0
        if count >= MIN_VENTANA:
            sub = df_reg.iloc[start:]
            ventanas.append({
                "Fecha": fecha, "Región": region,
                "Hora_inicio": sub['Hora'].iat[0],
                "Hora_fin":    sub['Hora'].iat[-1],
                "Duracion_min": count * INTERVALO_MIN
            })
    return resultados, ventanas

def plot_best_windows_bar(df_ventanas: pd.DataFrame, output_dir: str):
    import seaborn as sns
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mtick
    import os

    # Parsear fechas y calcular duración en horas
    df_ventanas["Fecha"] = pd.to_datetime(df_ventanas["Fecha"], format="%Y%m%d")
    df_ventanas["Duración_horas"] = df_ventanas["Duracion_min"] / 60.0

    # Agrupar por Fecha y Región
    df_top = (
        df_ventanas.groupby(["Fecha", "Región"], as_index=False)
        .agg({"Duración_horas": "max"})
    )

    # Pivotear para stacked bar
    df_pivot = df_top.pivot(index="Fecha", columns="Región", values="Duración_horas").fillna(0)

    # Crear figura
    fig, ax = plt.subplots(figsize=(16, 8))
    df_pivot.plot(kind="bar", stacked=True, ax=ax, width=0.85)

    # Añadir etiquetas internas
    for i, fecha in enumerate(df_pivot.index):
        y_offset = 0
        for region in df_pivot.columns:
            height = df_pivot.loc[fecha, region]
            if height > 0:
                ax.text(
                    i, y_offset + height / 2, f"{height:.1f}",
                    ha="center", va="center", fontsize=9, color="white"
                )
                y_offset += height

    # Título con margen
    ax.set_title("Disponibilidad de horas de vuelo", fontsize=20)
    ax.set_ylabel("Duración máxima (horas)")
    ax.set_xlabel("Fecha")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f'{int(x)}h'))

    # Fechas en eje X
    ax.set_xticks(range(len(df_pivot.index)))
    ax.set_xticklabels([d.strftime("%Y-%m-%d") for d in df_pivot.index], rotation=45, ha='right')

    # Leyenda horizontal debajo del título, centrada
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles, labels,
        title="Región",
        loc="lower center",
        bbox_to_anchor=(0.25, 1.15),
        ncol=9,  # máximo 5 columnas
        frameon=False
    )

    # Ajustar márgenes para evitar solapamiento
    plt.tight_layout(pad=0.5)

    # Guardar imagen
    out_path = os.path.join(output_dir, "Ventanas vuelo.png")
    plt.savefig(out_path, dpi=300)
    plt.close()

    # Exportar tabla a Excel
    excel_path = os.path.join(output_dir, "Ventanas vuelo.xlsx")
    df_pivot.to_excel(excel_path)

    logger.info(f"Tabla pivot guardada: {excel_path}")
    logger.info(f"Barplot guardado: {out_path}")



# %% Main
def main():
    logger.info(f"Procesando CLOUD_COVER_MAX={CLOUD_COVER_MAX}%, MIN_CLUSTER_AREA_HA={MIN_CLUSTER_AREA_HA} ha")

    dias = [os.path.join(BANDA2_DIR, d) for d in os.listdir(BANDA2_DIR)
            if os.path.isdir(os.path.join(BANDA2_DIR, d))]
    logger.info(f"{len(dias)} días encontrados")
    teorico = 8 * len(dias)

    global regiones
    regiones = cargar_mascaras(MASCARA_DIR, shape=(ALTO_PX, ANCHO_PX))
    if not regiones:
        logger.error("No se cargaron máscaras. Abortando.")
        return

    # máscara unión para clusters y para heatmap
    mask_union = np.zeros((ALTO_PX, ANCHO_PX), dtype=bool)
    for m in regiones.values():
        mask_union |= m

    detalle_csv  = os.path.join(OUTPUT_DIR, "detalle_horario.csv")
    ventanas_csv = os.path.join(OUTPUT_DIR, "ventanas_importantes.csv")

    todos_res, todas_vents = [], []
    if not os.path.exists(detalle_csv) or not os.path.exists(ventanas_csv):
        with open(detalle_csv,  "w", newline="") as df, \
             open(ventanas_csv, "w", newline="") as vf:
            det_writer = csv.DictWriter(df, fieldnames=[
                "Fecha","Hora","Región","% nubes","Despejado","Area_despejada_ha"
            ])
            vent_writer= csv.DictWriter(vf, fieldnames=[
                "Fecha","Región","Hora_inicio","Hora_fin","Duracion_min"
            ])
            det_writer.writeheader()
            vent_writer.writeheader()
            with concurrent.futures.ThreadPoolExecutor(min(os.cpu_count(),4)) as ex:
                for dia in tqdm(dias, desc="Procesando días", unit="día"):
                    res, vents = procesar_dia(dia)
                    if res:
                        det_writer.writerows(res)
                        todos_res.extend(res)
                    if vents:
                        vent_writer.writerows(vents)
                        todas_vents.extend(vents)
                    gc.collect()
    else:
        logger.info("CSV ya existen — salto detalle/ventanas.")
        df_v = pd.read_csv(ventanas_csv, encoding='latin-1')
        df_v['Fecha'] = pd.to_datetime(df_v['Fecha'].astype(str), format='%Y%m%d')
        todas_vents = df_v.to_dict('records')

    # 6) Heatmap global por clusters (solo dentro de mask_union)
    heatmap_path = os.path.join(OUTPUT_DIR, "Horas disponibles.png")
    if not os.path.exists(heatmap_path):
        heatmap_global = np.zeros((ALTO_PX, ANCHO_PX), dtype=np.float32)
        min_cluster_px = int(MIN_CLUSTER_AREA_HA / ha_por_px)
        for dia in tqdm(dias, desc="Heatmap clusters", unit="día"):
            rutas = sorted(glob.glob(os.path.join(dia, "*.jpg")))[:len(horas)]
            if not rutas:
                continue
            frames = cargar_imagenes_paralelo(rutas, max_workers=DEFAULT_MAX_WORKERS)
            heatmap_global += build_heatmap_by_cluster(
                frames, UMBRAL_NUBE, min_cluster_px,
                MIN_VENTANA, INTERVALO_MIN,
                mask_union
            )
            gc.collect()
        guardar_heatmap(
            heatmap_global, heatmap_path,
            "Disponibilidad Acumulada >= 1.5 horas",
            teorico, mask_union
        )
    else:
        logger.info(f"Heatmap ya existe: {heatmap_path}")

    # 7) Barplot de mejores ventanas
    if todas_vents:
        df_vent = pd.DataFrame(todas_vents)
        plot_best_windows_bar(df_vent, OUTPUT_DIR)
    else:
        logger.warning("No hay ventanas para graficar.")

    logger.info(f"Proceso completado. Resultados en: {OUTPUT_DIR}")

# %% Entry point
if __name__ == "__main__":
    main()
