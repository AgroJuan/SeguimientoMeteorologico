import os
import glob
import gc
import logging
import cv2
import concurrent.futures
import numpy as np
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.ndimage import label, convolve1d
from openpyxl import load_workbook, Workbook
from openpyxl.worksheet.table import Table, TableStyleInfo
from openpyxl.utils import get_column_letter
from PIL import Image
from tqdm import tqdm

# =========================
# CONFIGURACIÓN DE ENTRADA
# =========================
DIR = r"C:\Users\Juan Camilo\CONESTUDIOS\Interventoria Catastro Cartografia - Imagenes GOES"
FECHA_DIR = ["2025-08-06"]  # Puede ser lista con uno o varios días
MASCARA_DIR = os.path.join(DIR, "Mascaras")  # carpeta con máscaras .jpg
EXCEL_PATH = os.path.join(DIR, "Analisis_GOES.xlsx")

RESOL_M = 500
UMBRAL_NUBE = 100

CLOUD_COVER_MAX      = 20
MIN_CLUSTER_AREA_HA  = 5000

INTERVALO_MIN = 10
MIN_VENTANA   = 9

ALTO_PX  = 900
ANCHO_PX = 900

HEATMAP_VMIN = 0.0
HEATMAP_VMAX = float(66/6)

ha_por_px = (RESOL_M ** 2) / 10000
DEFAULT_MAX_WORKERS =  min(os.cpu_count() or 4, 4)
horas = [f"{h:02d}:{m:02d}" for h in range(7, 17) for m in range(0, 60, INTERVALO_MIN)]

# Regiones exactas según imagen de referencia
REGIONES = [
    "Bajo Cauca",
    "Magdalena Medio",
    "Nordeste",
    "Norte",
    "Occidente",
    "Oriente",
    "Suroeste",
    "Uraba",
    "Valle de Aburra"
]

# %% Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)
# =========================
# FUNCIONES
# =========================

def _ensure_excel_with_header(path_xlsx: str, columnas: list):
    if not os.path.exists(path_xlsx):
        wb = Workbook()
        ws = wb.active
        ws.title = "Datos"
        # escribir encabezados
        for j, col in enumerate(columnas, start=1):
            ws.cell(row=1, column=j, value=col)
        # crear tabla
        ref = f"A1:{get_column_letter(len(columnas))}1"
        table = Table(displayName="Tabla_GOES", ref=ref)
        style = TableStyleInfo(name="TableStyleMedium9", showRowStripes=True)
        table.tableStyleInfo = style
        ws.add_table(table)
        wb.save(path_xlsx)

def _excel_fecha_existe(path_xlsx: str, fecha_str: str) -> bool:
    try:
        df_exist = pd.read_excel(path_xlsx, sheet_name="Datos")
        if "Fecha" not in df_exist.columns:
            return False
        # comparar como string normalizado YYYY-MM-DD
        fechas_norm = pd.to_datetime(df_exist["Fecha"], errors="coerce").dt.strftime("%Y-%m-%d")
        return (fechas_norm == fecha_str).any()
    except Exception:
        return False

def append_row_excel(path_xlsx: str, fecha_str: str, valores_por_region: list, regiones_orden: list):
    columnas = ["Fecha"] + regiones_orden
    _ensure_excel_with_header(path_xlsx, columnas)

    # omitir si ya existe esa fecha
    if _excel_fecha_existe(path_xlsx, fecha_str):
        logger.info(f"Fecha {fecha_str} ya registrada en Excel. Omito append.")
        return

    wb = load_workbook(path_xlsx)
    ws = wb["Datos"]

    # siguiente fila
    next_row = ws.max_row + 1
    # escribir fecha
    ws.cell(row=next_row, column=1, value=fecha_str)
    # escribir horas por región (en el orden fijo)
    for j, val in enumerate(valores_por_region, start=2):
        ws.cell(row=next_row, column=j, value=float(val))

    # actualizar rango de la tabla
    if ws._tables:
        table = list(ws._tables.values())[0]
        table.ref = f"A1:{get_column_letter(ws.max_column)}{ws.max_row}"
    else:
        # crear tabla si no existiera (robustez)
        table = Table(displayName="Tabla_GOES", ref=f"A1:{get_column_letter(ws.max_column)}{ws.max_row}")
        style = TableStyleInfo(name="TableStyleMedium9", showRowStripes=True)
        table.tableStyleInfo = style
        ws.add_table(table)

    wb.save(path_xlsx)

# %% Funciones de procesamiento (idénticas a V0, con pequeños ajustes de estilo y colormap)
def cargar_imagenes_paralelo(rutas, max_workers=DEFAULT_MAX_WORKERS):
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(cv2.imread, p, cv2.IMREAD_GRAYSCALE) for p in rutas]
        return [f.result() for f in futures]

def cargar_mascaras(mascara_dir, shape, region_order=None):
    """
    Lee TODAS las máscaras .jpg y devuelve un dict region->boolmask.
    Si region_order se provee, retorna las máscaras en ese orden fijo.
    """
    todas = {}
    for fp in Path(mascara_dir).glob("*.jpg"):
        m = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)
        if m is None:
            logger.error(f"No se pudo cargar máscara: {fp}")
            continue
        if m.shape != shape:
            m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        _, mbin = cv2.threshold(m, 128, 1, cv2.THRESH_BINARY_INV)
        todas[fp.stem] = mbin.astype(bool)

    if region_order is None:
        return todas

    # ordenar/filtrar en el orden exacto solicitado
    ordered = {}
    for r in region_order:
        if r in todas:
            ordered[r] = todas[r]
        else:
            logger.error(f"Máscara faltante para región declarada: '{r}.jpg' en {mascara_dir}")
    return ordered

def frames_to_cluster_masks(frames, umbral_nube, min_cluster_px, mask_union):
    T, H, W = len(frames), *frames[0].shape
    valid = np.zeros((T,H,W), dtype=bool)
    for t, img in enumerate(frames):
        roi = mask_union
        img_roi = img.copy()
        img_roi[~roi] = 255
        # píxel despejado por umbral de reflectancia/brillo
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
    # RANGO FIJO (vmin/vmax) y colormap "Greens"
    vmin = HEATMAP_VMIN
    vmax = HEATMAP_VMAX if max_valor is None else max_valor
    cmap = plt.cm.Greens
    cmap.set_bad(color='black')
    plt.imshow(hm, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
    cbar = plt.colorbar(label='Horas válidas acumuladas')
    plt.title(title)
    plt.axis('off')
    plt.savefig(path, dpi=600, bbox_inches='tight')
    plt.close()
    logger.info(f"Heatmap guardado: {path}")

def procesar_dia(dia_dir):
    fecha = Path(dia_dir).name
    rutas = sorted(glob.glob(os.path.join(dia_dir, "*.jpg")))
    if not rutas:
        return [], []

    # Etiquetas HH:mm desde el nombre 'HH_mm.jpg'
    horas_dia = [Path(r).stem.replace('_', ':') for r in rutas]

    imgs = cargar_imagenes_paralelo(rutas, max_workers=DEFAULT_MAX_WORKERS)
    resultados, ventanas = [], []

    # máscara combinada (para robustez; no se usa directamente en detalle)
    mask_comb = np.zeros((ALTO_PX, ANCHO_PX), dtype=bool)
    for m in regiones.values():
        mask_comb |= m

    areas_por_region = {r: [] for r in regiones}
    for idx, img in enumerate(imgs):
        if img is None:
            continue
        hora = horas_dia[idx] if idx < len(horas_dia) else f"idx_{idx}"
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
                "% nubes": round(pct,2) if not np.isnan(pct) else np.nan,
                "Despejado": despejado,
                "Area_despejada_ha": round(area,2)
            })
            areas_por_region[region].append(area)

    # ventanas por región (sliding window a nivel región)
    df = pd.DataFrame(resultados)
    for region, _areas in areas_por_region.items():
        df_reg = df[df['Región']==region]
        if df_reg.empty: 
            continue
        start, count = None, 0
        for i, val in enumerate(df_reg['Despejado'].values):
            if val:
                count += 1
                if start is None: 
                    start = i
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
    # (Se conserva por estructura V0 — no se invoca en V1)
    import seaborn as sns
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mtick
    import os

    df_ventanas["Fecha"] = pd.to_datetime(df_ventanas["Fecha"].astype(str), errors='coerce', infer_datetime_format=True)
    df_ventanas["Duración_horas"] = df_ventanas["Duracion_min"] / 60.0

    df_top = (
        df_ventanas.groupby(["Fecha", "Región"], as_index=False)
        .agg({"Duración_horas": "max"})
    )
    df_pivot = df_top.pivot(index="Fecha", columns="Región", values="Duración_horas").fillna(0)

    fig, ax = plt.subplots(figsize=(16, 8))
    df_pivot.plot(kind="bar", stacked=True, ax=ax, width=0.85)

    for i, fecha in enumerate(df_pivot.index):
        y_offset = 0
        for region in df_pivot.columns:
            height = df_pivot.loc[fecha, region]
            if height > 0:
                ax.text(i, y_offset + height / 2, f"{height:.1f}",
                        ha="center", va="center", fontsize=9, color="white")
                y_offset += height

    ax.set_title("Disponibilidad de horas de vuelo", fontsize=20)
    ax.set_ylabel("Duración máxima (horas)")
    ax.set_xlabel("Fecha")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f'{int(x)}h'))

    ax.set_xticks(range(len(df_pivot.index)))
    ax.set_xticklabels([d.strftime("%Y-%m-%d") for d in df_pivot.index], rotation=45, ha='right')

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, title="Región", loc="lower center",
              bbox_to_anchor=(0.25, 1.15), ncol=9, frameon=False)

    plt.tight_layout(pad=0.5)
    out_path = os.path.join(output_dir, "Ventanas vuelo.png")
    plt.savefig(out_path, dpi=300)
    plt.close()

    excel_path = os.path.join(output_dir, "Ventanas vuelo.xlsx")
    df_pivot.to_excel(excel_path)

    logger.info(f"Tabla pivot guardada: {excel_path}")
    logger.info(f"Barplot guardado: {out_path}")

# %% Main
def main():
    logger.info(f"Procesando CLOUD_COVER_MAX={CLOUD_COVER_MAX}%, MIN_CLUSTER_AREA_HA={MIN_CLUSTER_AREA_HA} ha")
    global regiones

    # Construir lista de bases (admite string o lista de fechas)
    if isinstance(FECHA_DIR, (list, tuple)):
        bases = [os.path.join(DIR, f) for f in FECHA_DIR]
    else:
        bases = [os.path.join(DIR, FECHA_DIR)]

    # Cargar máscaras en ORDEN FIJO
    regiones = cargar_mascaras(MASCARA_DIR, shape=(ALTO_PX, ANCHO_PX), region_order=REGIONES)
    if not regiones or len(regiones) == 0:
        logger.error("No se cargaron máscaras. Abortando.")
        return

    # máscara unión para clusters/heatmap
    mask_union = np.zeros((ALTO_PX, ANCHO_PX), dtype=bool)
    for m in regiones.values():
        mask_union |= m

    # Acumulador de ventanas para resumen diario->excel
    resumen_por_dia = {}  # fecha_str -> dict(region->horas_suma)

    for base_dir in bases:
        # Detectar días: subcarpetas o la carpeta en sí con JPGs
        entries = [os.path.join(base_dir, e) for e in os.listdir(base_dir)] if os.path.exists(base_dir) else []
        subdirs = sorted([p for p in entries if os.path.isdir(p)])
        jpgs_in_root = sorted(glob.glob(os.path.join(base_dir, "*.jpg")))

        if subdirs:
            dias = subdirs
            logger.info(f"{len(dias)} subcarpetas (días) encontradas en {base_dir}")
        elif jpgs_in_root:
            dias = [base_dir]
            logger.info(f"Procesando {len(jpgs_in_root)} imágenes en {base_dir}")
        else:
            dias = []
            logger.info(f"No se encontraron subcarpetas ni imágenes .jpg en {base_dir}")

        if not dias:
            continue

        # Procesar cada día
        for dia in tqdm(dias, desc="Procesando días", unit="día"):
            fecha = Path(dia).name

            # 1) Detalle + ventanas (a nivel región)
            resultados, ventanas = procesar_dia(dia)

            # 2) Heatmap diario por clusters + sliding window (a nivel píxel)
            rutas = sorted(glob.glob(os.path.join(dia, "*.jpg")))[:len(horas)]
            if rutas:
                frames = cargar_imagenes_paralelo(rutas, max_workers=DEFAULT_MAX_WORKERS)
                min_cluster_px = int(MIN_CLUSTER_AREA_HA / ha_por_px)
                heatmap_day = build_heatmap_by_cluster(
                    frames, UMBRAL_NUBE, min_cluster_px,
                    MIN_VENTANA, INTERVALO_MIN,
                    mask_union
                )
                # Guardar PNG y NPY en el directorio del día, con nombre = fecha
                heatmap_png = os.path.join(dia, f"{fecha}.png")
                heatmap_npy = os.path.join(dia, f"{fecha}.npy")
                guardar_heatmap(
                    heatmap_day, heatmap_png,
                    title=f"Disponibilidad diaria (≥ {MIN_VENTANA*INTERVALO_MIN/60:.1f} h) - {fecha}",
                    max_valor=HEATMAP_VMAX,
                    mask_union=mask_union
                )
                np.save(heatmap_npy, heatmap_day.astype(np.float32))
                logger.info(f"NPY diario guardado: {heatmap_npy}")
            else:
                logger.warning(f"Sin imágenes en {dia} para heatmap diario.")
                heatmap_day = None

            # 3) Resumen diario por región (sumatoria de ventanas en horas)
            suma_min_por_region = {r: 0 for r in REGIONES}
            for v in ventanas:
                if v["Región"] in suma_min_por_region:
                    suma_min_por_region[v["Región"]] += v["Duracion_min"]
            horas_por_region = [round(suma_min_por_region[r]/60.0, 2) for r in REGIONES]
            resumen_por_dia[fecha] = horas_por_region

            # 4) Vistazo en consola
            print(f"\nResumen diario {fecha}:")
            for r, h in zip(REGIONES, horas_por_region):
                print(f"  {r}: {h:.2f} h")

            gc.collect()

    # 5) Escribir/append en Excel RAÍZ (1 fila por día, encabezado fijo)
    for fecha, horas_region in sorted(resumen_por_dia.items()):
        append_row_excel(EXCEL_PATH, fecha, horas_region, REGIONES)

    logger.info(f"Proceso completado. Excel consolidado: {EXCEL_PATH}")

# %% Entry point
if __name__ == "__main__":
    main()