import os
import glob
import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.features import shapes
import geopandas as gpd
from datetime import datetime, timedelta

# ========== CONFIGURACIÓN ==========
DIR         = r"C:\Users\Juan Camilo\CONESTUDIOS\Interventoria Catastro Cartografia - Imagenes GOES"
FECHA_FINAL = "2025-08-31"
OUTPUT_DIR  = os.path.join(DIR, "Resultados")
WLD_PATH    = os.path.join(DIR, "georreferencia.wld")  # Ajusta si tu .wld está en otra ruta/nombre
os.makedirs(OUTPUT_DIR, exist_ok=True)
# ===================================


def _fechas_hacia_atras(fecha_final_str, ndias=8):
    f = datetime.strptime(fecha_final_str, "%Y-%m-%d")
    fechas = [(f - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(ndias)]
    return sorted(fechas)


def _leer_wld(wld_path):
    """Lee un .wld y devuelve un Affine transform. Espera 6 valores."""
    if not os.path.isfile(wld_path):
        raise FileNotFoundError(f"No se encontró el WLD: {wld_path}")
    with open(wld_path, "r") as fh:
        vals = [float(line.strip()) for line in fh.readlines()]
    if len(vals) != 6:
        raise ValueError(f"El WLD debe contener 6 líneas/valores. Encontrados: {len(vals)}")
    # Orden típico del world file: A, D, B, E, C, F
    A, D, B, E, C, F = vals
    # Affine expects (a, b, c, d, e, f)
    transform = Affine(A, B, C, D, E, F)
    return transform


def _export_raster_to_shapefile(tif_path, shp_path, crs_epsg=4326):
    """Convierte píxeles no nulos del raster a polígonos y los guarda en shp (o gpkg/geojson según extensión)."""
    with rasterio.open(tif_path) as src:
        arr = src.read(1)
        mask = arr != 0  # solo píxeles no nulos
        results = (
            {'properties': {'value': float(v)}, 'geometry': geom}
            for geom, v in shapes(arr, mask=mask, transform=src.transform)
        )
        feats = list(results)

    if not feats:
        print("[ADVERTENCIA] No se encontraron píxeles no nulos para exportar.")
        return

    gdf = gpd.GeoDataFrame.from_features(feats, crs=f"EPSG:{crs_epsg}")

    # Guardar según extensión solicitada; por defecto shapefile si .shp
    ext = os.path.splitext(shp_path)[1].lower()
    if ext == ".gpkg":
        gdf.to_file(shp_path, driver="GPKG")
    elif ext == ".geojson":
        gdf.to_file(shp_path, driver="GeoJSON")
    else:
        # shapefile por defecto
        gdf.to_file(shp_path, driver="ESRI Shapefile")

    print(f"[OK] Exportado vector: {shp_path}  (features: {len(gdf)})")


def sumar_npy_a_geotiff(input_dir, fecha_final_str, ndias=7, modo="sum", clip_max=None,
                        wld_path=WLD_PATH, out_vector_ext=".shp", crs_epsg=4326):
    """
    Suma matrices .npy en un rango de fechas y exporta .npy y GeoTIFF georreferenciado usando .wld.
    - modo = "sum"  -> suma píxel a píxel (float32).
    - modo = "bitwise" -> OR binario (0/1) -> uint8.
    - clip_max: recorta el resultado (solo para modo="sum").
    - wld_path: ruta al archivo .wld que contiene 6 valores.
    - out_vector_ext: extensión de salida del vector ('.shp', '.gpkg', '.geojson').
    - crs_epsg: CRS que se aplicará (por defecto 4326 WGS84).
    """
    assert modo in ("sum", "bitwise"), "modo debe ser 'sum' o 'bitwise'"

    fechas = _fechas_hacia_atras(fecha_final_str, ndias)
    print(f"[INFO] Fechas a procesar: {fechas}")

    acc = None
    shape_ref = None
    procesados = []

    for fecha in fechas:
        carpeta = os.path.join(input_dir, fecha)
        if not os.path.isdir(carpeta):
            print(f"[ADVERTENCIA] Carpeta no encontrada: {carpeta}")
            continue

        archivos_npy = sorted(glob.glob(os.path.join(carpeta, "*.npy")))
        if not archivos_npy:
            print(f"[ADVERTENCIA] No se encontró .npy en {carpeta}")
            continue

        archivo = archivos_npy[0]
        data = np.load(archivo, allow_pickle=False)

        # Normalizar dtype problemáticos
        if data.dtype == np.dtype("O"):
            data = data.astype(np.float32)

        if shape_ref is None:
            shape_ref = data.shape
            acc = np.zeros(shape_ref, dtype=bool if modo == "bitwise" else np.float32)

        if data.shape != shape_ref:
            print(f"[ADVERTENCIA] Forma diferente en {archivo}: {data.shape} != {shape_ref}. Se omite.")
            continue

        if modo == "bitwise":
            mask = np.nan_to_num(data, nan=0.0) > 0
            acc = np.logical_or(acc, mask)
        else:
            acc += np.nan_to_num(data, nan=0.0).astype(np.float32, copy=False)

        procesados.append(archivo)
        print(f"[OK] Cargado: {archivo} (dtype={data.dtype})")

    if acc is None:
        print("[ERROR] No se pudieron acumular archivos en el rango de fechas.")
        return

    # Resultado final según modo
    if modo == "bitwise":
        result = acc.astype(np.uint8)
    else:
        result = acc  # float32
        if clip_max is not None:
            result = np.clip(result, 0, clip_max)

    # Nombres de salida
    out_npy = os.path.join(OUTPUT_DIR, f"{fechas[0]}_a_{fechas[-1]}.npy")
    out_tif = os.path.join(OUTPUT_DIR, f"{fechas[0]}_a_{fechas[-1]}.tif")
    out_vector = os.path.join(OUTPUT_DIR, f"{fechas[0]}_a_{fechas[-1]}{out_vector_ext}")

    # Guardar .npy
    np.save(out_npy, result)
    print(f"[OK] Guardado .npy: {out_npy} (dtype={result.dtype})")

    # Leer transform desde .wld y escribir GeoTIFF georreferenciado (CRS = WGS84 por defecto)
    transform = _leer_wld(wld_path)
    write_dtype = 'uint8' if result.dtype == np.uint8 else 'float32'
    arr_to_write = result.astype(write_dtype)

    with rasterio.open(
        out_tif,
        "w",
        driver="GTiff",
        height=arr_to_write.shape[0],
        width=arr_to_write.shape[1],
        count=1,
        dtype=write_dtype,
        crs=f"EPSG:{crs_epsg}",
        transform=transform
    ) as dst:
        dst.write(arr_to_write, 1)

    print(f"[OK] Guardado GeoTIFF georreferenciado: {out_tif} (CRS: EPSG:{crs_epsg})")

    # Exportar a shapefile/geojson/gpkg los píxeles no nulos
    _export_raster_to_shapefile(out_tif, out_vector, crs_epsg=crs_epsg)

    print(f"[INFO] Archivos procesados ({len(procesados)}):")
    for p in procesados:
        print(f"  - {p}")

    return {
        "npy": out_npy,
        "tif": out_tif,
        "vector": out_vector,
        "processed_count": len(procesados)
    }


if __name__ == "__main__":
    # Ejecución ejemplo: ajusta ndias/ modo según necesites
    sumar_npy_a_geotiff(DIR, FECHA_FINAL, ndias=31, modo="sum", clip_max=None,
                        wld_path=WLD_PATH, out_vector_ext=".shp", crs_epsg=4326)
