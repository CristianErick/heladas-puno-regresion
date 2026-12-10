"""
Etapa 1: Descarga de datos meteorológicos reales de Puno (ERA5-Land vía Open-Meteo)
y construcción del dataset limpio de 20 variables predictoras sin fuga de datos.

Autor: Cristian Erick Cauna Anquise
Curso: Estructura de Datos Avanzadas - Ingeniería de Sistemas (UNA Puno)
"""

import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

# Configuración geográfica y temporal para Puno, Perú
LATITUD_PUNO = -15.8402
LONGITUD_PUNO = -70.0219
ZONA_HORARIA = "America/Lima"
FECHA_INICIO = "2023-01-01"
FECHA_FIN = "2025-12-31"
URL_API = "https://archive-api.open-meteo.com/v1/archive"

VARIABLES_DIARIAS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "apparent_temperature_mean",
    "sunshine_duration",
    "precipitation_sum",
    "rain_sum",
    "wind_speed_10m_max",
    "wind_gusts_10m_max",
    "shortwave_radiation_sum",
    "et0_fao_evapotranspiration",
]

VARIABLES_HORARIAS = [
    "relative_humidity_2m",
    "dew_point_2m",
    "surface_pressure",
    "cloud_cover",
    "soil_temperature_0_to_7cm",
]

# 17 variables físicas reales del día t-1 (sufijo _lag1)
VARIABLES_FISICAS_BASE = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "apparent_temperature_mean",
    "amplitud_termica",
    "precipitation_sum",
    "rain_sum",
    "wind_speed_10m_max",
    "wind_gusts_10m_max",
    "shortwave_radiation_sum",
    "et0_fao_evapotranspiration",
    "sunshine_duration",
    "relative_humidity_2m_mean",
    "dew_point_2m_mean",
    "surface_pressure_mean",
    "cloud_cover_mean",
    "soil_temperature_0_to_7cm_mean",
]


def descargar_tramo_open_meteo(fecha_ini: str, fecha_fin: str, reintentos: int = 3) -> dict:
    """Descarga un tramo anual de registros reales diarios y horarios desde Open-Meteo Archive."""
    params = {
        "latitude": LATITUD_PUNO,
        "longitude": LONGITUD_PUNO,
        "start_date": fecha_ini,
        "end_date": fecha_fin,
        "timezone": ZONA_HORARIA,
        "daily": ",".join(VARIABLES_DIARIAS),
        "hourly": ",".join(VARIABLES_HORARIAS),
    }
    url_completa = f"{URL_API}?{urllib.parse.urlencode(params)}"
    for intento in range(1, reintentos + 1):
        try:
            print(
                f"  -> Descargando {fecha_ini} a {fecha_fin} (intento {intento}/{reintentos})...",
                flush=True,
            )
            req = urllib.request.Request(
                url_completa,
                headers={"User-Agent": "UNA-Puno-EDA-Regresion/1.0"},
            )
            with urllib.request.urlopen(req, timeout=120) as respuesta:
                if respuesta.status != 200:
                    raise RuntimeError(f"Error HTTP {respuesta.status} al consultar Open-Meteo")
                return json.loads(respuesta.read().decode("utf-8"))
        except Exception as err:
            if intento == reintentos:
                raise
            print(f"     Reintentando tras error: {err}", flush=True)


def descargar_open_meteo() -> dict:
    """Descarga registros reales (2023-2025) por tramos anuales y los unifica."""
    print("Consultando API Open-Meteo Archive (ERA5-Land) para Puno...", flush=True)
    print(
        f"Rango total: {FECHA_INICIO} a {FECHA_FIN} | Lat: {LATITUD_PUNO}, Lon: {LONGITUD_PUNO}",
        flush=True,
    )
    tramos = [
        ("2023-01-01", "2023-12-31"),
        ("2024-01-01", "2024-12-31"),
        ("2025-01-01", "2025-12-31"),
    ]

    daily_combinado: dict[str, list] = {}
    hourly_combinado: dict[str, list] = {}

    for f_ini, f_fin in tramos:
        datos = descargar_tramo_open_meteo(f_ini, f_fin)
        for k, v in datos["daily"].items():
            daily_combinado.setdefault(k, []).extend(v)
        for k, v in datos["hourly"].items():
            hourly_combinado.setdefault(k, []).extend(v)

    return {"daily": daily_combinado, "hourly": hourly_combinado}


def construir_tabla_diaria(datos_json: dict) -> pd.DataFrame:
    """Combina variables diarias y promedios diarios horarios en 17 variables físicas base."""
    df_daily = pd.DataFrame(datos_json["daily"])
    df_daily["fecha"] = pd.to_datetime(df_daily["time"]).dt.normalize()
    df_daily = df_daily.drop(columns=["time"])

    df_hourly = pd.DataFrame(datos_json["hourly"])
    df_hourly["fecha"] = pd.to_datetime(df_hourly["time"]).dt.normalize()
    df_hourly = df_hourly.drop(columns=["time"])

    df_hourly_agg = df_hourly.groupby("fecha").mean().reset_index()
    df_hourly_agg = df_hourly_agg.rename(
        columns={col: f"{col}_mean" for col in VARIABLES_HORARIAS}
    )

    df_base = pd.merge(df_daily, df_hourly_agg, on="fecha", how="inner")
    df_base = df_base.sort_values("fecha").reset_index(drop=True)

    # Amplitud térmica diaria
    df_base["amplitud_termica"] = (
        df_base["temperature_2m_max"] - df_base["temperature_2m_min"]
    )

    # Imputar nulos aislados si existiera alguno antes de generar el rezago t-1
    cols_num = [c for c in df_base.columns if c != "fecha"]
    nulos_previos = int(df_base[cols_num].isna().sum().sum())
    if nulos_previos > 0:
        print(
            f"Se detectaron {nulos_previos} valores nulos aislados; aplicando interpolación lineal temporal...",
            flush=True,
        )
        df_base[cols_num] = df_base[cols_num].interpolate(
            method="linear", limit_direction="both"
        )

    return df_base


def construir_dataset_sin_fuga(df_base: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Construye el dataset supervisado sin fuga de datos (data leakage):
    - Objetivo y: temperature_2m_min del día t (temp_min_objetivo)
    - Predictores X (20 variables):
        * 17 variables meteorológicas y de suelo del día t-1 (_lag1)
        * 3 variables estacionales del día t (mes, sin_dia_anio, cos_dia_anio)
    """
    bloques = {
        "fecha": df_base["fecha"].dt.strftime("%Y-%m-%d"),
    }

    columnas_predictoras: list[str] = []

    # 1) Las 17 variables físicas del día anterior (t-1)
    for col in VARIABLES_FISICAS_BASE:
        nombre = f"{col}_lag1"
        bloques[nombre] = df_base[col].shift(1)
        columnas_predictoras.append(nombre)

    # 2) Las 3 variables estacionales deterministas del día t
    dia_anio = df_base["fecha"].dt.dayofyear
    bloques["mes"] = df_base["fecha"].dt.month.astype(float)
    bloques["sin_dia_anio"] = np.sin(2.0 * np.pi * dia_anio / 365.25)
    bloques["cos_dia_anio"] = np.cos(2.0 * np.pi * dia_anio / 365.25)
    columnas_predictoras.extend(["mes", "sin_dia_anio", "cos_dia_anio"])

    # Variable objetivo continua del día t
    bloques["temp_min_objetivo"] = df_base["temperature_2m_min"]

    df_final = pd.DataFrame(bloques)

    # Eliminar la primera fila con NaN generada por el rezago t-1
    df_final = df_final.iloc[1:].reset_index(drop=True)

    # Imputar cualquier nulo aislado remanente mediante interpolación lineal temporal
    cols_eval = columnas_predictoras + ["temp_min_objetivo"]
    if df_final[cols_eval].isna().any().any():
        df_final[cols_eval] = df_final[cols_eval].interpolate(
            method="linear", limit_direction="both"
        )

    return df_final, columnas_predictoras


def main() -> None:
    raiz = Path(__file__).resolve().parent.parent
    ruta_salida = raiz / "data" / "clima_puno_real.csv"
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)

    datos_json = descargar_open_meteo()
    df_base = construir_tabla_diaria(datos_json)
    print(f"Registros diarios base descargados: {len(df_base)} días")

    df_final, columnas_predictoras = construir_dataset_sin_fuga(df_base)
    df_final.to_csv(ruta_salida, index=False)

    n_filas = len(df_final)
    n_predictores = len(columnas_predictoras)
    n_nulos = int(df_final.isna().sum().sum())
    heladas = int((df_final["temp_min_objetivo"] <= 0.0).sum())

    print("\n=== VERIFICACIÓN DEL DATASET GENERADO ===")
    print(f"Archivo guardado           : {ruta_salida}")
    print(f"Filas totales (registros)  : {n_filas} (Mínimo requerido: > 200) -> {'OK' if n_filas > 200 else 'ERROR'}")
    print(f"Variables predictoras (X)  : {n_predictores} (17 t-1 + 3 estacionales)")
    print(f"Columnas totales CSV       : {df_final.shape[1]} (fecha + {n_predictores} X + temp_min_objetivo)")
    print(f"Valores nulos restantes    : {n_nulos}")
    print(f"Rango de fechas            : {df_final['fecha'].iloc[0]} a {df_final['fecha'].iloc[-1]}")
    print(
        f"Temp. mín. objetivo (°C)   : min={df_final['temp_min_objetivo'].min():.2f}, "
        f"media={df_final['temp_min_objetivo'].mean():.2f}, "
        f"max={df_final['temp_min_objetivo'].max():.2f}"
    )
    print(f"Días con helada (<= 0 °C)  : {heladas} ({100 * heladas / n_filas:.2f}%)")

    assert n_filas > 200, f"El dataset debe superar 200 registros; se obtuvieron {n_filas}"
    assert n_predictores == 20, f"Se esperaban 20 variables predictoras; se obtuvieron {n_predictores}"
    assert n_nulos == 0, f"Existen {n_nulos} valores nulos sin imputar"


if __name__ == "__main__":
    main()
