"""
Etapa 3: Generación de gráficos de alta resolución (300 DPI) para sustentación.
Paleta institucional: azul marino, celeste y naranja; tipografía grande y legible.

Autor: Cristian Erick Cauna Anquise
Curso: Estructura de Datos Avanzadas - Ingeniería de Sistemas (UNA Puno)
"""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Paleta corporativa / académica: Azul marino, celeste, naranja y acentos neutros
NAVY = "#0F2C59"
SKY = "#2E86AB"
LIGHT_SKY = "#7FB3D5"
ORANGE = "#E67E22"
CORAL = "#C0392B"
SLATE = "#4A5568"
BG_LIGHT = "#F8FAFC"


def configurar_estilo() -> None:
    """Configura estilos globales de matplotlib/seaborn para legibilidad en proyector."""
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 1.1,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.8,
            "font.size": 12,
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "axes.labelsize": 13,
            "axes.labelweight": "bold",
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
            "figure.titlesize": 17,
            "figure.titleweight": "bold",
        }
    )


def fig1_serie_heladas(df: pd.DataFrame, ruta_salida: Path) -> None:
    """Fig 1: Serie temporal real de temperatura mínima diaria en Puno (2023-2025)."""
    fechas = pd.to_datetime(df["fecha"])
    temp_min = df["temp_min_objetivo"]
    heladas = temp_min <= 0.0

    fig, ax = plt.subplots(figsize=(13, 5.6))

    # Resaltar estacionalidad seca/heladas (mayo a agosto) en cada año
    for idx, anio in enumerate([2023, 2024, 2025]):
        ini = pd.Timestamp(f"{anio}-05-01")
        fin = pd.Timestamp(f"{anio}-08-31")
        etiqueta = "Temporada crítica (May–Ago)" if idx == 0 else None
        ax.axvspan(ini, fin, color=LIGHT_SKY, alpha=0.22, label=etiqueta)

    ax.plot(
        fechas,
        temp_min,
        color=NAVY,
        linewidth=1.35,
        label="Temp. mínima diaria (°C)",
        zorder=3,
    )
    ax.scatter(
        fechas[heladas],
        temp_min[heladas],
        color=ORANGE,
        s=22,
        alpha=0.9,
        zorder=4,
        label=f"Días con helada ≤ 0 °C (n={int(heladas.sum())})",
    )
    ax.axhline(
        0.0,
        color=CORAL,
        linestyle="--",
        linewidth=2.0,
        zorder=5,
        label="Umbral crítico de helada (0 °C)",
    )

    ax.set_title(
        "Serie Temporal Real de Temperatura Mínima Diaria en Puno (2023–2025, ERA5-Land)"
    )
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Temperatura Mínima (°C)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=25, ha="right")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95)
    sns.despine()

    fig.tight_layout()
    fig.savefig(ruta_salida, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig2_correlacion_variables(df: pd.DataFrame, ruta_salida: Path) -> None:
    """Fig 2: Correlación de Pearson de las 20 variables climáticas reales con temp_min_objetivo."""
    cols_x = [c for c in df.columns if c not in ("fecha", "temp_min_objetivo")]
    X = df[cols_x]
    y = df["temp_min_objetivo"]

    corr = X.apply(lambda s: s.corr(y))
    df_corr = pd.DataFrame(
        {
            "Variable": corr.index,
            "Pearson_r": corr.values,
            "Pearson_Abs": corr.abs().values,
        }
    ).sort_values("Pearson_Abs", ascending=True)

    colores = [NAVY if val >= 0 else ORANGE for val in df_corr["Pearson_r"]]

    fig, ax = plt.subplots(figsize=(13, 7.6))
    bars = ax.barh(
        df_corr["Variable"],
        df_corr["Pearson_r"],
        color=colores,
        edgecolor="none",
        height=0.72,
    )
    ax.axvline(0.0, color=SLATE, linewidth=1.3)

    min_r = df_corr["Pearson_r"].min()
    max_r = df_corr["Pearson_r"].max()
    ax.set_xlim(min(min_r - 0.14, -0.55), max(max_r + 0.14, 0.90))

    for bar, val in zip(bars, df_corr["Pearson_r"]):
        offset = 0.015 if val >= 0 else -0.015
        ha = "left" if val >= 0 else "right"
        color_txt = NAVY if val >= 0 else "#9C4A00"
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f}",
            va="center",
            ha=ha,
            fontsize=10,
            fontweight="bold",
            color=color_txt,
        )

    ax.set_title(
        "Correlación de Pearson de las 20 Variables Predictoras Reales con temp_min_objetivo"
    )
    ax.set_xlabel("Coeficiente de Correlación de Pearson (r)")
    ax.set_ylabel("Variable Predictora (t-1 y Estacionalidad)")
    sns.despine()

    fig.tight_layout()
    fig.savefig(ruta_salida, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig3_comparacion_metricas(df_met: pd.DataFrame, ruta_salida: Path) -> None:
    """Fig 3: Gráfico comparativo doble de R2 y RMSE (°C) entre los 5 modelos."""
    df_ord = df_met.sort_values("RMSE_Test", ascending=True).reset_index(drop=True)
    x = np.arange(len(df_ord))
    ancho = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))

    # Panel A: R2 (Test vs CV-5)
    b1 = ax1.bar(
        x - ancho / 2, df_ord["R2_Test"], width=ancho, color=NAVY, label="R² Test (20%)"
    )
    b2 = ax1.bar(
        x + ancho / 2, df_ord["R2_CV5"], width=ancho, color=SKY, label="R² CV-5 (Media)"
    )
    ax1.set_title("Coeficiente de Determinación (R²) — Mayor es Mejor")
    ax1.set_ylabel("R²")
    ax1.set_xticks(x)
    ax1.set_xticklabels(df_ord["Modelo"], rotation=22, ha="right")
    ax1.set_ylim(max(0.0, df_ord[["R2_Test", "R2_CV5"]].min().min() - 0.12), 1.02)
    ax1.legend(loc="lower right", frameon=True)
    for bars, color in [(b1, NAVY), (b2, SKY)]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.008,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color=color,
            )

    # Panel B: RMSE (Test vs CV-5)
    b3 = ax2.bar(
        x - ancho / 2,
        df_ord["RMSE_Test"],
        width=ancho,
        color=ORANGE,
        label="RMSE Test (°C)",
    )
    b4 = ax2.bar(
        x + ancho / 2,
        df_ord["RMSE_CV5"],
        width=ancho,
        color=LIGHT_SKY,
        label="RMSE CV-5 (°C)",
    )
    ax2.set_title("Raíz del Error Cuadrático Medio (RMSE) — Menor es Mejor")
    ax2.set_ylabel("RMSE (°C)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(df_ord["Modelo"], rotation=22, ha="right")
    ax2.set_ylim(0, df_ord[["RMSE_Test", "RMSE_CV5"]].max().max() * 1.18)
    ax2.legend(loc="upper left", frameon=True)
    for bars, color in [(b3, "#9C4A00"), (b4, NAVY)]:
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.03,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color=color,
            )

    fig.suptitle("Comparación de Desempeño Predictivo entre los 5 Modelos de Regresión", y=1.01)
    sns.despine()
    fig.tight_layout()
    fig.savefig(ruta_salida, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig4_real_vs_predicho(
    df_preds: pd.DataFrame, df_met: pd.DataFrame, ruta_salida: Path
) -> None:
    """Fig 4: Temperatura Mínima Real vs. Predicha comparando Mejor Modelo, Lineal y DTR."""
    mejor_modelo = df_met.sort_values("RMSE_Test", ascending=True).iloc[0]["Modelo"]

    modelos_a_graficar = [mejor_modelo]
    for candidato in ["Regresión Lineal", "DTR (Árbol Decisión)"]:
        if candidato not in modelos_a_graficar:
            modelos_a_graficar.append(candidato)
    if len(modelos_a_graficar) < 3:
        for m in df_met.sort_values("RMSE_Test", ascending=True)["Modelo"]:
            if m not in modelos_a_graficar:
                modelos_a_graficar.append(m)
            if len(modelos_a_graficar) == 3:
                break

    colores = [NAVY, SKY, ORANGE]
    y_real = df_preds["y_real"].values
    vmin = min(y_real.min(), df_preds[modelos_a_graficar].min().min()) - 0.8
    vmax = max(y_real.max(), df_preds[modelos_a_graficar].max().max()) + 0.8

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), sharex=True, sharey=True)

    for idx, (ax, modelo, color) in enumerate(zip(axes, modelos_a_graficar, colores)):
        y_pred = df_preds[modelo].values
        fila_met = df_met[df_met["Modelo"] == modelo].iloc[0]

        ax.scatter(
            y_real,
            y_pred,
            color=color,
            alpha=0.72,
            edgecolors="white",
            linewidth=0.5,
            s=46,
        )
        ax.plot(
            [vmin, vmax],
            [vmin, vmax],
            color=CORAL,
            linestyle="--",
            linewidth=1.8,
            label="Ideal (y = x)",
        )
        ax.axvline(0.0, color=SLATE, linestyle=":", linewidth=1.0, alpha=0.7)
        ax.axhline(0.0, color=SLATE, linestyle=":", linewidth=1.0, alpha=0.7)

        etiqueta_titulo = f"Mejor: {modelo}" if idx == 0 else modelo
        ax.set_title(etiqueta_titulo, fontsize=13)
        ax.set_xlabel("Temperatura Mínima Real (°C)")
        if idx == 0:
            ax.set_ylabel("Temperatura Mínima Predicha (°C)")

        ax.text(
            0.05,
            0.93,
            f"R² = {fila_met['R2_Test']:.4f}\nRMSE = {fila_met['RMSE_Test']:.3f} °C\nMAE = {fila_met['MAE_Test']:.3f} °C",
            transform=ax.transAxes,
            va="top",
            fontsize=10.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_LIGHT, edgecolor="#CBD5E1"),
        )
        ax.set_xlim(vmin, vmax)
        ax.set_ylim(vmin, vmax)
        ax.legend(loc="lower right", frameon=True, fontsize=10)

    fig.suptitle(
        f"Temperatura Mínima Real vs. Predicha en Conjunto de Prueba (n = {len(df_preds)})",
        y=1.02,
    )
    sns.despine()
    fig.tight_layout()
    fig.savefig(ruta_salida, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig5_analisis_residuos(
    df_preds: pd.DataFrame, df_met: pd.DataFrame, ruta_salida: Path
) -> None:
    """Fig 5: Boxplot y distribución de errores residuales (y - y_hat) por modelo."""
    modelos_ord = df_met.sort_values("RMSE_Test", ascending=True)["Modelo"].tolist()
    y_real = df_preds["y_real"].values

    residuos_largos = []
    for m in modelos_ord:
        res = y_real - df_preds[m].values
        for val in res:
            residuos_largos.append({"Modelo": m, "Residuo": val})
    df_res = pd.DataFrame(residuos_largos)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8))

    paleta = [NAVY, SKY, LIGHT_SKY, ORANGE, "#F5B041", CORAL]
    sns.boxplot(
        data=df_res,
        y="Modelo",
        x="Residuo",
        hue="Modelo",
        palette=paleta[: len(modelos_ord)],
        legend=False,
        ax=ax1,
        width=0.6,
        fliersize=4,
    )
    ax1.axvline(0.0, color=CORAL, linestyle="--", linewidth=1.8)
    ax1.set_title("Dispersión de Residuos (y - ŷ) por Modelo")
    ax1.set_xlabel("Error Residual (°C)")
    ax1.set_ylabel("")

    modelos_kde = list(
        dict.fromkeys([modelos_ord[0], modelos_ord[1], "DTR (Árbol Decisión)"])
    )
    colores_kde = [NAVY, SKY, ORANGE]

    for m, col in zip(modelos_kde, colores_kde):
        res_m = y_real - df_preds[m].values
        sns.kdeplot(
            res_m,
            ax=ax2,
            color=col,
            linewidth=2.3,
            fill=True,
            alpha=0.14,
            label=f"{m} (σ={np.std(res_m):.2f} °C)",
        )
    ax2.axvline(0.0, color=CORAL, linestyle="--", linewidth=1.8)
    ax2.set_title("Densidad de Errores Residuales (Modelos Clave)")
    ax2.set_xlabel("Error Residual (°C)")
    ax2.set_ylabel("Densidad")
    ax2.legend(loc="upper right", frameon=True)

    fig.suptitle("Análisis de Residuos sobre el Conjunto de Prueba (y_real - y_pred)", y=1.01)
    sns.despine()
    fig.tight_layout()
    fig.savefig(ruta_salida, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig6_estructuras_datos(df_est: pd.DataFrame, ruta_salida: Path) -> None:
    """
    Fig 6: Comparación de tiempos de entrenamiento/construcción e inferencia (ms)
    según la estructura de datos de cada algoritmo sobre el dataset limpio de 20 variables.
    """
    df_ord = df_est.copy()
    y_pos = np.arange(len(df_ord))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8), sharey=True)

    # Panel izquierdo: Tiempo de entrenamiento / construcción (ms)
    b1 = ax1.barh(
        y_pos,
        df_ord["Tiempo_Train_ms"],
        color=NAVY,
        height=0.62,
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(df_ord["Estructura"])
    ax1.invert_yaxis()
    ax1.set_title("Tiempo de Entrenamiento / Construcción (ms)")
    ax1.set_xlabel("Tiempo (ms)")
    ax1.set_xlim(0, df_ord["Tiempo_Train_ms"].max() * 1.20)
    for bar in b1:
        w = bar.get_width()
        ax1.text(
            w + df_ord["Tiempo_Train_ms"].max() * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.2f} ms",
            va="center",
            fontsize=10,
            fontweight="bold",
            color=NAVY,
        )

    # Panel derecho: Tiempo de inferencia / consulta (ms)
    b2 = ax2.barh(
        y_pos,
        df_ord["Tiempo_Inferencia_ms"],
        color=ORANGE,
        height=0.62,
    )
    ax2.set_title("Tiempo de Inferencia sobre Prueba (ms)")
    ax2.set_xlabel("Tiempo medio de consulta (ms)")
    ax2.set_xlim(0, df_ord["Tiempo_Inferencia_ms"].max() * 1.24)
    for bar in b2:
        w = bar.get_width()
        ax2.text(
            w + df_ord["Tiempo_Inferencia_ms"].max() * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.2f} ms",
            va="center",
            fontsize=10,
            fontweight="bold",
            color="#9C4A00",
        )

    fig.suptitle(
        "Comparación de Tiempos de Entrenamiento e Inferencia por Estructura de Datos (20 Variables)",
        y=1.01,
    )
    sns.despine()
    fig.tight_layout()
    fig.savefig(ruta_salida, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    configurar_estilo()
    raiz = Path(__file__).resolve().parent.parent
    dir_fig = raiz / "figures"
    dir_fig.mkdir(parents=True, exist_ok=True)

    df_datos = pd.read_csv(raiz / "data" / "clima_puno_real.csv")
    df_metricas = pd.read_csv(raiz / "results" / "tabla_metricas.csv")
    df_estructuras = pd.read_csv(raiz / "results" / "comparacion_estructuras_datos.csv")
    df_preds = pd.read_csv(raiz / "results" / "predicciones_test.csv")

    rutas = [
        (dir_fig / "fig1_serie_heladas_puno.png", lambda p: fig1_serie_heladas(df_datos, p)),
        (dir_fig / "fig2_top_variables_correlacion.png", lambda p: fig2_correlacion_variables(df_datos, p)),
        (dir_fig / "fig3_comparacion_metricas.png", lambda p: fig3_comparacion_metricas(df_metricas, p)),
        (dir_fig / "fig4_real_vs_predicho.png", lambda p: fig4_real_vs_predicho(df_preds, df_metricas, p)),
        (dir_fig / "fig5_analisis_residuos.png", lambda p: fig5_analisis_residuos(df_preds, df_metricas, p)),
        (dir_fig / "fig6_estructuras_dimensionalidad.png", lambda p: fig6_estructuras_datos(df_estructuras, p)),
    ]

    print("=== ETAPA 3: GENERACIÓN DE FIGURAS (300 DPI) ===")
    for ruta, fn in rutas:
        fn(ruta)
        print(f"Generada: {ruta.name}")


if __name__ == "__main__":
    main()
