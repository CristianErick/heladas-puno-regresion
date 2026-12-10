# Predicción de la Temperatura Mínima Diaria (Alerta Temprana de Heladas) en la Ciudad de Puno

**Aplicación y Análisis Comparativo de Modelos de Regresión Supervisada y Estructuras de Datos Avanzadas**

- **Universidad:** Universidad Nacional del Altiplano – Puno (UNA Puno)
- **Escuela Profesional:** Ingeniería de Sistemas
- **Curso:** Estructura de Datos Avanzadas
- **Estudiante:** Cristian Erick Cauna Anquise
- **Fuente de datos:** Open-Meteo Archive API (Reanálisis científico ERA5-Land / ECMWF-Copernicus)

---

## Estructura del Proyecto

```text
PROYECTO REGRESION/
├── data/
│   └── clima_puno_real.csv                  # Dataset real limpio (1,095 registros x 20 predictores)
├── src/
│   ├── 01_descargar_datos.py                # Descarga ERA5-Land (2023-2025) y feature engineering t-1 sin leakage
│   ├── 02_entrenar_evaluar.py               # Entrenamiento (5 modelos), 5-fold CV y análisis de estructuras
│   └── 03_generar_graficos.py               # Gráficos científicos a 300 DPI
├── results/
│   ├── tabla_metricas.csv                   # MSE, RMSE, MAE, R2 (Test y CV-5) + tiempos de ejecución
│   ├── comparacion_estructuras_datos.csv    # Comparación de tiempos por estructura de datos (20 variables)
│   └── predicciones_test.csv                # Valores reales y predicciones sobre el conjunto de prueba
├── figures/
│   ├── fig1_serie_heladas_puno.png
│   ├── fig2_top_variables_correlacion.png
│   ├── fig3_comparacion_metricas.png
│   ├── fig4_real_vs_predicho.png
│   ├── fig5_analisis_residuos.png
│   └── fig6_estructuras_dimensionalidad.png
├── slides/
│   ├── presentacion.tex                     # Código fuente LaTeX Beamer (13 diapositivas)
│   └── presentacion.pdf                     # Presentación ejecutiva compilada
├── requirements.txt
└── README.md
```

---

## Descripción del Dataset y Resultados Clave

- **Registros:** `1,095` días reales (`2023-01-02` a `2025-12-31`), `0` valores nulos, `50` días con helada ≤ 0 °C (`4.57%`).
- **Variables predictoras (`20`):** `17` variables meteorológicas y de suelo del día anterior (`_lag1`) + `3` variables estacionales del día objetivo (`mes`, `sin_dia_anio`, `cos_dia_anio`), sin fuga de datos.
- **Mejor modelo en Test (`876` train / `219` test):** **SVMR (RBF)** con `RMSE = 1.1694 °C`, `MAE = 0.8743 °C` y `R² = 0.7054` (seguido de **ANNR (MLP)** con `RMSE = 1.1728 °C`, `R² = 0.7037`).
- **Mejor estabilidad en CV-5:** **Regresión Lineal** con `RMSE CV-5 = 1.1898 °C` y `R² CV-5 = 0.7302 ± 0.0164` (`0.860 ms` de inferencia).
- **Estructuras de datos (20 variables):** `KD-Tree` (`6.172 ms`) y `Ball-Tree` (`6.086 ms`) aceleran la consulta más de **4×** respecto a búsqueda lineal (`25.481 ms`); `DTR` logra la inferencia más veloz (`0.159 ms`).

---

## Instalación y Requisitos

1. Se recomienda Python 3.10 o superior e instalación de dependencias:

```bash
pip install -r requirements.txt
```

2. Para compilar la presentación ejecutiva en PDF se requiere una distribución LaTeX con `pdflatex` (por ejemplo, MiKTeX o TeX Live) con `beamer`, `lmodern`, `booktabs`, `graphicx` y `babel` (español).

---

## Ejecución Reproducible (En Orden)

```bash
# Etapa 1: Descargar datos meteorológicos reales de Puno (2023-2025) y construir 20 predictores sin fuga
python src/01_descargar_datos.py

# Etapa 2: Entrenar y evaluar los 5 modelos + validación cruzada + tiempos por estructura de datos
python src/02_entrenar_evaluar.py

# Etapa 3: Generar las 6 figuras de alta resolución (300 DPI) en figures/
python src/03_generar_graficos.py

# Etapa 4: Compilar presentación LaTeX Beamer (ejecutar dos veces para referencias cruzadas)
cd slides
pdflatex -interaction=nonstopmode presentacion.tex
pdflatex -interaction=nonstopmode presentacion.tex
```
