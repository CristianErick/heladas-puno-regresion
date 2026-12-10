"""
Etapa 2: Preprocesamiento sin fuga de datos, entrenamiento de 6 modelos de regresión,
validación cruzada (5-fold CV) y análisis comparativo de tiempos por estructura
de datos sobre el dataset limpio de 20 variables.

Autor: Cristian Erick Cauna Anquise
Curso: Estructura de Datos Avanzadas - Ingeniería de Sistemas (UNA Puno)
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor


def obtener_modelos() -> dict[str, tuple[object, str]]:
    """
    Retorna los 6 modelos de regresión configurados y su estructura de datos asociada:
    5 modelos obligatorios + 1 modelo adicional de contraste (Random Forest).
    """
    return {
        "Regresión Lineal": (
            LinearRegression(),
            "Matrices densas (X in R^{n x 20})",
        ),
        "KNNR (KD-Tree)": (
            KNeighborsRegressor(
                n_neighbors=9,
                weights="distance",
                algorithm="kd_tree",
                leaf_size=30,
            ),
            "KD-Tree (Particionamiento espacial)",
        ),
        "ANNR (MLP)": (
            MLPRegressor(
                hidden_layer_sizes=(128, 64, 32),
                activation="relu",
                solver="adam",
                alpha=0.01,
                max_iter=1000,
                early_stopping=True,
                random_state=42,
            ),
            "Tensores y grafo acíclico de pesos",
        ),
        "DTR (Árbol Decisión)": (
            DecisionTreeRegressor(
                max_depth=6,
                min_samples_leaf=8,
                random_state=42,
            ),
            "Árbol binario de partición ortogonal",
        ),
        "SVMR (RBF)": (
            SVR(
                kernel="rbf",
                C=10.0,
                epsilon=0.1,
                gamma="scale",
            ),
            "Vectores de soporte + Matriz Kernel RBF",
        ),
        "RFR (Random Forest)": (
            RandomForestRegressor(
                n_estimators=150,
                max_depth=10,
                min_samples_leaf=4,
                random_state=42,
                n_jobs=-1,
            ),
            "Ensamble de 150 árboles binarios",
        ),
    }


def evaluar_modelos(
    X_train_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    X_train_raw: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    kf: KFold,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Entrena los 6 modelos sobre X_train_scaled, evalúa sobre X_test_scaled,
    ejecuta validación cruzada 5-fold sin leakage y devuelve tablas de métricas
    y predicciones de prueba.
    """
    modelos = obtener_modelos()
    resultados = []
    predicciones = pd.DataFrame({"y_real": y_test.values})

    scoring = {
        "neg_mse": "neg_mean_squared_error",
        "neg_rmse": "neg_root_mean_squared_error",
        "neg_mae": "neg_mean_absolute_error",
        "r2": "r2",
    }

    for nombre, (estimador, estructura) in modelos.items():
        modelo_test = clone(estimador)

        # Medición de tiempo de entrenamiento (ms)
        t0 = time.perf_counter()
        modelo_test.fit(X_train_scaled, y_train)
        tiempo_train_ms = (time.perf_counter() - t0) * 1000.0

        # Medición de tiempo de inferencia sobre el conjunto de prueba (ms)
        t0 = time.perf_counter()
        y_pred = modelo_test.predict(X_test_scaled)
        tiempo_infer_ms = (time.perf_counter() - t0) * 1000.0

        mse_test = float(mean_squared_error(y_test, y_pred))
        rmse_test = float(np.sqrt(mse_test))
        mae_test = float(mean_absolute_error(y_test, y_pred))
        r2_test = float(r2_score(y_test, y_pred))

        # Validación cruzada 5-fold con StandardScaler encapsulado para evitar leakage
        pipe_cv = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("modelo", clone(estimador)),
            ]
        )
        cv_res = cross_validate(
            pipe_cv,
            X_train_raw,
            y_train,
            cv=kf,
            scoring=scoring,
            n_jobs=1,
        )

        mse_cv = float(-np.mean(cv_res["test_neg_mse"]))
        rmse_cv = float(-np.mean(cv_res["test_neg_rmse"]))
        mae_cv = float(-np.mean(cv_res["test_neg_mae"]))
        r2_cv = float(np.mean(cv_res["test_r2"]))
        r2_cv_std = float(np.std(cv_res["test_r2"]))

        predicciones[nombre] = y_pred
        resultados.append(
            {
                "Modelo": nombre,
                "Estructura_Datos": estructura,
                "MSE_Test": round(mse_test, 4),
                "RMSE_Test": round(rmse_test, 4),
                "MAE_Test": round(mae_test, 4),
                "R2_Test": round(r2_test, 4),
                "MSE_CV5": round(mse_cv, 4),
                "RMSE_CV5": round(rmse_cv, 4),
                "MAE_CV5": round(mae_cv, 4),
                "R2_CV5": round(r2_cv, 4),
                "R2_CV5_Std": round(r2_cv_std, 4),
                "Tiempo_Train_ms": round(tiempo_train_ms, 3),
                "Tiempo_Infer_ms": round(tiempo_infer_ms, 3),
            }
        )

    df_metricas = (
        pd.DataFrame(resultados)
        .sort_values(by="RMSE_Test", ascending=True)
        .reset_index(drop=True)
    )
    return df_metricas, predicciones


def medir_estructura(
    estimador,
    X_tr: np.ndarray,
    y_tr: pd.Series,
    X_te: np.ndarray,
    y_te: pd.Series,
    repeticiones_inferencia: int = 10,
) -> dict[str, float]:
    """Mide tiempo de entrenamiento/construcción (ms), inferencia media (ms) y métricas en test."""
    modelo = clone(estimador)

    t0 = time.perf_counter()
    modelo.fit(X_tr, y_tr)
    tiempo_train_ms = (time.perf_counter() - t0) * 1000.0

    tiempos_infer = []
    y_pred = None
    for _ in range(repeticiones_inferencia):
        t0 = time.perf_counter()
        y_pred = modelo.predict(X_te)
        tiempos_infer.append((time.perf_counter() - t0) * 1000.0)

    tiempo_infer_ms = float(np.mean(tiempos_infer))
    mse = float(mean_squared_error(y_te, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_te, y_pred))
    r2 = float(r2_score(y_te, y_pred))

    return {
        "Tiempo_Train_ms": round(tiempo_train_ms, 3),
        "Tiempo_Inferencia_ms": round(tiempo_infer_ms, 3),
        "MSE_Test": round(mse, 4),
        "RMSE_Test": round(rmse, 4),
        "MAE_Test": round(mae, 4),
        "R2_Test": round(r2, 4),
    }


def comparar_estructuras_datos(
    X_train_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
) -> pd.DataFrame:
    """
    Compara tiempos de entrenamiento/construcción e inferencia (ms) entre:
    KD-Tree, Ball-Tree, búsqueda lineal (Brute), árbol binario (DTR),
    matriz de kernel (SVMR) y tensores (ANNR) sobre las 20 variables.
    """
    configuraciones = [
        (
            "KNNR (KD-Tree)",
            "KD-Tree",
            KNeighborsRegressor(
                n_neighbors=9, weights="distance", algorithm="kd_tree", leaf_size=30
            ),
        ),
        (
            "KNNR (Ball-Tree)",
            "Ball-Tree",
            KNeighborsRegressor(
                n_neighbors=9, weights="distance", algorithm="ball_tree", leaf_size=30
            ),
        ),
        (
            "KNNR (Búsqueda Lineal)",
            "Búsqueda Lineal (Brute)",
            KNeighborsRegressor(
                n_neighbors=9, weights="distance", algorithm="brute"
            ),
        ),
        (
            "DTR (Árbol Binario)",
            "Árbol Binario (DTR)",
            DecisionTreeRegressor(
                max_depth=6, min_samples_leaf=8, random_state=42
            ),
        ),
        (
            "SVMR (Kernel RBF)",
            "Matriz de Kernel (SVMR)",
            SVR(kernel="rbf", C=10.0, epsilon=0.1, gamma="scale"),
        ),
        (
            "ANNR (Tensores MLP)",
            "Tensores (ANNR)",
            MLPRegressor(
                hidden_layer_sizes=(128, 64, 32),
                activation="relu",
                solver="adam",
                alpha=0.01,
                max_iter=1000,
                early_stopping=True,
                random_state=42,
            ),
        ),
    ]

    filas = []
    for nombre_modelo, estructura, estimador in configuraciones:
        metricas = medir_estructura(
            estimador, X_train_scaled, y_train, X_test_scaled, y_test
        )
        filas.append(
            {
                "Modelo": nombre_modelo,
                "Estructura": estructura,
                "Variables": X_train_scaled.shape[1],
                **metricas,
            }
        )

    return pd.DataFrame(filas)


def main() -> None:
    raiz = Path(__file__).resolve().parent.parent
    ruta_datos = raiz / "data" / "clima_puno_real.csv"
    dir_resultados = raiz / "results"
    dir_resultados.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(ruta_datos)
    columnas_predictoras = [
        c for c in df.columns if c not in ("fecha", "temp_min_objetivo")
    ]
    X = df[columnas_predictoras]
    y = df["temp_min_objetivo"]

    # División 80% entrenamiento / 20% prueba
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    # Estandarización ajustada EXCLUSIVAMENTE sobre X_train (sin data leakage)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    print("=== ETAPA 2: PREPROCESAMIENTO Y MODELADO ===")
    print(f"Dataset total      : {X.shape[0]} registros x {X.shape[1]} predictores")
    print(f"Entrenamiento (80%): {X_train.shape[0]} registros")
    print(f"Prueba (20%)       : {X_test.shape[0]} registros")

    df_metricas, df_predicciones = evaluar_modelos(
        X_train_scaled=X_train_scaled,
        X_test_scaled=X_test_scaled,
        X_train_raw=X_train,
        y_train=y_train,
        y_test=y_test,
        kf=kf,
    )
    df_predicciones.insert(0, "fecha", df.loc[y_test.index, "fecha"].values)

    df_estructuras = comparar_estructuras_datos(
        X_train_scaled=X_train_scaled,
        X_test_scaled=X_test_scaled,
        y_train=y_train,
        y_test=y_test,
    )

    ruta_metricas = dir_resultados / "tabla_metricas.csv"
    ruta_estructuras = dir_resultados / "comparacion_estructuras_datos.csv"
    ruta_preds = dir_resultados / "predicciones_test.csv"

    df_metricas.to_csv(ruta_metricas, index=False)
    df_estructuras.to_csv(ruta_estructuras, index=False)
    df_predicciones.to_csv(ruta_preds, index=False)

    print("\n--- TABLA COMPARATIVA DE MÉTRICAS (6 MODELOS) ---")
    print(df_metricas.to_string(index=False))

    print("\n--- COMPARACIÓN DE ESTRUCTURAS DE DATOS (20 VARIABLES) ---")
    print(df_estructuras.to_string(index=False))
    print(f"\nArchivos guardados en: {dir_resultados}")


if __name__ == "__main__":
    main()
