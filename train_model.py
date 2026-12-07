"""
Entrenamiento no supervisado: Perfilamiento Metabólico Preventivo.
Pasos: limpieza -> MySQL -> escalado -> codo + silueta + DBI/CH -> K-Means -> PCA -> joblib.
Uso:  python train_model.py            (carga a MySQL y entrena)
      python train_model.py --sin-mysql (solo entrena, útil para pruebas sin BD)
"""
import json
import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from config import (
    COLORES_PERFIL,
    CSV_PIMA,
    FEATURES,
    IMG_DIR,
    MODELS_DIR,
    PERFILES_META,
    PERFILES_ORDEN,
    RANGOS_ENTRENAMIENTO,
)
import db

K_FINAL = 4          # perfiles de negocio definidos en el proyecto
RANDOM_STATE = 42
TEAL, INK = "#0F5C63", "#16282B"


def limpiar(df):
    """
    Preprocesa el dataset de forma estrictamente no supervisada:
    1. Elimina la columna `outcome` si existe.
    2. Convierte ceros biológicamente imposibles en glucosa, presión arterial y BMI a NaN
       y los imputa con la mediana.
    3. Conserva registros dentro de los rangos fisiológicos definidos en `RANGOS_ENTRENAMIENTO`
       (evita descartar adultos mayores o pacientes de alto riesgo reales).
    Devuelve (df_limpio, estadisticas_limpieza) preservando el índice original.
    """
    n_crudo = int(len(df))
    df = df.drop(columns=["outcome"], errors="ignore")
    df = df[FEATURES].copy()

    ceros_imputados = {}
    for col in ["glucosa", "presion_arterial", "bmi"]:
        ceros_imputados[col] = int((df[col] == 0).sum())
        df[col] = df[col].replace(0, np.nan)

    total_nulos = int(df.isna().sum().sum())
    medianas = df.median()
    df = df.fillna(medianas)

    # Filtro por rangos fisiológicos consistentes con el formulario web
    mask = pd.Series(True, index=df.index)
    for col, (lo, hi) in RANGOS_ENTRENAMIENTO.items():
        mask &= df[col].between(lo, hi)
    df_limpio = df[mask].copy()
    fuera_rango = int(len(df) - len(df_limpio))

    stats = {
        "n_crudo": n_crudo,
        "ceros_imputados": ceros_imputados,
        "total_ceros_imputados": total_nulos,
        "fuera_rango_eliminados": fuera_rango,
        "n_final": int(len(df_limpio)),
        "medianas_imputacion": {k: round(float(v), 2) for k, v in medianas.items()},
    }
    print(
        f"Crudos: {n_crudo} | ceros imputados: {total_nulos} ({ceros_imputados}) | "
        f"fuera de rango fisiológico: {fuera_rango} | filas finales: {len(df_limpio)}"
    )
    return df_limpio, stats


def cargar_mysql(df):
    db.init_schema()
    conn = db.get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE TABLE dataset_historico")
            cur.executemany(
                "INSERT INTO dataset_historico (edad,bmi,glucosa,presion_arterial) VALUES (%s,%s,%s,%s)",
                [tuple(float(v) for v in r) for r in df[FEATURES].itertuples(index=False)],
            )
        conn.commit()
        print(f"{len(df)} registros cargados en MySQL (dataset_historico).")
    finally:
        conn.close()


def leer_desde_mysql():
    conn = db.get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT edad,bmi,glucosa,presion_arterial FROM dataset_historico ORDER BY id ASC"
            )
            return pd.DataFrame(cur.fetchall(), dtype=float)[FEATURES]
    finally:
        conn.close()


def justificar_k(X, rango=range(2, 11)):
    inercias, siluetas, dbis, chis = [], [], [], []
    ks = list(rango)
    for k in ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X)
        inercias.append(float(km.inertia_))
        siluetas.append(float(silhouette_score(X, km.labels_)))
        dbis.append(float(davies_bouldin_score(X, km.labels_)))
        chis.append(float(calinski_harabasz_score(X, km.labels_)))

    fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.2))
    ax[0].plot(ks, inercias, "o-", color=TEAL, lw=2)
    ax[0].axvline(K_FINAL, color="#B3261E", ls="--", lw=1.2)
    ax[0].set(title="Método del Codo (Inercia)", xlabel="k", ylabel="Inercia (menor es mejor)")

    ax[1].plot(ks, siluetas, "s-", color=TEAL, lw=2)
    ax[1].axvline(K_FINAL, color="#B3261E", ls="--", lw=1.2)
    ax[1].set(title="Coeficiente de Silueta", xlabel="k", ylabel="Silueta (mayor es mejor)")

    # ax[2].plot(ks, dbis, "^-", color=TEAL, lw=2)
    # ax[2].axvline(K_FINAL, color="#B3261E", ls="--", lw=1.2)
    # ax[2].set(title="Índice Davies-Bouldin", xlabel="k", ylabel="DBI (menor es mejor)")

    for a in ax:
        a.grid(alpha=0.25)
        a.set_xticks(ks)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, "codo_silueta.png"), dpi=150)
    plt.close(fig)

    tabla = [
        {
            "k": k,
            "inercia": round(i, 2),
            "silueta": round(s, 4),
            "davies_bouldin": round(d, 4),
            "calinski_harabasz": round(c, 1),
        }
        for k, i, s, d, c in zip(ks, inercias, siluetas, dbis, chis)
    ]
    print("\n k |  inercia | silueta | davies_b | calinski_h")
    for t in tabla:
        print(
            f"{t['k']:>2} | {t['inercia']:>8} | {t['silueta']:>7} | "
            f"{t['davies_bouldin']:>8} | {t['calinski_harabasz']:>10}"
        )
    return tabla


def nombrar_clusters(centros_z):
    """
    Asigna cada clúster a su perfil clínico en `PERFILES_ORDEN` mediante asignación húngara
    sobre los centroides estandarizados (z-scores de edad, bmi, glucosa, presion_arterial).
    """
    edad, bmi, glu, pa = centros_z.T
    score = np.vstack([
        -(edad + bmi + glu + pa),                         # Metabolismo Óptimo: todo bajo
        0.8 * pa + 0.6 * bmi - 1.2 * glu - 0.5 * edad,    # Riesgo Hipertensivo y Sobrepeso: PA+BMI altos, glucosa baja
        1.2 * edad + 0.5 * glu + 0.5 * pa - 0.5 * bmi,    # Resistencia Glucémica Temprana: mayor edad + glucosa/PA elevadas
        1.5 * glu + 1.2 * bmi + 0.4 * pa,                 # Seguimiento Prioritario: hiperglucemia severa + obesidad marcada
    ])  # filas = perfiles en PERFILES_ORDEN, columnas = clústeres
    perfil_idx, cluster_idx = linear_sum_assignment(-score)
    return {int(c): PERFILES_ORDEN[p] for p, c in zip(perfil_idx, cluster_idx)}


def main():
    sin_mysql = "--sin-mysql" in sys.argv
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(IMG_DIR, exist_ok=True)

    cols = [
        "embarazos", "glucosa", "presion_arterial", "pliegue",
        "insulina", "bmi", "pedigri", "edad", "outcome",
    ]
    crudo = pd.read_csv(CSV_PIMA, header=None, names=cols)
    # `outcome` se guarda aparte SOLO para auditoría académica post-hoc (jamás entra a MySQL ni al modelo)
    outcome_audit = crudo["outcome"].copy()

    df_limpio, stats_limpieza = limpiar(crudo)
    outcome_alineado = outcome_audit.loc[df_limpio.index].reset_index(drop=True)
    df_sin_indice = df_limpio.reset_index(drop=True)

    if sin_mysql:
        datos = df_sin_indice
    else:
        cargar_mysql(df_sin_indice)
        datos = leer_desde_mysql()

    scaler = StandardScaler()
    X = scaler.fit_transform(datos[FEATURES])

    tabla_k = justificar_k(X)

    modelo = KMeans(n_clusters=K_FINAL, n_init=20, random_state=RANDOM_STATE).fit(X)
    sil = float(silhouette_score(X, modelo.labels_))
    dbi = float(davies_bouldin_score(X, modelo.labels_))
    chi = float(calinski_harabasz_score(X, modelo.labels_))
    print(
        f"\nModelo final k={K_FINAL} | silueta={sil:.4f} | "
        f"DBI={dbi:.4f} | CH={chi:.1f} | inercia={modelo.inertia_:.2f}"
    )

    mapa = nombrar_clusters(modelo.cluster_centers_)
    centros = scaler.inverse_transform(modelo.cluster_centers_)
    conteos = np.bincount(modelo.labels_, minlength=K_FINAL)
    total_pacientes = int(len(datos))

    resumen = []
    for c in range(K_FINAL):
        mask_c = modelo.labels_ == c
        prev_posthoc = round(float(outcome_alineado[mask_c].mean() * 100), 1)
        resumen.append({
            "cluster": c,
            "perfil": mapa[c],
            "pacientes": int(conteos[c]),
            "porcentaje": round(float(conteos[c]) / total_pacientes * 100, 1),
            "prevalencia_posthoc": prev_posthoc,
            **{f: round(float(centros[c][i]), 1) for i, f in enumerate(FEATURES)},
        })
    resumen.sort(key=lambda r: PERFILES_ORDEN.index(r["perfil"]))

    # PCA (n_components=2) únicamente para proyección y visualización
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    P = pca.fit_transform(X)
    Pc = pca.transform(modelo.cluster_centers_)

    fig, ax = plt.subplots(figsize=(7.8, 5.6))
    for perfil in PERFILES_ORDEN:
        c = next(k for k, v in mapa.items() if v == perfil)
        col = COLORES_PERFIL[perfil]
        m = modelo.labels_ == c
        ax.scatter(
            P[m, 0], P[m, 1], s=18, alpha=0.55, color=col,
            label=f"{perfil} (n={conteos[c]})",
        )
        ax.scatter(
            Pc[c, 0], Pc[c, 1], marker="X", s=220, color=col,
            edgecolor=INK, lw=1.6, zorder=5,
        )
    var_pc1 = round(float(pca.explained_variance_ratio_[0]) * 100, 1)
    var_pc2 = round(float(pca.explained_variance_ratio_[1]) * 100, 1)
    var_total = round(float(pca.explained_variance_ratio_.sum()) * 100, 1)
    ax.set(
        xlabel=f"Componente 1 ({var_pc1:.1f}% varianza)",
        ylabel=f"Componente 2 ({var_pc2:.1f}% varianza)",
        title="Proyección PCA de los perfiles metabólicos (X = centroides)",
    )
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, "pca_clusters.png"), dpi=150)
    plt.close(fig)

    # Datos ligeros de PCA para graficar al nuevo paciente en tiempo real en la web
    orden_idx = {nombre: i for i, nombre in enumerate(PERFILES_ORDEN)}
    pca_puntos = [
        [round(float(P[i, 0]), 2), round(float(P[i, 1]), 2), orden_idx[mapa[int(modelo.labels_[i])]]]
        for i in range(len(P))
    ]
    pca_centroides = [
        {
            "cluster": c,
            "perfil": mapa[c],
            "orden": orden_idx[mapa[c]],
            "x": round(float(Pc[c, 0]), 3),
            "y": round(float(Pc[c, 1]), 3),
        }
        for c in range(K_FINAL)
    ]
    pca_centroides.sort(key=lambda d: d["orden"])
    pca_limites = {
        "xmin": round(float(P[:, 0].min()) - 0.4, 2),
        "xmax": round(float(P[:, 0].max()) + 0.4, 2),
        "ymin": round(float(P[:, 1].min()) - 0.4, 2),
        "ymax": round(float(P[:, 1].max()) + 0.4, 2),
    }

    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.joblib"))
    joblib.dump(modelo, os.path.join(MODELS_DIR, "modelo_kmeans.joblib"))
    joblib.dump(pca, os.path.join(MODELS_DIR, "pca.joblib"))

    with open(os.path.join(MODELS_DIR, "perfiles.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "mapa_clusters": {str(k): v for k, v in mapa.items()},
                "orden_perfiles": PERFILES_ORDEN,
                "colores": COLORES_PERFIL,
                "perfiles": PERFILES_META,
                "resumen": resumen,
                "tabla_k": tabla_k,
                "k_final": K_FINAL,
                "silueta_final": round(sil, 4),
                "davies_bouldin_final": round(dbi, 4),
                "calinski_harabasz_final": round(chi, 1),
                "inercia_final": round(float(modelo.inertia_), 2),
                "varianza_pca": [var_pc1, var_pc2],
                "varianza_total_pca": var_total,
                "n_registros": total_pacientes,
                "limpieza": stats_limpieza,
                "pca_centroides": pca_centroides,
                "pca_limites": pca_limites,
                "pca_puntos": pca_puntos,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\nCentroides desescalados (y validación externa post-hoc con outcome excluido del entrenamiento):")
    print(pd.DataFrame(resumen).to_string(index=False))
    print("\nArchivos guardados en /models y /static/img")


if __name__ == "__main__":
    main()