import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve

from .datos import TABLAS, guardar_resumen
from .modelo import variables


def comparar_deciles(y, prob):
    clientes = pd.DataFrame({"observado": y, "probabilidad": prob})
    clientes["risk_decile"] = pd.qcut(prob, 10, labels=False) + 1
    deciles = clientes.groupby("risk_decile").agg(
        clients=("observado", "size"),
        defaults=("observado", "sum"),
        observed_default_rate=("observado", "mean"),
        average_predicted_pd=("probabilidad", "mean"),
    ).reset_index()
    deciles["observed_default_rate_pct"] = 100 * deciles["observed_default_rate"]
    deciles["average_predicted_pd_pct"] = 100 * deciles["average_predicted_pd"]
    deciles.to_csv(TABLAS / "deciles.csv", index=False)
    return deciles


def calcular_psi(prob_entrenamiento, prob_prueba):
    # Para comparar las dos muestras, uso los mismos cortes en ambas.
    _, cortes = pd.qcut(prob_entrenamiento, 10, retbins=True)
    cortes[0] = -np.inf
    cortes[-1] = np.inf
    grupos_entreno = pd.cut(pd.Series(prob_entrenamiento), cortes)
    grupos_prueba = pd.cut(pd.Series(prob_prueba), cortes)
    tabla = pd.DataFrame({
        "train_pct": grupos_entreno.value_counts(sort=False, normalize=True),
        "test_pct": grupos_prueba.value_counts(sort=False, normalize=True),
    })

    # El logaritmo no está definido en cero.
    a = tabla["train_pct"].clip(lower=0.000001)
    b = tabla["test_pct"].clip(lower=0.000001)
    tabla["train_pct_adjusted"] = a
    tabla["test_pct_adjusted"] = b
    tabla["psi_component"] = (b - a) * np.log(b / a)
    tabla.rename_axis("score_band").to_csv(TABLAS / "psi_por_grupo.csv")

    psi = tabla["psi_component"].sum()
    if psi < 0.10:
        cambio = "pequeño"
    elif psi < 0.25:
        cambio = "moderado"
    else:
        cambio = "grande"
    pd.DataFrame([{
        "comparison": "train_vs_test",
        "psi_total": psi,
        "interpretation": cambio,
        "limitation": "Las dos muestras son del mismo periodo.",
    }]).to_csv(TABLAS / "psi.csv", index=False)


def evaluar(modelo, entrenamiento, prueba):
    y = prueba["default"]
    prob = modelo.predict_proba(prueba[variables])[:, 1]
    auc = roc_auc_score(y, prob)

    # El KS es la mayor separación entre ambas tasas en la curva ROC.
    falsos, verdaderos, cortes = roc_curve(y, prob)
    diferencia = verdaderos - falsos
    i = np.argmax(diferencia)

    # ¿Cuánto mejora el error si uso el modelo en lugar de una tasa para todos?
    tasa = entrenamiento["default"].mean()
    referencia = brier_score_loss(y, np.full(len(y), tasa))
    brier = brier_score_loss(y, prob)
    guardar_resumen({
        "test_clients": len(y),
        "test_defaults": y.sum(),
        "auc": auc,
        "gini": 2 * auc - 1,
        "ks": diferencia[i],
        "ks_threshold": cortes[i],
        "ks_tpr": verdaderos[i],
        "ks_fpr": falsos[i],
        "observed_default_rate": y.mean(),
        "average_predicted_pd": prob.mean(),
        "observed_to_expected_ratio": y.mean() / prob.mean(),
        "brier_score": brier,
        "baseline_brier_score": referencia,
        "brier_skill_score": 1 - brier / referencia,
    }, "prueba.csv")

    deciles = comparar_deciles(y, prob)
    prob_entrenamiento = modelo.predict_proba(entrenamiento[variables])[:, 1]
    calcular_psi(prob_entrenamiento, prob)
    print(f"AUC en prueba = {auc:.4f}")
    print(f"Incumplimiento observado = {y.mean():.2%}. Promedio estimado = {prob.mean():.2%}.")
    return deciles, prob
