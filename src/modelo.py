import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .datos import RAIZ, TABLAS, guardar_resumen


categorias = ["sex", "education", "marital_status"]
indicadores = ["has_severe_recent_delay", "has_negative_utilization", "has_extreme_utilization"]
numericas = [
    "credit_limit", "age", "months_with_severe_delay", "avg_payment_amount",
    "avg_credit_utilization", "months_no_payment_with_positive_bill",
]
variables = categorias + indicadores + numericas


def entrenar(entrenamiento, validacion):
    # Dejo los indicadores en 0 y 1. Solo estandarizo las variables numéricas.
    preparar = ColumnTransformer([
        ("categorical", OneHotEncoder(drop="first", handle_unknown="ignore"), categorias),
        ("numeric", StandardScaler(), numericas),
        ("binary", "passthrough", indicadores),
    ])
    regresion = LogisticRegression(max_iter=1000, random_state=42)
    modelo = Pipeline([("preprocessor", preparar), ("model", regresion)])
    modelo.fit(entrenamiento[variables], entrenamiento["default"])
    joblib.dump(modelo, RAIZ / "modelo.joblib")

    coeficientes = pd.DataFrame({
        "feature": preparar.get_feature_names_out(),
        "coefficient": regresion.coef_[0],
    })
    coeficientes["odds_ratio"] = np.exp(coeficientes["coefficient"])
    coeficientes = coeficientes.sort_values("coefficient", ascending=False)
    coeficientes.to_csv(TABLAS / "coeficientes.csv", index=False)

    # La segunda columna es la probabilidad de que el cliente incumpla.
    prob = modelo.predict_proba(validacion[variables])[:, 1]
    y = validacion["default"]
    auc = roc_auc_score(y, prob)
    brier = brier_score_loss(y, prob)
    tasa = entrenamiento["default"].mean()
    referencia = brier_score_loss(y, np.full(len(y), tasa))

    guardar_resumen({
        "training_clients": len(entrenamiento),
        "validation_clients": len(y),
        "original_feature_count": len(variables),
        "validation_auc": auc,
        "validation_gini": 2 * auc - 1,
        "observed_default_rate": y.mean(),
        "average_predicted_pd": prob.mean(),
        "observed_to_expected_ratio": y.mean() / prob.mean(),
        "validation_brier_score": brier,
        "brier_skill_score": 1 - brier / referencia,
    }, "validacion.csv")
    print(f"AUC en validación = {auc:.4f}")
    return modelo
