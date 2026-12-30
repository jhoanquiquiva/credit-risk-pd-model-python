import pandas as pd
from sklearn.model_selection import train_test_split

from .datos import RAIZ, TABLAS, guardar_resumen


def preparar(datos):
    # Cada bloque abarca seis meses. La primera columna es el mes más reciente.
    atrasos = datos[[f"X{i}" for i in range(6, 12)]]
    facturas = datos[[f"X{i}" for i in range(12, 18)]]
    pagos = datos[[f"X{i}" for i in range(18, 24)]]

    base = pd.DataFrame()
    base["client_id"] = datos["ID"]
    base["default"] = datos["Y"]
    base["credit_limit"] = datos["X1"]
    base["sex"] = datos["X2"]
    # Agrupo los códigos que UCI no detalla en la categoría "otros".
    base["education"] = datos["X3"].replace({0: 4, 5: 4, 6: 4})
    base["marital_status"] = datos["X4"].replace({0: 3})
    base["age"] = datos["X5"]
    base["has_recent_delay"] = (datos["X6"] > 0).astype(int)
    base["has_severe_recent_delay"] = (datos["X6"] >= 2).astype(int)
    base["months_with_delay"] = (atrasos > 0).sum(axis=1)
    base["months_with_severe_delay"] = (atrasos >= 2).sum(axis=1)
    base["max_repayment_delay"] = atrasos.max(axis=1)
    base["avg_bill_amount"] = facturas.mean(axis=1)
    base["avg_payment_amount"] = pagos.mean(axis=1)

    # Reservo 20 % para prueba y un cuarto del 80 % restante para validación.
    desarrollo, prueba = train_test_split(
        base.index, test_size=0.20, stratify=base["default"], random_state=42
    )
    entrenamiento, validacion = train_test_split(
        desarrollo, test_size=0.25, stratify=base.loc[desarrollo, "default"], random_state=42
    )

    # Calculo el límite con entrenamiento para que la prueba no influya en el ajuste.
    uso = base["avg_bill_amount"] / base["credit_limit"]
    limite = uso.loc[entrenamiento].quantile(0.99)
    base["avg_credit_utilization"] = uso.clip(0, limite)
    base["has_negative_utilization"] = (uso < 0).astype(int)
    base["is_over_limit"] = (uso > 1).astype(int)
    base["has_extreme_utilization"] = (uso > limite).astype(int)

    meses_sin_pago = pd.Series(0, index=base.index)
    for mes in range(6):
        factura_positiva = facturas.iloc[:, mes] > 0
        pago_cero = pagos.iloc[:, mes] == 0
        meses_sin_pago += (factura_positiva & pago_cero).astype(int)
    base["months_no_payment_with_positive_bill"] = meses_sin_pago

    control = {
        "total_rows": len(base),
        "total_columns": len(base.columns),
        "distinct_clients": base["client_id"].nunique(),
        "duplicate_clients": base["client_id"].duplicated().sum(),
        "missing_values": base.isna().sum().sum(),
        "observed_defaults": base["default"].sum(),
        "observed_default_rate": base["default"].mean(),
        "utilization_cap_train_p99": limite,
    }
    guardar_resumen(control, "control_base.csv")
    if len(base) != 30000 or control["distinct_clients"] != len(base) or control["missing_values"]:
        raise ValueError("Se esperan 30.000 clientes distintos, sin datos faltantes. Revisa control_base.csv.")

    carpeta = RAIZ / "data" / "processed"
    carpeta.mkdir(parents=True, exist_ok=True)
    base.to_csv(carpeta / "base.csv", index=False)
    muestras = {"train": entrenamiento, "validation": validacion, "test": prueba}
    resumen = []
    for nombre, indices in muestras.items():
        muestra = base.loc[indices]
        muestra.to_csv(carpeta / f"{nombre}.csv", index=False)
        y = muestra["default"]
        resumen.append({
            "sample": nombre, "clients": len(y), "defaults": y.sum(),
            "default_rate": y.mean(), "default_rate_pct": y.mean() * 100,
        })
    pd.DataFrame(resumen).to_csv(TABLAS / "muestras.csv", index=False)
    return base.loc[entrenamiento], base.loc[validacion], base.loc[prueba]
