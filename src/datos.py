from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo


RAIZ = Path(__file__).resolve().parents[1]
TABLAS = RAIZ / "resultados"


def leer_datos():
    carpeta = RAIZ / "data" / "raw"
    archivo = carpeta / "uci_default_credit_card_clients_raw.csv"
    if not archivo.exists():
        print("Descargando los datos de tarjetas de UCI...")
        carpeta.mkdir(parents=True, exist_ok=True)
        uci = fetch_ucirepo(id=350)
        partes = [uci.data.ids, uci.data.features, uci.data.targets]
        pd.concat(partes, axis=1).to_csv(archivo, index=False)
        uci.variables.to_csv(carpeta / "uci_variable_dictionary.csv", index=False)

    datos = pd.read_csv(archivo)
    columnas = ["ID", "Y"] + [f"X{i}" for i in range(1, 24)]
    faltan = set(columnas) - set(datos.columns)
    if faltan:
        raise ValueError(f"Faltan columnas en el CSV de UCI: {sorted(faltan)}")
    return datos


def guardar_resumen(valores, archivo):
    tabla = pd.Series(valores, name="value").rename_axis("metric")
    tabla.to_csv(TABLAS / archivo)


def revisar(datos):
    TABLAS.mkdir(exist_ok=True)
    incumplio = datos["Y"]
    resumen = {
        "total_rows": len(datos),
        "total_columns": len(datos.columns),
        "complete_duplicate_rows": datos.duplicated().sum(),
        "duplicated_id_rows": datos["ID"].duplicated(keep=False).sum(),
        "total_missing_values": datos.isna().sum().sum(),
        "non_default_count": (incumplio == 0).sum(),
        "default_count": (incumplio == 1).sum(),
        "observed_default_rate": incumplio.mean(),
    }
    guardar_resumen(resumen, "resumen.csv")

    # X18 a X23 son los pagos de los últimos seis meses.
    pagos = datos[[f"X{i}" for i in range(18, 24)]]
    controles = {
        "Valores de Y distintos de 0 o 1": (~incumplio.dropna().isin([0, 1])).sum(),
        "Sexo fuera de los códigos de UCI": (~datos["X2"].dropna().isin([1, 2])).sum(),
        "Educación sin código documentado": (~datos["X3"].dropna().isin([1, 2, 3, 4])).sum(),
        "Estado civil sin código documentado": (~datos["X4"].dropna().isin([1, 2, 3])).sum(),
        "Cupo de crédito menor o igual a cero": (datos["X1"] <= 0).sum(),
        "Edad fuera de 18 a 100 años": (~datos["X5"].dropna().between(18, 100)).sum(),
        "Clientes con algún pago negativo": (pagos < 0).any(axis=1).sum(),
    }
    pd.Series(controles, name="affected_rows").rename_axis("check").to_csv(TABLAS / "revision.csv")

    perfil = pd.DataFrame({
        "dtype": datos.dtypes,
        "missing_count": datos.isna().sum(),
        "unique_count": datos.nunique(dropna=False),
    })
    perfil.rename_axis("column").to_csv(TABLAS / "columnas.csv")

    frecuencias = incumplio.value_counts(dropna=False).sort_index().to_frame("count")
    frecuencias["pct"] = frecuencias["count"] / len(datos) * 100
    frecuencias.rename_axis("target").to_csv(TABLAS / "incumplimientos.csv")

    if not incumplio.isin([0, 1]).all() or (datos["X1"] <= 0).any():
        raise ValueError("Revisa Y y los cupos de crédito antes de entrenar.")
    print(f"De {len(datos)} clientes, {incumplio.sum()} incumplieron el pago del mes siguiente.")
