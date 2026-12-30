import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve

from .datos import RAIZ


def guardar(nombre):
    plt.grid(axis="y", color="#e1e5e8")
    plt.tight_layout()
    plt.savefig(RAIZ / "graficas" / nombre, dpi=150)
    plt.close()


def graficar(y, prob, deciles):
    (RAIZ / "graficas").mkdir(exist_ok=True)
    falsos, verdaderos, _ = roc_curve(y, prob)
    auc = roc_auc_score(y, prob)

    plt.figure(figsize=(7, 5))
    plt.plot(falsos, verdaderos, color="#16537e", label=f"Regresión logística (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Azar")
    plt.xlabel("Tasa de falsos positivos")
    plt.ylabel("Tasa de verdaderos positivos")
    plt.title("Curva ROC en la muestra de prueba")
    plt.legend()
    guardar("roc.png")

    grupo = deciles["risk_decile"]
    observado = deciles["observed_default_rate_pct"]
    estimado = deciles["average_predicted_pd_pct"]

    plt.figure(figsize=(8, 4.8))
    plt.bar(grupo, observado, color="#16537e", width=0.65, zorder=2)
    plt.xticks(grupo)
    plt.xlabel("Decil de menor a mayor riesgo estimado")
    plt.ylabel("Clientes que incumplieron (%)")
    plt.title("Incumplimiento observado en los 6.000 clientes de prueba")
    guardar("incumplimiento.png")

    # Cada punto representa 600 clientes con probabilidades parecidas.
    plt.figure(figsize=(7, 5))
    plt.plot([0, 75], [0, 75], "--", color="gray", label="Estimación igual a lo observado")
    plt.scatter(estimado, observado, color="#16537e", s=38, zorder=3, label="Deciles de prueba")
    noveno = deciles.loc[grupo == 9].iloc[0]
    x = noveno["average_predicted_pd_pct"]
    y9 = noveno["observed_default_rate_pct"]
    plt.scatter(x, y9, color="#ad4816", s=48, zorder=4)
    plt.annotate(f"Decil 9\n{x:.2f} % estimado\n{y9:.2f} % observado",
                 xy=(x, y9), xytext=(8, 46), arrowprops={"arrowstyle": "->"})
    plt.xlabel("Probabilidad media estimada (%)")
    plt.ylabel("Incumplimiento observado (%)")
    plt.title("Calibración por decil")
    plt.legend(loc="lower right")
    guardar("calibracion.png")
