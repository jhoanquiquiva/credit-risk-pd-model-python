# ¿Qué tan bien predice una regresión logística el incumplimiento en tarjetas de crédito?

Quería entender cómo se calcula la probabilidad de incumplimiento (PD) y cómo se revisa si el resultado tiene sentido. En esta práctica usé Python y los datos de [30.000 clientes de tarjetas de crédito de Taiwán](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients). El dato que se intenta predecir es si el cliente incumple el pago del mes siguiente.

## Lo que encontré

En la prueba, 1.327 de 6.000 clientes incumplieron. Es un **22,12 %**, muy cerca del **22,15 %** que estimó el modelo en promedio.

Después ordené a los clientes según su probabilidad estimada y los dividí en diez grupos de 600. Ahí se ve algo que el promedio deja por fuera. En el noveno grupo, el modelo estimó unos 206 incumplimientos y hubo 239. En el último, en cambio, estimó unos 435 y hubo 415.

![Comparación del porcentaje estimado y el observado en cada decil](graficas/calibracion.png)

En la [tabla por deciles](resultados/deciles.csv) se pueden revisar los diez grupos. El área bajo la [curva ROC](graficas/roc.png) fue 0,7431 en prueba. Esa medida me sirve para revisar cómo ordena el modelo a los clientes por riesgo. Para comparar los porcentajes usé la gráfica de arriba.

## Cómo correr el proyecto

Lo probé con Python 3.14 en Windows. Desde la carpeta del proyecto, en PowerShell, ejecuta lo siguiente.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe analisis.py
```

La primera vez se descarga la base 350 de UCI. Si el CSV ya está en `data/raw/`, el programa lo lee desde ahí. El modelo queda en `modelo.joblib` y los archivos con datos individuales se quedan en `data/`.

En [analisis.py](analisis.py) se ve el orden de los pasos. Dejé aparte [cómo preparé los datos](docs/preparacion.md) y [cómo interpreté los resultados](docs/resultados.md). La prueba usa clientes del mismo periodo que el entrenamiento. Queda pendiente revisar qué pasa con datos de meses posteriores.
