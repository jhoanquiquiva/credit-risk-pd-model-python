# Cómo revisé el modelo

El AUC fue [0,7563 en validación](../resultados/validacion.csv) y [0,7431 en prueba](../resultados/prueba.csv). Para interpretar el segundo valor, imagino que elijo al azar un cliente que incumplió y otro que pagó. El modelo le asigna mayor riesgo al primero en aproximadamente el 74 % de las parejas, contando los empates a la mitad.

## ¿Qué tanto se acerca la probabilidad al resultado observado?

En el [noveno decil](../resultados/deciles.csv) hubo 239 incumplimientos entre 600 clientes. La tasa observada fue 39,83 % y la probabilidad promedio fue 34,39 %. La diferencia es de 5,44 puntos porcentuales. En el décimo decil el modelo sobreestimó el riesgo por unos 3,37 puntos.

La [gráfica de incumplimiento por decil](../graficas/incumplimiento.png) también muestra que la tasa baja un poco del cuarto al quinto grupo. El orden por riesgo estimado no siempre coincide con el observado.

## ¿Qué gano frente a usar un promedio?

Como referencia, le asigné a cada cliente la tasa de incumplimiento de entrenamiento. Después comparé el promedio de los errores al cuadrado entre las probabilidades y los valores de 0 o 1. Esta medida se conoce como Brier.

| Predicción | Brier en prueba |
|---|---:|
| Misma tasa para todos | 0,1723 |
| Regresión logística | 0,1396 |

El error bajó un 18,95 % frente a esa referencia. En [prueba.py](../src/prueba.py) también calculé el Gini (0,4861) y el KS (0,3852). El punto de mayor separación en la curva ROC por sí solo no indica a quién aprobarle un crédito.

## Qué falta por comprobar

Para el índice de estabilidad poblacional (PSI) usé los mismos [cortes de entrenamiento](../resultados/psi_por_grupo.csv) en ambas muestras. El [PSI fue 0,0011](../resultados/psi.csv). Las distribuciones se parecen, algo esperable al dividir al azar una misma base.

Los [coeficientes](../resultados/coeficientes.csv) muestran asociaciones con el incumplimiento. Por ejemplo, el atraso reciente tiene un coeficiente positivo. Con estos datos no puedo atribuirle una causa ni asumir que la relación se mantiene en Colombia. También faltaría revisar diferencias entre grupos de clientes, en especial porque el modelo incluye datos demográficos.
