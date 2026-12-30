# De los datos de UCI a las muestras de trabajo

La base tiene [30.000 filas y 25 columnas](../resultados/resumen.csv). Cada fila corresponde a una persona. La columna `Y` vale 1 si incumplió el pago del mes siguiente. En toda la base hay [6.636 casos](../resultados/incumplimientos.csv) con ese resultado.

## Qué revisé antes de entrenar

Con [datos.py](../src/datos.py) conté los identificadores repetidos y los datos faltantes. Ambos conteos dieron cero. Al revisar los códigos encontré 345 casos de educación y 54 de estado civil que el diccionario no detalla. Los agrupé en “otros” para conservar las filas. Esto limita lo que puedo decir de esas categorías.

Las tablas de [columnas](../resultados/columnas.csv) y [controles](../resultados/revision.csv) muestran el detalle.

## Cómo resumí los seis meses

| Columnas de UCI | Qué representan | Ejemplo de lo que calculé |
|---|---|---|
| X1 a X5 | Cupo, sexo, educación, estado civil y edad | Códigos de educación y estado civil agrupados |
| X6 a X11 | Estado del pago | Meses con un código de atraso de 2 o más |
| X12 a X17 | Valor facturado | Factura promedio dividida por el cupo |
| X18 a X23 | Valor pagado | Pago promedio y meses con factura positiva y pago en cero |

En [muestras.py](../src/muestras.py) preparé 17 variables. El [modelo](../src/modelo.py) usa 12. Por ejemplo, incluye el indicador de atraso de dos meses o más en el registro más reciente y el número de meses que cumplen esa condición.

## Por qué separé las muestras antes de calcular el tope

Reservé el 20 % para prueba. Del 80 % restante tomé una cuarta parte para validación. Usé la semilla 42 y mantuve una proporción similar de incumplimientos en los tres grupos.

| [Muestra](../resultados/muestras.csv) | Clientes | Incumplimientos |
|---|---:|---:|
| Entrenamiento | 18.000 | 3.982 |
| Validación | 6.000 | 1.327 |
| Prueba | 6.000 | 1.327 |

El uso promedio del cupo puede ser negativo o pasar del 100 %. Calculé el percentil 99 solo con los 18.000 clientes de entrenamiento. Dio [1,0441](../resultados/control_base.csv). Apliqué el mismo tope a las tres muestras y llevé los valores negativos a cero. Conservé dos indicadores para saber qué casos quedaron por fuera de esos límites.

También ajusté la estandarización y la codificación de las categorías con entrenamiento. Así evité usar los datos de prueba para decidir cómo transformar las variables.
