from src.datos import leer_datos, revisar
from src.muestras import preparar
from src.modelo import entrenar
from src.prueba import evaluar
from src.graficas import graficar


def main():
    datos = leer_datos()
    revisar(datos)
    entrenamiento, validacion, prueba = preparar(datos)
    modelo = entrenar(entrenamiento, validacion)
    deciles, probabilidades = evaluar(modelo, entrenamiento, prueba)
    graficar(prueba["default"], probabilidades, deciles)


if __name__ == "__main__":
    main()
