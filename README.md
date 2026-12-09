# Redes de Hopfield y Kohonen (SOM) — Tópicos avanzados del aprendizaje

Proyecto del **3er parcial de Redes Neuronales** · Tecnológico de Estudios Superiores de Ixtapaluca (TESI) · Ing. en Sistemas Computacionales.

Implementación desde cero con NumPy de dos redes:

- **Red de Hopfield** (memoria asociativa): almacena las letras A y B en una matriz de 7×7, recupera una letra distorsionada y muestra el estado y la energía en cada iteración.
- **Red de Kohonen / SOM** (agrupamiento no supervisado): organiza 600 puntos 2D de 4 grupos en un mapa de 3×3 neuronas y muestra cómo el mapa se acomoda sobre los datos.

## Archivos

| Archivo | Descripción |
|---|---|
| `hopfield.py` | Red de Hopfield: regla de Hebb, energía, recuperación asíncrona, demo en consola y gráfica |
| `som.py` | Red de Kohonen: entrenamiento competitivo con vecindad, métricas, gráficas y demo de colores |
| `experimentos.py` | Experimentos (ruido, capacidad, topologías, tasa de aprendizaje); genera `resultados/` |
| `pruebas.py` | 10 pruebas automáticas (`unittest`) |
| `resultados/` | Gráficas y `resultados.json` usados en el reporte |

## Instalación

Requiere Python 3.9 o superior.

```bash
pip install -r requirements.txt
```

## Ejecución

```bash
python hopfield.py                           # demo: letras A y B, 25 % de ruido (consola + resultados/hopfield_convergencia.png)
python hopfield.py --letras ABC --ruido 0.3  # otras letras y nivel de ruido (0 a 1)
python som.py                                # mapa 3x3 sobre 4 grupos (consola + gráficas en resultados/)
python som.py --filas 2 --cols 2 --alfa0 0.1 # otra topología y tasa de aprendizaje
python experimentos.py                       # todos los experimentos (tarda 1-2 minutos)
python pruebas.py                            # pruebas automáticas
```

## Parámetros principales

| Red | Parámetro | Valor por defecto |
|---|---|---|
| Hopfield | patrones | A y B (7×7 = 49 neuronas) |
| Hopfield | ruido de entrada | 25 % de los bits invertidos |
| Hopfield | actualización | asíncrona, orden aleatorio, hasta que no cambie ningún bit |
| Kohonen | topología | 3×3 |
| Kohonen | tasa de aprendizaje inicial (α₀) | 0.5, decae exponencialmente |
| Kohonen | radio de vecindad inicial (σ₀) | máx(filas, columnas)/2, decae exponencialmente |
| Kohonen | épocas | 60 (600 muestras por época) |

## Resultados principales

- **Hopfield (A y B):** recupera el patrón correcto en el 100 % de los intentos con hasta 25 % de ruido, 79 % con 40 % y 15 % con 50 %. Cuando falla, converge al otro patrón o al patrón invertido.
- **Hopfield con A, B y C:** B y C están muy correlacionadas (0.71) y la red deja de recordarlas bien; ejemplo de las limitaciones de capacidad.
- **Kohonen 3×3:** pureza de 99.5 %, error de cuantización 0.075, error topográfico 0.

## Referencias

Hopfield, J. J. (1982). Neural networks and physical systems with emergent collective computational abilities. *Proceedings of the National Academy of Sciences, 79*(8), 2554–2558. https://doi.org/10.1073/pnas.79.8.2554

Kohonen, T. (1982). Self-organized formation of topologically correct feature maps. *Biological Cybernetics, 43*(1), 59–69. https://doi.org/10.1007/BF00337288

## Integrantes

1.-Ramirez Gonzalez Yunuem Dessire
2.-Corro Hernandez Damaris Yurai
3.-Cruz Martinez Libni Itai
4.-Martinez Lopez Isaac Gael
5.- Reyes Reyes Guadalupe Arely
