"""
Red de Kohonen (Mapa Autoorganizado, SOM) para agrupamiento de datos 2D.
Redes Neuronales - TESI - 3er parcial.

  - Topologia  : rejilla rectangular de m x n neuronas; cada neurona tiene un vector de pesos en el espacio de entrada.
  - Aprendizaje: no supervisado y competitivo. Para cada muestra x se busca la neurona ganadora (BMU, la de menor
                 distancia euclidiana) y se acercan al dato sus pesos y los de sus vecinas:
                     w_j <- w_j + alfa(t) * h(j, BMU, t) * (x - w_j)
                     h = exp(-d^2 / (2 sigma(t)^2)),  d = distancia entre neuronas en la rejilla
                 alfa(t) y sigma(t) decrecen exponencialmente con el tiempo.
  - Datos      : puntos 2D generados con una mezcla de gaussianas (se conocen las etiquetas reales solo para evaluar).

Uso:  python som.py                      # mapa 3x3 sobre 4 grupos
      python som.py --filas 2 --cols 2   # mapa 2x2
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CENTROS = np.array([[1.0, 1.0], [1.0, 5.0], [5.0, 1.0], [5.0, 5.0]])


def generar_datos(n_por_grupo=150, desv=0.6, semilla=0):
    """Mezcla de 4 gaussianas 2D. Devuelve datos normalizados a [0, 1] y las etiquetas reales."""
    rng = np.random.default_rng(semilla)
    X = np.vstack([rng.normal(c, desv, size=(n_por_grupo, 2)) for c in CENTROS])
    y = np.repeat(np.arange(len(CENTROS)), n_por_grupo)
    X = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))
    return X, y


class SOM:
    def __init__(self, filas, cols, dim, alfa0=0.5, sigma0=None, semilla=0):
        if filas < 1 or cols < 1 or filas * cols < 2:
            raise ValueError("La rejilla debe tener al menos 2 neuronas")
        if not 0 < alfa0 <= 1:
            raise ValueError("alfa0 debe estar en (0, 1]")
        self.filas, self.cols, self.dim = filas, cols, dim
        self.alfa0 = alfa0
        self.sigma0 = sigma0 if sigma0 is not None else max(filas, cols) / 2
        self.rng = np.random.default_rng(semilla)
        self.W = self.rng.random((filas * cols, dim))                       # pesos aleatorios en [0, 1]
        self.pos = np.array([(r, c) for r in range(filas) for c in range(cols)], dtype=float)

    def bmu(self, x):
        """Indice de la neurona ganadora (menor distancia euclidiana)."""
        return int(np.argmin(((self.W - x) ** 2).sum(axis=1)))

    def error_cuantizacion(self, X):
        d = np.sqrt(((X[:, None, :] - self.W[None, :, :]) ** 2).sum(axis=2))
        return float(d.min(axis=1).mean())

    def error_topografico(self, X):
        """Fraccion de muestras cuya 1.a y 2.a ganadora no son vecinas en la rejilla (calidad de la topologia)."""
        d = ((X[:, None, :] - self.W[None, :, :]) ** 2).sum(axis=2)
        dos = np.argsort(d, axis=1)[:, :2]
        dist = np.abs(self.pos[dos[:, 0]] - self.pos[dos[:, 1]]).max(axis=1)   # vecindad de 8 (Chebyshev)
        return float((dist > 1).mean())

    def entrenar(self, X, epocas=60, instantaneas=()):
        """Entrenamiento competitivo. Devuelve el historial del error de cuantizacion por epoca."""
        n = len(X)
        total = epocas * n
        tau = total / np.log(max(self.sigma0, 1.0) * 10)                    # sigma baja de sigma0 a ~0.1
        historial, snaps, t = [], {}, 0
        for ep in range(epocas):
            for i in self.rng.permutation(n):
                alfa = self.alfa0 * np.exp(-t / total * 3)                  # alfa: alfa0 -> alfa0*e^-3
                sigma = max(self.sigma0 * np.exp(-t / tau), 0.3)
                g = self.bmu(X[i])
                d2 = ((self.pos - self.pos[g]) ** 2).sum(axis=1)
                h = np.exp(-d2 / (2 * sigma ** 2))
                self.W += alfa * h[:, None] * (X[i] - self.W)
                t += 1
            historial.append(self.error_cuantizacion(X))
            if ep + 1 in instantaneas:
                snaps[ep + 1] = self.W.copy()
        self.snaps = snaps
        return historial

    def asignar_etiquetas(self, X, y):
        """Etiqueta cada neurona con la clase mayoritaria de los datos que gana y calcula la pureza global."""
        g = np.array([self.bmu(x) for x in X])
        etiquetas, aciertos = {}, 0
        for j in range(len(self.W)):
            idx = np.where(g == j)[0]
            if len(idx):
                clase = np.bincount(y[idx]).argmax()
                etiquetas[j] = (int(clase), len(idx))
                aciertos += int((y[idx] == clase).sum())
        return etiquetas, aciertos / len(X), g


def graficar_mapa(som, X, y, ruta, titulo, W=None):
    W = som.W if W is None else W
    plt.figure(figsize=(5.4, 5))
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap="tab10", s=10, alpha=.45)
    # lineas de la rejilla (conectan neuronas vecinas)
    P = W.reshape(som.filas, som.cols, 2)
    for r in range(som.filas):
        plt.plot(P[r, :, 0], P[r, :, 1], "k-", lw=1)
    for c in range(som.cols):
        plt.plot(P[:, c, 0], P[:, c, 1], "k-", lw=1)
    plt.scatter(W[:, 0], W[:, 1], c="red", s=70, edgecolors="k", zorder=5, label="Neuronas del mapa")
    plt.xlabel("x₁ (normalizado)"); plt.ylabel("x₂ (normalizado)"); plt.title(titulo, fontsize=10)
    plt.legend(fontsize=8, loc="upper left"); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(ruta, dpi=150); plt.close()


def demo_colores(lado=12, epocas=15, semilla=1, ruta="resultados/som_colores.png"):
    """Demo clasica: un SOM de lado x lado organiza colores RGB aleatorios en un mapa continuo."""
    rng = np.random.default_rng(semilla)
    X = rng.random((800, 3))
    som = SOM(lado, lado, 3, alfa0=0.6, semilla=semilla)
    ini = som.W.copy().reshape(lado, lado, 3)
    som.entrenar(X, epocas=epocas)
    fig, ax = plt.subplots(1, 2, figsize=(7, 3.6))
    ax[0].imshow(ini); ax[0].set_title("Inicial (pesos aleatorios)", fontsize=9)
    ax[1].imshow(np.clip(som.W.reshape(lado, lado, 3), 0, 1)); ax[1].set_title("Después del entrenamiento", fontsize=9)
    for a in ax: a.set_xticks([]); a.set_yticks([])
    plt.tight_layout(); plt.savefig(ruta, dpi=150); plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Demo de la red de Kohonen (SOM)")
    ap.add_argument("--filas", type=int, default=3)
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--alfa0", type=float, default=0.5)
    ap.add_argument("--epocas", type=int, default=60)
    ap.add_argument("--semilla", type=int, default=0)
    a = ap.parse_args()
    try:
        X, y = generar_datos(semilla=a.semilla)
        som = SOM(a.filas, a.cols, 2, alfa0=a.alfa0, semilla=a.semilla)
    except ValueError as e:
        raise SystemExit(f"[ERROR] {e}")
    inicial = som.W.copy()
    hist = som.entrenar(X, epocas=a.epocas, instantaneas=(5, 20))
    etiquetas, pureza, _ = som.asignar_etiquetas(X, y)
    graficar_mapa(som, X, y, "resultados/som_inicial.png", "Mapa inicial (pesos aleatorios)", W=inicial)
    graficar_mapa(som, X, y, "resultados/som_final.png", f"Mapa {a.filas}x{a.cols} entrenado")
    print(f"Mapa {a.filas}x{a.cols} | alfa0 = {a.alfa0} | sigma0 = {som.sigma0} | epocas = {a.epocas}")
    print(f"Error de cuantizacion: {som.error_cuantizacion(X):.4f} | error topografico: {som.error_topografico(X):.3f} | pureza: {pureza:.3f}")
    for j, (clase, n) in sorted(etiquetas.items()):
        print(f"  neurona {j} (fila {int(som.pos[j][0])}, col {int(som.pos[j][1])}): grupo {clase}, {n} muestras")
    demo_colores()
