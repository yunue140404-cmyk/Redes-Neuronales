"""
Red de Hopfield (memoria asociativa) con patrones binarios de letras 7x7.
Redes Neuronales - TESI - 3er parcial.

  - Entrenamiento : regla de Hebb  W = (1/N) * sum_p  x_p x_p^T , con diagonal en cero.
  - Recuperacion  : actualizacion asincrona (una neurona a la vez, orden aleatorio).
  - Energia       : E(s) = -1/2 * s^T W s   (no aumenta con cada actualizacion asincrona).
  - Un patron distorsionado se introduce como estado inicial y la red evoluciona hasta un estado estable.

Uso:  python hopfield.py                # demo con A y B, 25 % de ruido
      python hopfield.py --letras ABC --ruido 0.3 --semilla 7
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FILAS = COLS = 7
LETRAS = {
    "A": ["...#...", "..#.#..", ".#...#.", ".#...#.", ".#####.", ".#...#.", ".#...#."],
    "B": [".####..", ".#...#.", ".#...#.", ".####..", ".#...#.", ".#...#.", ".####.."],
    "C": ["..###..", ".#...#.", ".#.....", ".#.....", ".#.....", ".#...#.", "..###.."],
}


def letra_a_vector(letra):
    """Convierte la matriz de texto de una letra en un vector bipolar (+1 = '#', -1 = '.')."""
    if letra not in LETRAS:
        raise ValueError(f"Letra no disponible: {letra}. Opciones: {', '.join(LETRAS)}")
    filas = LETRAS[letra]
    if len(filas) != FILAS or any(len(f) != COLS for f in filas):
        raise ValueError(f"La letra {letra} debe ser de {FILAS}x{COLS}")
    return np.array([1 if c == "#" else -1 for f in filas for c in f], dtype=int)


class Hopfield:
    """Red de Hopfield discreta con neuronas bipolares (+1 / -1)."""

    def __init__(self, n_neuronas):
        self.n = n_neuronas
        self.W = np.zeros((n_neuronas, n_neuronas))

    def entrenar(self, patrones):
        """Regla de Hebb: W = (1/N) * suma de productos externos; sin autoconexiones (w_ii = 0)."""
        P = np.asarray(patrones)
        if P.ndim != 2 or P.shape[1] != self.n:
            raise ValueError("Los patrones deben ser una matriz (k, n_neuronas)")
        if not np.all(np.isin(P, (-1, 1))):
            raise ValueError("Los patrones deben ser bipolares (+1 / -1)")
        self.W = (P.T @ P) / self.n
        np.fill_diagonal(self.W, 0.0)
        return self

    def energia(self, s):
        return float(-0.5 * s @ self.W @ s)

    def recuperar(self, s0, max_barridos=50, rng=None):
        """Actualizacion asincrona por barridos (cada barrido visita todas las neuronas en orden aleatorio).
        Devuelve la lista de estados (uno por barrido, incluido el inicial) y la de energias."""
        rng = rng or np.random.default_rng()
        s = np.array(s0, dtype=int)
        estados, energias = [s.copy()], [self.energia(s)]
        for _ in range(max_barridos):
            cambio = False
            for i in rng.permutation(self.n):
                h = self.W[i] @ s
                nuevo = 1 if h > 0 else (-1 if h < 0 else s[i])   # si h = 0 se conserva el estado
                if nuevo != s[i]:
                    s[i] = nuevo
                    cambio = True
            estados.append(s.copy()); energias.append(self.energia(s))
            if not cambio:
                break
        return estados, energias


def agregar_ruido(patron, proporcion, rng):
    """Invierte aleatoriamente una proporcion de los bits del patron."""
    s = patron.copy()
    k = int(round(proporcion * len(s)))
    idx = rng.choice(len(s), size=k, replace=False)
    s[idx] *= -1
    return s


def clasificar(final, patrones, nombres):
    """Etiqueta el estado final: patron almacenado, patron invertido (-patron) o estado espurio."""
    for p, nombre in zip(patrones, nombres):
        if np.array_equal(final, p):
            return nombre
    for p, nombre in zip(patrones, nombres):
        if np.array_equal(final, -p):
            return "-" + nombre
    return "espurio"


def a_texto(s):
    """Dibuja el estado de la red en consola ('#' = +1, '.' = -1)."""
    return "\n".join("".join("#" if s[r * COLS + c] == 1 else "." for c in range(COLS)) for r in range(FILAS))


def graficar_convergencia(estados, energias, ruta, titulo):
    k = len(estados)
    fig, ax = plt.subplots(1, k, figsize=(1.8 * k, 2.3))
    ax = np.atleast_1d(ax)
    for j, (s, e) in enumerate(zip(estados, energias)):
        ax[j].imshow(s.reshape(FILAS, COLS), cmap="gray_r", vmin=-1, vmax=1)
        ax[j].set_xticks([]); ax[j].set_yticks([])
        ax[j].set_title(("Entrada con ruido" if j == 0 else f"Iteración {j}") + f"\nE = {e:.2f}", fontsize=8)
    fig.suptitle(titulo, fontsize=10); plt.tight_layout(); plt.savefig(ruta, dpi=150); plt.close()


def demo(letras="AB", ruido=0.25, semilla=3, ruta="resultados/hopfield_convergencia.png"):
    rng = np.random.default_rng(semilla)
    nombres = list(letras)
    patrones = [letra_a_vector(l) for l in nombres]
    red = Hopfield(FILAS * COLS).entrenar(patrones)
    objetivo = rng.integers(len(nombres))
    entrada = agregar_ruido(patrones[objetivo], ruido, rng)
    estados, energias = red.recuperar(entrada, rng=rng)
    resultado = clasificar(estados[-1], patrones, nombres)
    print(f"Patrones almacenados: {', '.join(nombres)} | patron original: {nombres[objetivo]} | ruido: {ruido:.0%}")
    for j, (s, e) in enumerate(zip(estados, energias)):
        print(f"\n--- {'Entrada con ruido' if j == 0 else f'Iteracion {j}'}  (energia = {e:.3f}) ---")
        print(a_texto(s))
    print(f"\nResultado: la red se estabilizo en {len(estados) - 1} iteraciones -> {resultado}")
    graficar_convergencia(estados, energias, ruta, f"Recuperación de '{nombres[objetivo]}' con {ruido:.0%} de ruido → {resultado}")
    return resultado


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Demo de la red de Hopfield")
    ap.add_argument("--letras", default="AB", help="letras a almacenar (A, B, C)")
    ap.add_argument("--ruido", type=float, default=0.25, help="proporcion de bits invertidos (0 a 1)")
    ap.add_argument("--semilla", type=int, default=3)
    a = ap.parse_args()
    if not 0 <= a.ruido <= 1:
        raise SystemExit("[ERROR] --ruido debe estar entre 0 y 1")
    try:
        demo(a.letras.upper(), a.ruido, a.semilla)
    except ValueError as e:
        raise SystemExit(f"[ERROR] {e}")
