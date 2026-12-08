"""
Experimentos del 3er parcial (Redes Neuronales): Hopfield y Kohonen.
Genera resultados/resultados.json y las graficas del reporte.
Uso: python experimentos.py [hopfield|som|todo]      (por defecto: todo)
"""
import json
import os
import sys
import statistics as st

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import hopfield as hp
import som as sm

os.makedirs("resultados", exist_ok=True)
RUTA = "resultados/resultados.json"
res = json.load(open(RUTA)) if os.path.isfile(RUTA) else {}


def exp_hopfield():
    rng = np.random.default_rng(2026)
    # --- E1: robustez al ruido con A y B almacenadas (500 intentos por letra y nivel de ruido)
    nombres = ["A", "B"]
    pats = [hp.letra_a_vector(l) for l in nombres]
    red = hp.Hopfield(49).entrenar(pats)
    niveles = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
    e1 = {}
    for nivel in niveles:
        cuenta = {"correcto": 0, "otro patron": 0, "patron invertido": 0, "espurio": 0}
        iters = []
        for _ in range(500):
            k = rng.integers(2)
            ent = hp.agregar_ruido(pats[k], nivel / 100, rng)
            est, _ = red.recuperar(ent, rng=rng)
            iters.append(len(est) - 1)
            r = hp.clasificar(est[-1], pats, nombres)
            if r == nombres[k]: cuenta["correcto"] += 1
            elif r in nombres: cuenta["otro patron"] += 1
            elif r.startswith("-"): cuenta["patron invertido"] += 1
            else: cuenta["espurio"] += 1
        e1[nivel] = dict(**{k: v / 500 for k, v in cuenta.items()}, iter_prom=st.mean(iters))
    res["hopfield_ruido"] = e1
    # --- E2: capacidad con patrones aleatorios (N = 49)
    e2 = {}
    for k in range(1, 13):
        estables, recuperados = [], []
        for _ in range(200):
            P = rng.choice([-1, 1], size=(k, 49))
            r2 = hp.Hopfield(49).entrenar(P)
            est = 0
            rec = 0
            for p in P:
                s = p.copy()
                h = r2.W @ s
                est += int(np.all((np.where(h > 0, 1, np.where(h < 0, -1, s))) == p))
                ent = hp.agregar_ruido(p, 0.10, rng)
                e_, _ = r2.recuperar(ent, rng=rng)
                rec += int(np.array_equal(e_[-1], p))
            estables.append(est / k); recuperados.append(rec / k)
        e2[k] = dict(estables=st.mean(estables), recuperados=st.mean(recuperados))
    res["hopfield_capacidad"] = e2
    # --- E3: tres letras (A, B, C) con 15 % de ruido
    nombres3 = ["A", "B", "C"]; pats3 = [hp.letra_a_vector(l) for l in nombres3]
    red3 = hp.Hopfield(49).entrenar(pats3)
    ok = 0
    for _ in range(500):
        k = rng.integers(3)
        est, _ = red3.recuperar(hp.agregar_ruido(pats3[k], 0.15, rng), rng=rng)
        ok += int(hp.clasificar(est[-1], pats3, nombres3) == nombres3[k])
    res["hopfield_tres_letras_15pct"] = ok / 500
    # correlacion entre letras (explica la interferencia)
    res["hopfield_correlaciones"] = {f"{a}{b}": float(hp.letra_a_vector(a) @ hp.letra_a_vector(b) / 49)
                                     for a, b in (("A", "B"), ("A", "C"), ("B", "C"))}
    # --- figuras
    plt.figure(figsize=(6.2, 3.8))
    x = niveles
    plt.plot(x, [100 * e1[n]["correcto"] for n in x], "o-", label="Recupera el patrón correcto")
    plt.plot(x, [100 * (e1[n]["otro patron"]) for n in x], "s--", label="Converge al otro patrón")
    plt.plot(x, [100 * (e1[n]["patron invertido"]) for n in x], "^--", label="Converge al patrón invertido")
    plt.plot(x, [100 * (e1[n]["espurio"]) for n in x], "d--", label="Estado espurio")
    plt.xlabel("Ruido (% de bits invertidos)"); plt.ylabel("Intentos (%)"); plt.title("Hopfield: robustez al ruido (500 intentos por nivel)")
    plt.grid(alpha=.3); plt.legend(fontsize=8); plt.tight_layout(); plt.savefig("resultados/hopfield_ruido.png", dpi=150); plt.close()
    plt.figure(figsize=(6.2, 3.8))
    ks = list(e2)
    plt.plot(ks, [100 * e2[k]["estables"] for k in ks], "o-", label="Patrones que son estables")
    plt.plot(ks, [100 * e2[k]["recuperados"] for k in ks], "s-", label="Patrones recuperados con 10 % de ruido")
    plt.axvline(0.138 * 49, color="r", ls="--", label="0.138 N ≈ 6.8 (límite teórico)")
    plt.xlabel("Patrones almacenados (N = 49 neuronas)"); plt.ylabel("%"); plt.title("Hopfield: capacidad con patrones aleatorios")
    plt.grid(alpha=.3); plt.legend(fontsize=8); plt.tight_layout(); plt.savefig("resultados/hopfield_capacidad.png", dpi=150); plt.close()


def exp_som():
    X, y = sm.generar_datos(semilla=0)
    semillas = list(range(1, 11))
    # --- E4: topologias (alfa0 = 0.5, 60 epocas)
    top = {}
    for f, c in ((2, 2), (3, 3), (5, 5)):
        qe, te, pu = [], [], []
        for s in semillas:
            som = sm.SOM(f, c, 2, alfa0=0.5, semilla=s); som.entrenar(X, epocas=60)
            _, p, _ = som.asignar_etiquetas(X, y)
            qe.append(som.error_cuantizacion(X)); te.append(som.error_topografico(X)); pu.append(p)
        top[f"{f}x{c}"] = dict(qe=st.mean(qe), qe_std=st.stdev(qe), te=st.mean(te), pureza=st.mean(pu), pureza_std=st.stdev(pu))
    res["som_topologias"] = top
    # --- E5: tasa de aprendizaje inicial (3x3, 60 epocas)
    al, curvas = {}, {}
    for a0 in (0.01, 0.1, 0.5, 0.9):
        qe, pu, hs = [], [], []
        for s in semillas:
            som = sm.SOM(3, 3, 2, alfa0=a0, semilla=s); h = som.entrenar(X, epocas=60)
            _, p, _ = som.asignar_etiquetas(X, y)
            qe.append(som.error_cuantizacion(X)); pu.append(p); hs.append(h)
        al[str(a0)] = dict(qe=st.mean(qe), qe_std=st.stdev(qe), pureza=st.mean(pu), pureza_std=st.stdev(pu))
        curvas[a0] = np.mean(hs, axis=0)
    res["som_alfa"] = al
    plt.figure(figsize=(6.2, 3.8))
    for a0, c in curvas.items(): plt.plot(range(1, len(c) + 1), c, lw=2, label=f"α₀ = {a0}")
    plt.xlabel("Época"); plt.ylabel("Error de cuantización"); plt.title("Kohonen 3×3: efecto de la tasa de aprendizaje (10 semillas)")
    plt.yscale("log"); plt.grid(alpha=.3); plt.legend(); plt.tight_layout(); plt.savefig("resultados/som_alfa.png", dpi=150); plt.close()
    # --- mapa de referencia (3x3, semilla 0): inicial y final
    som = sm.SOM(3, 3, 2, alfa0=0.5, semilla=0); ini = som.W.copy()
    h = som.entrenar(X, epocas=60)
    et, pu, _ = som.asignar_etiquetas(X, y)
    sm.graficar_mapa(som, X, y, "resultados/som_inicial.png", "Mapa 3×3 inicial (pesos aleatorios)", W=ini)
    sm.graficar_mapa(som, X, y, "resultados/som_final.png", f"Mapa 3×3 entrenado (pureza {pu:.1%})")
    res["som_referencia"] = dict(qe=som.error_cuantizacion(X), te=som.error_topografico(X), pureza=pu, qe_ini=h[0],
                                 neuronas={str(j): list(v) for j, v in et.items()})
    sm.demo_colores()


if __name__ == "__main__":
    modo = sys.argv[1] if len(sys.argv) > 1 else "todo"
    if modo in ("hopfield", "todo"): exp_hopfield()
    if modo in ("som", "todo"): exp_som()
    json.dump(res, open(RUTA, "w"), indent=1)
    print("listo:", modo)
