"""Pruebas automaticas (unittest) de las redes de Hopfield y Kohonen.  Ejecutar: python pruebas.py"""
import unittest
import numpy as np
import hopfield as hp
import som as sm


class PruebasHopfield(unittest.TestCase):
    def setUp(self):
        self.nombres = ["A", "B"]
        self.pats = [hp.letra_a_vector(l) for l in self.nombres]
        self.red = hp.Hopfield(49).entrenar(self.pats)

    def test_pesos_simetricos_y_sin_autoconexion(self):
        self.assertTrue(np.allclose(self.red.W, self.red.W.T))
        self.assertTrue(np.allclose(np.diag(self.red.W), 0))

    def test_patrones_almacenados_son_estables(self):
        rng = np.random.default_rng(0)
        for p in self.pats:
            estados, _ = self.red.recuperar(p, rng=rng)
            self.assertTrue(np.array_equal(estados[-1], p))

    def test_la_energia_no_aumenta(self):
        rng = np.random.default_rng(1)
        for _ in range(30):
            ent = hp.agregar_ruido(self.pats[rng.integers(2)], 0.3, rng)
            _, e = self.red.recuperar(ent, rng=rng)
            self.assertTrue(all(b <= a + 1e-9 for a, b in zip(e, e[1:])))

    def test_recupera_con_ruido_moderado(self):
        rng = np.random.default_rng(2)
        for k, p in enumerate(self.pats):
            for _ in range(50):
                est, _ = self.red.recuperar(hp.agregar_ruido(p, 0.15, rng), rng=rng)
                self.assertEqual(hp.clasificar(est[-1], self.pats, self.nombres), self.nombres[k])

    def test_errores_de_entrada(self):
        with self.assertRaises(ValueError):
            hp.letra_a_vector("Z")
        with self.assertRaises(ValueError):
            hp.Hopfield(49).entrenar(np.zeros((2, 49)))        # no bipolar
        with self.assertRaises(ValueError):
            hp.Hopfield(49).entrenar(np.ones((2, 10)))         # tamano incorrecto


class PruebasKohonen(unittest.TestCase):
    def test_el_entrenamiento_reduce_el_error_de_cuantizacion(self):
        X, _ = sm.generar_datos(semilla=0)
        som = sm.SOM(3, 3, 2, semilla=1)
        antes = som.error_cuantizacion(X)
        som.entrenar(X, epocas=20)
        self.assertLess(som.error_cuantizacion(X), antes * 0.5)

    def test_agrupa_correctamente(self):
        X, y = sm.generar_datos(semilla=0)
        som = sm.SOM(2, 2, 2, semilla=3); som.entrenar(X, epocas=40)
        _, pureza, _ = som.asignar_etiquetas(X, y)
        self.assertGreater(pureza, 0.95)

    def test_reproducible_con_la_misma_semilla(self):
        X, _ = sm.generar_datos(semilla=0)
        a = sm.SOM(3, 3, 2, semilla=5); a.entrenar(X, epocas=5)
        b = sm.SOM(3, 3, 2, semilla=5); b.entrenar(X, epocas=5)
        self.assertTrue(np.allclose(a.W, b.W))

    def test_parametros_invalidos(self):
        with self.assertRaises(ValueError):
            sm.SOM(1, 1, 2)
        with self.assertRaises(ValueError):
            sm.SOM(3, 3, 2, alfa0=0)

    def test_datos_normalizados(self):
        X, y = sm.generar_datos(semilla=0)
        self.assertAlmostEqual(float(X.min()), 0.0); self.assertAlmostEqual(float(X.max()), 1.0)
        self.assertEqual(len(X), len(y))


if __name__ == "__main__":
    unittest.main(verbosity=2)
