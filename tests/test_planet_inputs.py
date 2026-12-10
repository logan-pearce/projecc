import unittest

import numpy as np
from astropy.time import Time
import astropy.units as u

from projecc.projecc import (
    Planet,
    _draw_from_kde,
    _draw_truncated_normal,
    draw_orbits,
)


class ArrayLikeColumn:
    def __init__(self, values):
        self.values = values

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.values, dtype=dtype)


class PlanetInputTests(unittest.TestCase):
    def test_gaussian_eccentricity_draws_stay_in_elliptical_range(self):
        planet = Planet(
            (5.0, 0.1),
            (0.99, 0.2),
            60.0,
            (90.0, 2.0),
            (0.0, 1.0),
            (3650.0, 10.0),
            (2459000.0, 2.0),
            (10.0, 1.0),
            (1.0, 0.1),
            (10.0, 0.1),
        )

        eccentricities = draw_orbits(planet, 5000).ecc

        self.assertTrue(np.all((eccentricities >= 0.0) & (eccentricities < 1.0)))

    def test_kde_eccentricity_draws_stay_in_elliptical_range(self):
        eccentricities = np.linspace(0.9, 0.999, 100)
        planet = Planet(
            np.linspace(4.9, 5.1, 100),
            eccentricities,
            60.0,
            np.linspace(89.0, 91.0, 100),
            np.zeros(100),
            np.linspace(3640.0, 3660.0, 100),
            np.linspace(2458990.0, 2459010.0, 100),
            np.linspace(9.0, 11.0, 100),
            np.linspace(0.9, 1.1, 100),
            np.linspace(9.9, 10.1, 100),
        )

        sampled_eccentricities = draw_orbits(planet, 5000).ecc

        self.assertTrue(
            np.all((sampled_eccentricities >= 0.0) & (sampled_eccentricities < 1.0))
        )

    def test_fixed_eccentricity_outside_range_is_rejected(self):
        with self.assertRaises(ValueError):
            _draw_truncated_normal((1.0, 0.0), 10)
        with self.assertRaises(ValueError):
            _draw_from_kde(np.ones(10), 10, bounds=(0.0, 1.0))

    def test_tuple_parameters_initialize_as_gaussian_inputs(self):
        planet = Planet(
            (5.0, 0.1),
            (0.2, 0.01),
            (np.pi / 3, 0.01),
            (np.pi / 2, 0.02),
            (0.0, 0.01),
            (3650.0, 10.0),
            (2459000.0, 2.0),
            (10.0, 1.0),
            (1.0, 0.1),
            (10.0, 0.1),
            angle_units="rad",
        )

        self.assertEqual(planet.t0_unit, "decimalyear")
        self.assertAlmostEqual(planet.inc[0], 60.0)
        self.assertAlmostEqual(
            planet.t0[0], Time(2459000.0, format="jd").decimalyear
        )
        self.assertTrue(np.isfinite(planet.date_of_max_elongation).all())

    def test_mjd_tdb_epoch_is_not_relabelled_as_utc(self):
        planet = Planet(
            (5.0, 0), (0.2, 0), 60.0, (90.0, 0), (0.0, 0),
            (3650.0, 0), (59000.0, 0), (10.0, 0), (1.0, 0), (10.0, 0),
            t0_unit="mjd", t0_scale="tdb",
        )
        t_peri = draw_orbits(planet, 3).t_peri
        self.assertEqual(t_peri.scale, "tdb")
        expected = Time(59000.0, format="mjd", scale="tdb")
        np.testing.assert_allclose((t_peri - expected).to_value(u.s), 0, atol=1e-8)

    def test_numpy_arrays_initialize_as_sample_inputs(self):
        planet = Planet(
            np.linspace(4.9, 5.1, 20),
            np.linspace(0.19, 0.21, 20),
            60.0,
            np.linspace(89.0, 91.0, 20),
            np.linspace(-1.0, 1.0, 20),
            np.linspace(3640.0, 3660.0, 20),
            np.linspace(2458990.0, 2459010.0, 20),
            np.linspace(9.0, 11.0, 20),
            np.linspace(0.9, 1.1, 20),
            np.linspace(9.9, 10.1, 20),
        )

        self.assertEqual(planet.t0_unit, "decimalyear")
        self.assertEqual(planet.t0.shape, (20,))
        self.assertTrue(np.isfinite(planet.date_of_max_elongation).all())

    def test_array_like_columns_are_converted_to_numpy_arrays(self):
        values = (
            np.linspace(4.9, 5.1, 20),
            np.linspace(0.19, 0.21, 20),
            np.linspace(50.0, 70.0, 20),
            np.linspace(89.0, 91.0, 20),
            np.linspace(-1.0, 1.0, 20),
            np.linspace(3640.0, 3660.0, 20),
            np.linspace(2458990.0, 2459010.0, 20),
            np.linspace(9.0, 11.0, 20),
            np.linspace(0.9, 1.1, 20),
            np.linspace(9.9, 10.1, 20),
        )
        planet = Planet(*(ArrayLikeColumn(value) for value in values))

        for name in ("sma", "ecc", "inc", "argp", "lan", "period", "Mp", "Mstar", "parallax"):
            self.assertIsInstance(getattr(planet, name), np.ndarray)
        self.assertIsInstance(planet.t0, np.ndarray)


if __name__ == "__main__":
    unittest.main()
