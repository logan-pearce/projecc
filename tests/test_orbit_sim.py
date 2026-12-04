import unittest

import numpy as np

from projecc.projecc import OrbitSim, Planet


class OrbitSimTests(unittest.TestCase):
    def assert_orbit_sample_count(self, planet):
        points = OrbitSim(
            planet, float(np.mean(planet.date_of_max_elongation)), Ntrials=50
        )

        self.assertEqual(points.ra_mas.shape, (50,))
        self.assertEqual(points.dec_mas.shape, (50,))
        self.assertEqual(len(points.phases), 50)

    def test_custom_trial_count_produces_matching_orbit_samples(self):
        planet = Planet(
            (5.0, 0.1),
            (0.2, 0.01),
            60.0,
            (90.0, 2.0),
            (0.0, 1.0),
            (3650.0, 10.0),
            (2459000.0, 2.0),
            (10.0, 1.0),
            (1.0, 0.1),
            (10.0, 0.1),
        )

        self.assert_orbit_sample_count(planet)

    def test_sample_array_prior_produces_matching_orbit_samples(self):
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

        self.assert_orbit_sample_count(planet)

    def test_fixed_tuple_parameters_are_sampled_deterministically(self):
        planet = Planet(
            (5.0, 0.1),
            (0.2, 0.01),
            60.0,
            (90.0, 2.0),
            (0.0, 1.0),
            (3650.0, 0.0),
            (2459000.0, 0.0),
            (10.0, 1.0),
            (1.0, 0.1),
            (10.0, 0.1),
        )

        points = OrbitSim(planet, float(planet.t0[0] + 25.0), Ntrials=50)

        self.assertTrue(np.all(points.period == points.period[0]))
        self.assertTrue(np.all(points.t0 == points.t0[0]))

    def test_constant_array_parameter_is_sampled_deterministically(self):
        planet = Planet(
            np.linspace(4.9, 5.1, 20),
            np.linspace(0.19, 0.21, 20),
            60.0,
            np.linspace(89.0, 91.0, 20),
            np.zeros(20),
            np.linspace(3640.0, 3660.0, 20),
            np.linspace(2458990.0, 2459010.0, 20),
            np.linspace(9.0, 11.0, 20),
            np.linspace(0.9, 1.1, 20),
            np.linspace(9.9, 10.1, 20),
        )

        points = OrbitSim(
            planet, float(np.mean(planet.date_of_max_elongation)), Ntrials=50
        )

        self.assertTrue(np.all(points.lan == 0.0))


if __name__ == "__main__":
    unittest.main()
