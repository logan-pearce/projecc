import unittest
from unittest.mock import patch

import numpy as np

from projecc.projecc import GetSepAndPAOverTime, Planet
import projecc.projecc as projecc_module


class SeparationOverTimeTests(unittest.TestCase):
    def test_returns_samples_and_summaries_for_each_date(self):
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
        dates = np.array([2024.0, 2025.0])

        result = GetSepAndPAOverTime(planet, dates, Ntrials=40)

        np.testing.assert_array_equal(result["dates"], dates)
        for key in ("separation_mas", "position_angle_deg"):
            self.assertEqual(result[key]["samples"].shape, (2, 40))
            for statistic in ("p16", "median", "p84"):
                self.assertEqual(result[key][statistic].shape, (2,))
        self.assertEqual(result["ra_mas"].shape, (2, 40))
        self.assertEqual(result["dec_mas"].shape, (2, 40))
        self.assertEqual(result["phase_angle_deg"].shape, (2, 40))

    def test_position_angle_summary_handles_wraparound(self):
        class FakeOrbitSim:
            def __init__(self, planet, date, Ntrials):
                self.sep_mas = np.array([1.0, 2.0, 3.0, 4.0])
                self.pa_deg = np.array([-179.0, 179.0, -178.0, 178.0])
                self.ra_mas = np.array([0.1, 0.2, 0.3, 0.4])
                self.dec_mas = np.array([0.5, 0.6, 0.7, 0.8])
                self.phases = [20.0, 30.0, 40.0, 50.0]

        with patch.object(projecc_module, "OrbitSim", FakeOrbitSim):
            result = GetSepAndPAOverTime(object(), 2025.0, Ntrials=4)

        np.testing.assert_array_equal(
            result["ra_mas"], [[0.1, 0.2, 0.3, 0.4]]
        )
        np.testing.assert_array_equal(
            result["dec_mas"], [[0.5, 0.6, 0.7, 0.8]]
        )
        np.testing.assert_array_equal(
            result["phase_angle_deg"], [[20.0, 30.0, 40.0, 50.0]]
        )
        self.assertAlmostEqual(
            result["position_angle_deg"]["median"][0], 180.0
        )
        self.assertTrue(
            np.all(result["position_angle_deg"]["samples"] >= 0.0)
        )


if __name__ == "__main__":
    unittest.main()
