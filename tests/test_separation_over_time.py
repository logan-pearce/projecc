import unittest
from unittest.mock import patch

import numpy as np
import astropy.units as u

from projecc.projecc import GetSepPAContrastOverTime, Planet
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

        result = GetSepPAContrastOverTime(
            planet, dates, planet_radius=np.ones(40), Ntrials=40
        )

        np.testing.assert_array_equal(result["dates"], dates)
        for key in (
            "separation_mas",
            "position_angle_deg",
            "ra_mas",
            "dec_mas",
            "phase_angle_deg",
            "reflected_contrast",
        ):
            self.assertEqual(result[key]["samples"].shape, (2, 40))
            for statistic in ("p16", "median", "p84"):
                self.assertEqual(result[key][statistic].shape, (2,))

    def test_position_angle_summary_handles_wraparound(self):
        class FakeOrbitSim:
            def __init__(self, planet, date, Ntrials):
                self.sep_mas = np.array([1.0, 2.0, 3.0, 4.0])
                self.pa_deg = np.array([-179.0, 179.0, -178.0, 178.0])
                self.ra_mas = np.array([0.1, 0.2, 0.3, 0.4])
                self.dec_mas = np.array([0.5, 0.6, 0.7, 0.8])
                self.phases = [20.0, 30.0, 40.0, 50.0]
                self.sma = np.ones(4)
                self.ecc = np.zeros(4)
                self.Meananom = np.zeros(4)

        with patch.object(projecc_module, "OrbitSim", FakeOrbitSim):
            result = GetSepPAContrastOverTime(
                object(), 2025.0, planet_radius=1.0, Ntrials=4
            )

        np.testing.assert_array_equal(
            result["ra_mas"]["samples"], [[0.1, 0.2, 0.3, 0.4]]
        )
        np.testing.assert_array_equal(
            result["dec_mas"]["samples"], [[0.5, 0.6, 0.7, 0.8]]
        )
        np.testing.assert_array_equal(
            result["phase_angle_deg"]["samples"],
            [[20.0, 30.0, 40.0, 50.0]],
        )
        self.assertAlmostEqual(
            result["position_angle_deg"]["median"][0], 180.0
        )
        self.assertTrue(
            np.all(result["position_angle_deg"]["samples"] >= 0.0)
        )

    def test_reflected_contrast_uses_lambert_phase_and_trial_radii(self):
        class FakeOrbitSim:
            def __init__(self, planet, date, Ntrials):
                self.sep_mas = np.ones(Ntrials)
                self.pa_deg = np.zeros(Ntrials)
                self.ra_mas = np.array([10.0, 20.0, 30.0, 40.0])
                self.dec_mas = np.array([4.0, 3.0, 2.0, 1.0])
                self.phases = [0.0, 90.0, 180.0, 90.0]
                self.sma = np.array([1.0, 2.0, 1.0, 2.0])
                self.ecc = np.zeros(Ntrials)
                self.Meananom = np.zeros(Ntrials)

        radii = np.array([1.0, 2.0, 3.0, 4.0])
        phase = np.deg2rad([0.0, 90.0, 180.0, 90.0])
        lambert_phase = (
            np.sin(phase) + (np.pi - phase) * np.cos(phase)
        ) / np.pi
        expected = (
            0.5
            * (radii * u.R_earth.to(u.AU) / np.array([1.0, 2.0, 1.0, 2.0])) ** 2
            * np.clip(lambert_phase, 0.0, 1.0)
        )

        with patch.object(projecc_module, "OrbitSim", FakeOrbitSim):
            result = GetSepPAContrastOverTime(
                object(), 2025.0, planet_radius=radii, Ntrials=4
            )
            quantity_radius_result = GetSepPAContrastOverTime(
                object(), 2025.0, planet_radius=radii * u.R_earth, Ntrials=4
            )

        np.testing.assert_allclose(
            result["reflected_contrast"]["samples"][0], expected
        )
        np.testing.assert_allclose(
            quantity_radius_result["reflected_contrast"]["samples"],
            result["reflected_contrast"]["samples"],
        )
        for key, samples in (
            ("ra_mas", np.array([10.0, 20.0, 30.0, 40.0])),
            ("dec_mas", np.array([4.0, 3.0, 2.0, 1.0])),
            ("phase_angle_deg", np.array([0.0, 90.0, 180.0, 90.0])),
            ("reflected_contrast", expected),
        ):
            percentiles = np.percentile(samples, [16, 50, 84])
            for statistic, expected_value in zip(
                ("p16", "median", "p84"), percentiles
            ):
                self.assertAlmostEqual(
                    result[key][statistic][0], expected_value
                )

    def test_radius_array_must_match_trial_count(self):
        with self.assertRaisesRegex(ValueError, "exactly Ntrials"):
            GetSepPAContrastOverTime(
                object(), 2025.0, planet_radius=[1.0, 2.0], Ntrials=3
            )


if __name__ == "__main__":
    unittest.main()
