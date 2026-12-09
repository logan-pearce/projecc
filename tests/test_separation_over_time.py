import unittest
import warnings
from unittest.mock import patch

from astropy.time import Time
from erfa import ErfaWarning

import numpy as np
import astropy.units as u

from projecc.projecc import GetSepPAContrastOverTime, OrbitDraws, OrbitSim, Planet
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

        with patch.object(projecc_module, "draw_orbits"), patch.object(
            projecc_module.OrbitSim, "from_draws",
            side_effect=lambda draws, date: FakeOrbitSim(None, date, 4),
        ):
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

        with patch.object(projecc_module, "draw_orbits"), patch.object(
            projecc_module.OrbitSim, "from_draws",
            side_effect=lambda draws, date: FakeOrbitSim(None, date, 4),
        ):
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


class JointOrbitDrawTests(unittest.TestCase):
    def setUp(self):
        self.epoch = Time(2459000.0, format="jd", scale="tdb")
        self.draws = OrbitDraws(
            sma=[1.0, 1.2], ecc=0.1, inc=60, argp=90, lan=15,
            period=[10, 9] * u.day,
            t_peri=self.epoch + [0, 1] * u.day,
            Mstar=1, Mp=10, distance=10, planet_radius=[1, 2] * u.R_earth,
        )

    def test_joint_period_and_epoch_are_used_rowwise(self):
        at_day_ten = OrbitSim.from_draws(self.draws, self.epoch + 10 * u.day)
        np.testing.assert_allclose(np.exp(1j * at_day_ten.Meananom), [1, 1],
                                   atol=1e-12)
        before = OrbitSim.from_draws(self.draws, self.epoch - 1 * u.day)
        np.testing.assert_allclose(before.Meananom / (2 * np.pi), [0.9, 7/9])

    def test_tdb_fit_propagates_the_same_instant_from_utc(self):
        tdb = self.epoch + 10.25 * u.day
        direct = OrbitSim.from_draws(self.draws, tdb)
        from_utc = OrbitSim.from_draws(self.draws, tdb.utc)
        self.assertEqual(from_utc.time_scale, "tdb")
        np.testing.assert_allclose(from_utc.Meananom, direct.Meananom,
                                   rtol=0, atol=1e-12)

    def test_future_tdb_forecast_with_legacy_utc_epochs_has_no_erfa_warning(self):
        columns = {name: getattr(self.draws, name) for name in self.draws._columns
                   if getattr(self.draws, name) is not None}
        utc_draws = OrbitDraws(t_peri=self.draws.t_peri.utc, **columns)
        dates = Time(np.linspace(2027.5, 2028.5, 100),
                     format="decimalyear", scale="tdb")
        with warnings.catch_warnings():
            warnings.simplefilter("error", ErfaWarning)
            results = GetSepPAContrastOverTime(utc_draws, dates)
        self.assertEqual(results["separation_mas"]["samples"].shape, (100, 2))
        self.assertTrue(np.isfinite(results["reflected_contrast"]["samples"]).all())

    def test_repeated_dates_return_same_orbits_and_radius_rows(self):
        dates = self.epoch + [0, 8, 0] * u.day
        result = GetSepPAContrastOverTime(self.draws, dates)
        for key in ("separation_mas", "position_angle_deg", "phase_angle_deg",
                    "reflected_contrast"):
            values = result[key]["samples"]
            self.assertEqual(values.shape, (3, 2))
            np.testing.assert_array_equal(values[0], values[2])
            self.assertFalse(np.array_equal(values[0], values[1]))

        selected = self.draws.take([1, 1, 0])
        reordered = GetSepPAContrastOverTime(selected, dates)
        np.testing.assert_allclose(
            reordered["reflected_contrast"]["samples"],
            result["reflected_contrast"]["samples"][:, [1, 1, 0]],
        )


if __name__ == "__main__":
    unittest.main()
