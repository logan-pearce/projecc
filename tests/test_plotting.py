import importlib.util
import unittest
from types import SimpleNamespace

import astropy.units as u
import numpy as np

from projecc.projecc import MakeCloudPlot


@unittest.skipUnless(
    importlib.util.find_spec("matplotlib"), "Matplotlib is not installed"
)
class MakeCloudPlotTests(unittest.TestCase):
    def make_points(self, ra, dec):
        return SimpleNamespace(
            ra_mas=ra,
            dec_mas=dec,
            phases=np.zeros(ra.size),
            sep_mas=np.sqrt(ra**2 + dec**2),
        )

    def test_sparse_points_do_not_produce_duplicate_contour_levels(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ra = np.array([1.0])
        dec = np.array([2.0])
        figure = MakeCloudPlot(self.make_points(ra, dec))
        plt.close(figure)

    def test_cloud_colors_points_by_reflected_contrast(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ra = np.array([5.0, -20.0, 1.0])
        dec = np.array([-3.0, 4.0, 7.0])
        points = self.make_points(ra, dec)
        points.phases = [0.0, 90.0, 180.0]
        points.sma = np.array([4.0, 2.0, 2.0])
        points.ecc = np.array([0.5, 0.5, 0.0])
        points.Meananom = np.array([0.0, np.pi, 0.0])
        radius = 1.5 * u.Rjup
        geometric_albedo = 0.3

        figure = MakeCloudPlot(
            points,
            plot_contours=False,
            colorby="contrast",
            geometric_albedo=geometric_albedo,
            radius=radius,
        )
        self.addCleanup(plt.close, figure)

        plot, colorbar = figure.axes
        scatter = plot.collections[1]
        np.testing.assert_allclose(scatter.get_offsets(), np.column_stack((ra, dec)))
        # The orbital distances are 2 AU at periastron and 3 AU at apastron.
        radius_au = radius.to_value(u.au)
        expected = geometric_albedo * np.array([
            (radius_au / 2.0) ** 2,
            (radius_au / 3.0) ** 2 / np.pi,
            0.0,
        ])
        np.testing.assert_allclose(scatter.get_array(), expected, atol=1e-20)
        self.assertEqual(colorbar.get_ylabel(), "Planet/Star Flux Contrast")

    def test_cloud_with_one_unique_contour_level_plots(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rng = np.random.default_rng(42)
        ra = rng.normal(0.0, 3.0, 500)
        dec = rng.normal(0.0, 2.0, 500)

        figure = MakeCloudPlot(self.make_points(ra, dec))
        plt.close(figure)


if __name__ == "__main__":
    unittest.main()
