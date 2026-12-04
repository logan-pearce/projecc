import importlib.util
import unittest
from types import SimpleNamespace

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
