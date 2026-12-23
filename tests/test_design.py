import numpy as np

from emumoped import latin_hypercube


def test_one_point_per_slice_of_each_parameter():
    bounds = np.array([[0.0, 0.6], [-1.5, 0.0], [2.0, 3.0]])
    x = latin_hypercube(50, bounds, seed=7)
    for i, (lo, hi) in enumerate(bounds):
        slices = np.floor((x[:, i] - lo) / (hi - lo) * 50).astype(int)
        assert sorted(slices) == list(range(50))
