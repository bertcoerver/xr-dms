"""Cases that went wrong once, each named for what it guards."""

import numpy as np
import pytest
import xarray as xr

from xr_dms import BaseRegressor, Sharpener


def _scene(labels):
    rng = np.random.default_rng(0)
    y, x = 395.0 - 10 * np.arange(40), 5.0 + 10 * np.arange(40)
    fine = xr.DataArray(rng.random((3, 40, 40)), dims=("band", "y", "x"), coords={"y": y, "x": x})
    if labels is not None:
        fine = fine.assign_coords(band=labels)
    coarse = (300 + 10 * fine.isel(band=0, drop=True)).coarsen(y=10, x=10).mean()
    return fine, coarse


def test_bands_labelled_by_number_or_not_at_all_sharpen_as_named_ones_do():
    for labels in ([1, 2, 3], None):
        fine, coarse = _scene(labels)
        out = Sharpener(smooth_residual=False).sharpen(fine, coarse).compute()
        assert np.isfinite(out).all()
        np.testing.assert_allclose(out.coarsen(y=10, x=10).mean(), coarse, rtol=1e-9)


def test_a_gap_in_the_coarse_field_is_not_spread_by_the_upsample():
    from xr_dms.aggregation import upsample

    centres, fine = (np.arange(6) + 0.5) * 10, np.arange(60) + 0.5
    row = np.array([1.0, 2.0, np.nan, np.nan, 5.0, 6.0])
    coarse = xr.DataArray(np.tile(row, (6, 1)), dims=("y", "x"), coords={"y": centres, "x": centres})
    like = xr.Dataset(coords={"y": fine, "x": fine})

    up = upsample(coarse, like).values[30]
    # Each cell beside the gap keeps its own value up to it, from either side.
    np.testing.assert_allclose(up[15:20], 2.0)
    np.testing.assert_allclose(up[40:45], 5.0)
    flipped = upsample(coarse.isel(x=slice(None, None, -1)), like.isel(x=slice(None, None, -1)))
    np.testing.assert_allclose(flipped.values[30][::-1], up, equal_nan=True)

    block = upsample(coarse, like, method="nearest").values[30]
    assert np.isnan(block[20:40]).all() and np.isfinite(block[:20]).all()
    # Without a gap it is the interpolation it always was.
    full = coarse.fillna(3.0)
    plain = full.interp(y=fine, x=fine).ffill("x").bfill("x").ffill("y").bfill("y")
    np.testing.assert_array_equal(upsample(full, like), plain)


def test_sharpen_leaves_the_cells_without_an_observation_empty():
    fine, coarse = _scene(list("abc"))
    values = coarse.values.copy()
    values[1, 2] = np.nan
    for smooth in (True, False):
        out = Sharpener(smooth_residual=smooth).sharpen(fine, coarse.copy(data=values))
        assert np.isnan(out.values[10:20, 20:30]).all()
        assert np.isfinite(out.values[:10]).all()


def test_a_cell_of_one_clear_pixel_does_not_take_the_training():
    from xr_dms.sharpener import MAX_WEIGHT_RATIO

    seen = {}

    class Recording(BaseRegressor):
        def clone(self, local=False):
            return self

        def fit(self, X, y, sample_weight=None):
            seen["weights"] = sample_weight
            return self

        def predict(self, X):
            return np.zeros(len(X))

    fine, coarse = _scene(list("abc"))
    values = fine.values.copy()
    keep = values[:, 0, 0].copy()
    values[:, :10, :10] = np.nan
    values[:, 0, 0] = keep
    Sharpener(regressor=Recording()).fit(fine.copy(data=values), coarse)
    weights = seen["weights"]
    assert weights.max() / weights.min() <= MAX_WEIGHT_RATIO * (1 + 1e-6)


def test_swath_std_of_float32_features_is_the_std():
    from xr_dms import geo

    labels = (np.arange(40)[:, None] // 10 * 4 + np.arange(40)[None, :] // 10).astype(np.int64)
    flat = np.full((1, 40, 40), 2000.123, dtype="float32")
    _, std = geo._mean_std_np(geo._block_stats(flat, labels, 16), 1, 0.0, np.full(16, 100.0))
    assert (std == 0).all()


def test_a_cell_cut_by_the_grid_edge_is_measured_against_a_whole_one():
    from xr_dms import geo

    # Cells of 10 x 10 pixels, offset so the first row and column of cells hold 4.
    index = (np.arange(34) + 6) // 10
    labels = (index[:, None] * 4 + index[None, :]).astype(np.int64)
    size, _ = geo._cell_stats(labels, 16)
    assert (size == 100).all()
    values = np.ones((1, 34, 34))
    mean, _ = geo._mean_std_np(geo._block_stats(values, labels, 16), 1, 0.5, size)
    assert np.isnan(mean[0].reshape(4, 4)[0]).all() and np.isnan(mean[0].reshape(4, 4)[:, 0]).all()
    assert np.isfinite(mean[0].reshape(4, 4)[1:, 1:]).all()


def test_fit_gives_one_model_for_one_scene():
    fine, coarse = _scene(list("abc"))
    first = Sharpener().sharpen(fine, coarse).values
    np.testing.assert_array_equal(Sharpener().sharpen(fine, coarse).values, first)


# -- the factor and the coarse coordinates of a regular pairing ---------------
def _regular_pair(n_coarse=10, factor=10, spare=0, convention="centre"):
    n = n_coarse * factor + spare
    rng = np.random.default_rng(3)
    fine = xr.DataArray(
        rng.random((2, n, n)), dims=("band", "y", "x"),
        coords={"y": 0.5 + np.arange(n), "x": 0.5 + np.arange(n)},
    )
    start = {"centre": factor / 2, "corner": 0.0}[convention]
    centres = start + factor * np.arange(n_coarse)
    target = xr.DataArray(rng.random((n_coarse, n_coarse)), dims=("y", "x"),
                          coords={"y": centres, "x": centres})
    return fine, target


def test_trim_takes_the_factor_from_the_steps_when_a_whole_cell_is_left_over():
    from xr_dms.aggregation import infer_factor

    fine, target = _regular_pair(n_coarse=10, factor=10, spare=10)
    assert infer_factor(fine, target, boundary="trim") == 10
    # without coordinates the sizes are all there is
    bare = infer_factor(fine.drop_vars(["y", "x"]), target.drop_vars(["y", "x"]), boundary="trim")
    assert bare == 11
    with pytest.raises(ValueError, match="not a whole number"):
        infer_factor(fine, target.assign_coords(x=target.x * 1.05), boundary="trim")


def test_coarse_coordinates_that_are_not_block_centres_are_refused():
    from xr_dms import RegularGridMap

    fine, target = _regular_pair()
    RegularGridMap.from_grids(fine, target)
    with pytest.raises(ValueError, match="not the centres"):
        RegularGridMap.from_grids(*_regular_pair(convention="corner"))


def test_grids_without_coordinates_are_paired_by_position():
    from xr_dms import RegularGridMap

    fine, target = _regular_pair()
    with_coords = RegularGridMap.from_grids(fine, target)
    bare_fine, bare_target = fine.drop_vars(["y", "x"]), target.drop_vars(["y", "x"])
    bare = RegularGridMap.from_grids(bare_fine, bare_target)
    for method in ("nearest", "linear"):
        expected = with_coords.upsample(target, fine, method=method)
        got = bare.upsample(bare_target, bare_fine, method=method)
        np.testing.assert_allclose(got.values, expected.values, rtol=1e-12)
        assert "y" not in got.coords and "x" not in got.coords
    # nearest is the aggregation's partition: aggregating it gives the field back
    back = bare.aggregate_mean(bare.upsample(bare_target, bare_fine, method="nearest"))
    np.testing.assert_allclose(back.values, bare_target.values, rtol=1e-12)


def test_a_lazy_swath_block_returns_the_cells_it_touches_only():
    import dask.array as dsa
    from xr_dms import geo

    rng = np.random.default_rng(5)
    n_coarse = 40 * 40
    labels = (np.arange(400)[:, None] // 10) * 40 + np.arange(400)[None, :] // 10
    labels[:7] = -1
    values = rng.random((3, 400, 400)).astype("float32")
    values[0, 50:60] = np.nan
    eager = geo._accumulate(values, labels, n_coarse)
    lazy = geo._accumulate(dsa.from_array(values, chunks=(1, 100, 130)), labels, n_coarse)
    assert lazy.shape == eager.shape
    np.testing.assert_allclose(lazy.compute(), eager, rtol=1e-12)

    cells, stats = geo._block_stats_boxed(values[:, :100, :130], labels[:100, :130], n_coarse)[0, 0, 0]
    assert cells.size == 10 * 13 and stats.shape == (3, cells.size, 3)
