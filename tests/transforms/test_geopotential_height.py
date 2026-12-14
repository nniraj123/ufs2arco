import numpy as np
import pytest
import xarray as xr

from ufs2arco.layers2pressure import Layers2Pressure
from ufs2arco.transforms.geopotential_height import geopotential_height
from ufs2arco.transforms.layers_to_pressure import layers_to_pressure
from ufs2arco.transforms.transformer import Transformer


TEMPERATURE = 280.0
HUMIDITY = 0.001
SURFACE_PRESSURE_PA = [100_000.0, 70_000.0]
SURFACE_HEIGHT_M = [100.0, 3000.0]
MAX_BIAS_M = {850: 0.1, 500: 0.5, 200: 1.5}


def _isothermal_replay_dataset(dtype=np.float64) -> xr.Dataset:
    """Two columns on the full Replay grid, with hydrostatic delz from an isothermal profile."""

    converter = Layers2Pressure(level_name="level", interface_name="phalf")
    level = converter.pfull.values
    coords_3d = {
        "time": [np.datetime64("2017-01-01")],
        "level": level,
        "latitude": [0.0],
        "longitude": [0.0, 90.0],
    }
    pressfc = xr.DataArray(
        np.asarray(SURFACE_PRESSURE_PA).reshape(1, 1, 2),
        dims=("time", "latitude", "longitude"),
        coords={k: coords_3d[k] for k in ("time", "latitude", "longitude")},
        attrs={"units": "Pa"},
        name="pressfc",
    )
    shape = (1, level.size, 1, 2)
    dims = ("time", "level", "latitude", "longitude")
    tmp = xr.DataArray(np.full(shape, TEMPERATURE), dims=dims, coords=coords_3d, attrs={"units": "K"}, name="tmp")
    spfh = xr.DataArray(np.full(shape, HUMIDITY), dims=dims, coords=coords_3d, attrs={"units": "kg/kg"}, name="spfh")
    delz = converter.calc_delz(pressfc, tmp, spfh).transpose(*dims).rename("delz")
    delz.attrs["units"] = "m"
    ugrd = xr.full_like(tmp, 10.0).rename("ugrd")
    ugrd.attrs["units"] = "m s-1"

    # static field: no time dimension, as for Replay's hgtsfc_static
    hgtsfc = xr.DataArray(
        np.asarray(SURFACE_HEIGHT_M).reshape(1, 2),
        dims=("latitude", "longitude"),
        coords={k: coords_3d[k] for k in ("latitude", "longitude")},
        attrs={"units": "m"},
        name="hgtsfc_static",
    )

    xds = xr.Dataset(
        {"pressfc": pressfc, "tmp": tmp, "spfh": spfh, "delz": delz, "ugrd": ugrd, "hgtsfc_static": hgtsfc}
    ).astype(dtype)
    for name, units in (("pressfc", "Pa"), ("tmp", "K"), ("spfh", "kg/kg"), ("delz", "m"), ("ugrd", "m s-1"), ("hgtsfc_static", "m")):
        xds[name].attrs["units"] = units
    xds["level"].attrs["units"] = "hPa"
    return xds


def _analytic_height(surface_height, surface_pressure_pa, pressure_pa):
    """Hypsometric equation for an isothermal atmosphere."""
    tv = TEMPERATURE * (1.0 + Layers2Pressure.z_vir * HUMIDITY)
    scale_height = Layers2Pressure.Rd * tv / Layers2Pressure.g
    return surface_height + scale_height * np.log(surface_pressure_pa / pressure_pa)


def test_native_height_matches_calc_geopotential_and_keeps_layout():
    xds = _isothermal_replay_dataset()
    result = geopotential_height(xds)

    converter = Layers2Pressure(level_name="level", interface_name="phalf")
    expected = converter.calc_geopotential(xds["hgtsfc_static"], xds["delz"]) / converter.g

    assert result["hgt"].dims == xds["delz"].dims
    assert result["hgt"].attrs["units"] == "m"
    assert result["hgt"].level.equals(xds["level"])
    np.testing.assert_allclose(
        result["hgt"].values, expected.transpose(*xds["delz"].dims).values, rtol=1e-12
    )
    # every input is passed through untouched
    for name in xds.data_vars:
        xr.testing.assert_identical(result[name], xds[name])


def test_native_height_bottom_layer_and_monotonic():
    xds = _isothermal_replay_dataset()
    hgt = geopotential_height(xds)["hgt"].isel(time=0, latitude=0)
    delz = np.abs(xds["delz"].isel(time=0, latitude=0))

    # lowest layer midpoint is half a layer above the surface
    np.testing.assert_allclose(
        hgt.isel(level=-1).values,
        np.asarray(SURFACE_HEIGHT_M) + 0.5 * delz.isel(level=-1).values,
    )
    # height increases upward (towards smaller level index)
    assert (hgt.diff("level") < 0).all()


def test_pressure_level_height_matches_hypsometric_equation():
    xds = _isothermal_replay_dataset()
    result = layers_to_pressure(
        geopotential_height(xds),
        variables={"ugrd": "ugrd_pl", "hgt": "hgt_pl"},
        levels_hpa=[200, 500, 850],
    )

    hgt_pl = result["hgt_pl"].isel(time=0, latitude=0)
    for level in (200, 500, 850):
        for column, (ps, zs) in enumerate(zip(SURFACE_PRESSURE_PA, SURFACE_HEIGHT_M)):
            value = hgt_pl.sel(level=level).isel(longitude=column).item()
            if ps <= level * 100.0:
                assert np.isnan(value), (level, column)
            else:
                # Midpoint heights vs log-mean layer pressures: a small positive
                # bias that grows with layer thickness in log-pressure
                # (about 0.05 m at 850, 0.39 m at 500, 1.08 m at 200 hPa).
                error = value - _analytic_height(zs, ps, level * 100.0)
                assert 0.0 < error < MAX_BIAS_M[level], (level, column, error)

    assert result["hgt_pl"].attrs["units"] == "m"
    assert result["hgt_pl"].attrs["type_of_level"] == "isobaricInhPa"
    assert set(result.data_vars) == {"ugrd_pl", "hgt_pl"}


def test_float32_inputs_give_float32_output():
    xds = _isothermal_replay_dataset(dtype=np.float32)
    assert geopotential_height(xds)["hgt"].dtype == np.float32


def test_transformer_runs_geopotential_before_layers_to_pressure():
    xds = _isothermal_replay_dataset()
    transformer = Transformer(
        {
            "layers_to_pressure": {"variables": {"ugrd": "ugrd_pl", "hgt": "hgt_pl"}, "levels_hpa": [500]},
            "geopotential_height": {"surface_height_var": "hgtsfc_static"},
        }
    )
    result = transformer(xds)

    assert set(result.data_vars) == {"ugrd_pl", "hgt_pl"}
    expected = _analytic_height(SURFACE_HEIGHT_M[0], SURFACE_PRESSURE_PA[0], 50_000.0)
    assert result["hgt_pl"].sel(level=500).isel(time=0, latitude=0, longitude=0).item() == pytest.approx(expected, abs=MAX_BIAS_M[500])


def test_rejects_missing_inputs_and_output_collision():
    xds = _isothermal_replay_dataset()
    with pytest.raises(KeyError, match="missing input variables"):
        geopotential_height(xds.drop_vars("hgtsfc_static"))
    with pytest.raises(ValueError, match="already exists"):
        geopotential_height(xds, output="ugrd")


@pytest.mark.parametrize("name, units", [("hgtsfc_static", "km"), ("delz", None)])
def test_rejects_non_metre_units(name, units):
    xds = _isothermal_replay_dataset()
    if units is None:
        xds[name].attrs.pop("units")
    else:
        xds[name].attrs["units"] = units
    with pytest.raises(ValueError, match="height units"):
        geopotential_height(xds)


def test_rejects_wrong_dimensions_and_incomplete_grid():
    xds = _isothermal_replay_dataset()
    with pytest.raises(ValueError, match="must not have dimension"):
        geopotential_height(xds.assign(hgtsfc_static=xds["delz"]))
    with pytest.raises(ValueError, match="127-level"):
        geopotential_height(xds.isel(level=slice(1, None)))
