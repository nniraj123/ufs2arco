"""Diagnose geopotential height on native finite-volume model layers."""

import numpy as np
import xarray as xr

from ufs2arco.layers2pressure import Layers2Pressure
from ufs2arco.transforms.layers_to_pressure import (
    _normalized_units,
    _validate_replay_grid,
)


_HEIGHT_UNITS = {"m", "meter", "meters", "metre", "metres", "gpm"}


def _require_height_units(xda: xr.DataArray, role: str) -> None:
    units = xda.attrs.get("units")
    if not isinstance(units, str) or _normalized_units(units) not in _HEIGHT_UNITS:
        raise ValueError(
            f"geopotential_height: {role} {xda.name!r} must declare height units "
            f"compatible with {sorted(_HEIGHT_UNITS)}, got {units!r}"
        )


def geopotential_height(
    xds: xr.Dataset,
    surface_height_var: str = "hgtsfc_static",
    thickness_var: str = "delz",
    output: str = "hgt",
    level_name: str = "level",
    interface_name: str = "phalf",
) -> xr.Dataset:
    """Recipe transform that adds geopotential height on the native model layers.

    Height at the middle of each layer is the surface height plus the thickness
    of every layer below it, plus half of its own thickness. This is
    :meth:`ufs2arco.layers2pressure.Layers2Pressure.calc_geopotential` divided
    by gravity. ``delz`` is the model's own layer thickness, so for UFS Replay
    no hydrostatic approximation is involved.

    The result keeps the native ``level`` dimension, so it can be passed to
    ``layers_to_pressure`` like any other native-layer variable, e.g.
    ``variables: {hgt: hgt_pl}``. All other variables are returned unchanged.
    The complete 127-level UFS-Replay vertical grid is required.

    Args:
        xds: dataset with ``surface_height_var`` (no level dimension) and
            ``thickness_var`` (on native layers), both in metres.
        surface_height_var: orographic surface height.
        thickness_var: native layer thickness (negative in FV3, sign is ignored).
        output: name of the new variable, which must not already exist.
        level_name, interface_name: native vertical coordinate names.

    Returns:
        xds with ``output`` added, in metres, with the dtype of ``thickness_var``.

    Note:
        Heights are at layer midpoints, while ``layers_to_pressure`` places each
        layer at the FV3 layer-mean (log-mean) pressure. For an isothermal
        profile on the Replay grid this puts interpolated heights about 0.4 m
        too high at 500 hPa (0.05 m at 850 hPa, 1.1 m at 200 hPa).
    """

    if not isinstance(xds, xr.Dataset):
        raise TypeError("geopotential_height: xds must be an xarray.Dataset")

    missing = [name for name in (surface_height_var, thickness_var) if name not in xds]
    if missing:
        raise KeyError(f"geopotential_height: missing input variables {missing}")
    if output in xds.variables:
        raise ValueError(f"geopotential_height: output variable {output!r} already exists")

    hgtsfc = xds[surface_height_var]
    delz = xds[thickness_var]
    if level_name not in delz.dims:
        raise ValueError(
            f"geopotential_height: {thickness_var!r} must have dimension {level_name!r}"
        )
    if level_name in hgtsfc.dims:
        raise ValueError(
            f"geopotential_height: {surface_height_var!r} must not have dimension {level_name!r}"
        )
    for name in (surface_height_var, thickness_var):
        if not np.issubdtype(xds[name].dtype, np.floating):
            raise TypeError(f"geopotential_height: {name!r} must have floating-point data")
    _require_height_units(hgtsfc, "surface height")
    _require_height_units(delz, "layer thickness")

    converter = Layers2Pressure(level_name=level_name, interface_name=interface_name)
    _validate_replay_grid(xds, converter, level_name)

    geopotential = converter.calc_geopotential(hgtsfc, delz)
    height = (geopotential / converter.g).astype(delz.dtype)
    # calc_geopotential returns level as a bare dimension; attach the native
    # coordinate explicitly so nothing relies on positional alignment.
    height = height.assign_coords({level_name: delz[level_name].variable})
    height = height.transpose(*[d for d in delz.dims if d in height.dims], ...)
    height.attrs = {
        "units": "m",
        "long_name": "geopotential height",
        "standard_name": "geopotential_height",
        "description": (
            "Diagnosed by ufs2arco.transforms.geopotential_height: surface height "
            "plus native layer thicknesses, at layer midpoints"
        ),
        "derived_from": [surface_height_var, thickness_var],
    }
    return xds.assign({output: height})
