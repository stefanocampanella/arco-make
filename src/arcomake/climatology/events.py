# SPDX-FileCopyrightText: 2026 Stefano Campanella
# SPDX-License-Identifier: MIT
"""The events of zero-inflated variables (`[[events]]`): a transformation of the input, before
either path computes its statistics.

An event is `variable >= threshold` (a wet day: `tp >= 0.001` m; sea ice present:
`siconc >= 0.15`). `apply` returns the input with:

- each event's indicator, a new variable named after the event: 1 where the event occurs, 0
  where it does not, NaN where its variable is missing. Its climatology (the weighted mean of the
  window) is the event's probability, Σ w n_E / Σ w n_valid, written to the group `probability`;
- the variables it conditions NaN wherever it does not occur: their climatology and anomaly std
  are those of the steps where it occurs, NaN in bins where it never does.

So probability × conditional climatology = Σ w Σ_E x / Σ w n_valid, the climatology of the
variable with its values outside the event taken as 0: the unconditional climatology wherever the
variable is 0 outside the event. Every event compares the input's own values, whatever the other
events condition.
"""

import numpy as np
import xarray as xr

from arcomake.climatology import binning
from arcomake.climatology.config import EventConfig


def apply(dataset: xr.Dataset, events: list[EventConfig], time_dim: str) -> xr.Dataset:
  """`dataset` with each event's indicator added and the variables it conditions masked outside it.

  The variables involved are made Dask arrays first (in their stored chunks, if read without
  Dask): comparing one variable to mask another would otherwise read both whole.

  Raises:
    ValueError: an event's variable or a conditioned variable missing or without `time_dim`, an
      event variable with dimensions a conditioned variable lacks, or an event named as a
      variable or coordinate of `dataset`.
  """
  _check(dataset, events, time_dim)
  involved = {name for event in events for name in (event.variable, *event.conditioned)}
  source = {name: _dask_backed(dataset[name]) for name in involved}
  added: dict[str, xr.DataArray] = {}
  for event in events:
    var = source[event.variable]
    occurs = var >= event.threshold  # False where the variable is missing
    indicator = xr.where(var.notnull(), occurs, np.nan)
    added[event.name] = indicator.astype(binning.output_dtype(var.dtype)).rename(event.name)
    for name in event.conditioned:
      added[name] = source[name].where(occurs)
  return dataset.assign(added)


def _check(dataset: xr.Dataset, events: list[EventConfig], time_dim: str) -> None:
  problems = []
  for event in events:
    for name in (event.variable, *event.conditioned):
      if name not in dataset.data_vars:
        problems.append(f"event {event.name!r}: {name!r} is not a data variable of the input")
      elif time_dim not in dataset[name].dims:
        problems.append(f"event {event.name!r}: {name!r} has no {time_dim!r} dimension")
    if event.variable in dataset.data_vars:
      dims = set(dataset[event.variable].dims)
      for name in event.conditioned:
        if name in dataset.data_vars and not dims <= set(dataset[name].dims):
          problems.append(
            f"event {event.name!r}: {event.variable!r} has dimensions {sorted(map(str, dims))},"
            f" not all of {name!r}'s"
          )
    if event.name in dataset.variables:
      problems.append(f"event {event.name!r} is named as a variable or coordinate of the input")
  if problems:
    raise ValueError("; ".join(problems))


def _dask_backed(var: xr.DataArray) -> xr.DataArray:
  """`var` as a Dask array: as it is if it is one, else in its stored chunks (or whole, if in
  memory)."""
  if var.chunks is not None:
    return var
  preferred = var.encoding.get("preferred_chunks")
  if preferred:
    return var.chunk({dim: size for dim, size in preferred.items() if dim in var.dims})
  stored = var.encoding.get("chunks")
  if stored:
    return var.chunk(dict(zip(var.dims, stored, strict=True)))
  return var.chunk()
