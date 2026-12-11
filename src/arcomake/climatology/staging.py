# SPDX-FileCopyrightText: 2026 Stefano Campanella
# SPDX-License-Identifier: MIT
"""The temporary store both paths compute into, and its copy into the output with the
layout of `[save]`.

Why not write into the output directly: its shards may span every level and the whole grid, so
that one shard needs the statistics of all levels, which the graph path then held until the last
window (logbook, 21 Nov), and the series of the streaming path would share shards. The temporary
store is a plain Zarr v3 DataTree (one group per output), unsharded, chunked as Dask computes
(along time, whole stored units: `_staging_chunks`). The copy then reads it in groups of whole
stored units and writes the output in one commit, on as many threads as hold their units in
memory and upload them in time (`_copy_threads`), one piece at a time, each written again after a
transient error (`copy`).

The store lives in the run's temporary directory (`TMPDIR`), removed with it; on a distributed
client, every worker must see it (checked), since workers write into it.
"""

import dataclasses
import functools
import itertools
import logging
import math
import pathlib
import shutil
import time
from collections.abc import Hashable, Mapping
from typing import Any

import dask
import dask.array
import xarray as xr

from arcomake import icechunk_utils
from arcomake.chunk_plan import COPIES, Budget, dask_threads, detect_budget, stored_warnings
from arcomake.dask_utils import check_workers_reach
from arcomake.dataset_utils import SaveConfig, prepare_for_writing
from arcomake.retries import RetryConfig, with_retries
from arcomake.settings import ArcoMakeSettings
from arcomake.temporary_utils import get_current_temp_registry

logger = logging.getLogger(__name__)

# The upload the copy plans for, unless the environment says (`ARCOMAKE_UPLOAD_RATE`,
# `ARCOMAKE_UPLOAD_MARGIN`): bytes per second to the output's storage, all uploads together, and
# how many times longer than that rate gives an upload may take within icechunk's bound on an
# attempt (`icechunk_utils.WRITE_ATTEMPT_TIMEOUT_MS`).
UPLOAD_RATE = 20_000_000
UPLOAD_MARGIN = 2.0


@dataclasses.dataclass(frozen=True)
class Upload:
  """The upload the copy plans for (`detect_upload`).

  Attributes:
    rate: bytes per second to the output's storage, all uploads together.
    margin: how many times longer than `rate` gives an upload may take within icechunk's bound
      on an attempt.
    source: where they come from, for the log.
  """

  rate: int
  margin: float
  source: str = "given"

  @property
  def in_flight(self) -> int:
    """Bytes the copy may upload at once: uploads sharing `rate` then take at most 1/`margin` of
    icechunk's bound on an attempt each."""
    return int(self.rate * icechunk_utils.WRITE_ATTEMPT_TIMEOUT_MS / 1000 / self.margin)

  def describe(self) -> str:
    return (
      f"{self.rate / 1e6:g} MB/s, margin {self.margin:g} ({self.source}):"
      f" {self.in_flight / 2**30:.1f} GiB at once"
    )


def detect_upload() -> Upload:
  """The upload of this process: `ARCOMAKE_UPLOAD_RATE` and `ARCOMAKE_UPLOAD_MARGIN` where set
  (the command exported those of the settings file), else `UPLOAD_RATE` and `UPLOAD_MARGIN`."""
  current = ArcoMakeSettings()
  rate, margin = current.arcomake_upload_rate, current.arcomake_upload_margin
  set_ = [
    name
    for name, value in (("ARCOMAKE_UPLOAD_RATE", rate), ("ARCOMAKE_UPLOAD_MARGIN", margin))
    if value is not None
  ]
  return Upload(
    UPLOAD_RATE if rate is None else rate,
    UPLOAD_MARGIN if margin is None else margin,
    ", ".join(set_) or "default",
  )


@dataclasses.dataclass
class Stage:
  """A temporary plain Zarr v3 store for the groups of the output (a DataTree), unsharded, and how
  to copy them into the repository with the layout of `[save]` (`stage`, `copy`)."""

  path: pathlib.Path
  staged: dict[str, xr.Dataset]  # the groups with the store's chunks as encodings, for writing
  copies: dict[str, dict[Hashable, tuple[int, ...] | None]]  # the copy's chunks per variable
  # Per group, the attributes, and every variable's attributes and encoding, as computed: the
  # copy takes them back (the computed datasets themselves are not kept).
  restored: dict[
    str, tuple[dict[Hashable, Any], dict[Hashable, tuple[dict[Hashable, Any], dict[str, Any]]]]
  ]
  threads: int | None  # threads of the copy (None: Dask's)
  time_dim: str  # the dimension the copy's pieces divide (`copy`)

  def write(self, compute: bool = True) -> None:
    """Write the groups into the store (with `compute=False`, their metadata only)."""
    xr.DataTree.from_dict(self.staged).to_zarr(
      self.path, mode="w", compute=compute, consolidated=False, zarr_format=3, align_chunks=True
    )


def stage(
  groups: Mapping[str, xr.Dataset], save: SaveConfig, time_dim: str, *, workers: bool = True
) -> Stage:
  """A temporary store for `groups` (in the current registry's directory, `TMPDIR`; with
  `workers`, checked to be seen by every worker of a distributed client, which write into it).

  Its chunks are `_staging_chunks`: Dask's, and along `time_dim` whole stored units. Writing into
  it needs the memory of the series being computed; written directly, shards spanning all levels
  held every level's statistics until the last window (logbook, 21 Nov). The copy reads one
  group of stored units per task: tasks holding more than their share of memory are warned
  about, and the copy runs with as many threads as hold their units and upload them in time
  (`_copy_threads`).
  """
  registry = get_current_temp_registry()
  if registry is None:
    raise RuntimeError("the climatology's temporary store needs a TempDirectoryRegistry")
  path = registry.create_temp_dir(suffix=".zarr")
  if workers:
    check_workers_reach(path, "the temporary store")
  budget = detect_budget()
  staged, copies, units, size = {}, {}, [], 0
  for group, dataset in groups.items():
    prepared = prepare_for_writing(dataset, save)
    for warning in stored_warnings(prepared, budget):
      logger.warning(warning)
    staged[group] = dataset.drop_encoding()
    copies[group] = {}
    for name, var in staged[group].data_vars.items():
      stored, copy = _staging_chunks(
        var.dims,
        var.shape,
        tuple(sizes[0] for sizes in var.chunks or [(n,) for n in var.shape]),
        prepared[name].encoding.get("shards") or prepared[name].encoding.get("chunks"),
        var.dtype.itemsize,
        time_dim,
        budget.target,
      )
      var.encoding["chunks"] = stored
      copies[group][name] = copy
      # A copy task reads whole chunks of the store: it holds the larger of each.
      held = stored if copy is None else tuple(map(max, stored, copy))
      units.append(math.prod(held) * var.dtype.itemsize)
      size += var.nbytes
  free = shutil.disk_usage(path).free
  if free < size:
    logger.warning(
      f"The temporary store may not fit in {path}: {size / 2**30:.1f} GiB before compression,"
      f" {free / 2**30:.1f} GiB free"
    )
  logger.info(f"Temporary store {path} ({size / 2**30:.1f} GiB before compression)")
  restored = {
    group: (
      dict(dataset.attrs),
      {name: (dict(var.attrs), dict(var.encoding)) for name, var in dataset.variables.items()},
    )
    for group, dataset in groups.items()
  }
  upload = detect_upload()
  threads = _copy_threads(units, budget, upload)
  logger.info(
    f"The copy: {threads or budget.threads} threads, each holding a stored unit of up to"
    f" {max(units, default=0) / 2**30:.2f} GiB; memory: {budget.describe()}; upload:"
    f" {upload.describe()}"
  )
  return Stage(path, staged, copies, restored, threads, time_dim)


def _staging_chunks(
  dims: tuple[Hashable, ...],
  shape: tuple[int, ...],
  dask_chunks: tuple[int, ...],
  unit: tuple[int, ...] | None,
  itemsize: int,
  time_dim: str,
  target: int,
) -> tuple[tuple[int, ...], tuple[int, ...] | None]:
  """The chunks of a variable in the temporary store, and the Dask chunks of its copy (None:
  those of the store).

  The copy's chunks are the stored units (`unit`: shards, else chunks), with along `time_dim` as
  many whole units as `target` bytes hold (at least one). The store's chunks are Dask's (the
  first of each dimension), with the copy's along `time_dim` and the units' where they divide
  Dask's: copying reads each chunk of the store once, and one-bin units do not make a store of
  tiny files.
  """
  if unit is None or time_dim not in dims:
    return dask_chunks, None
  copy = [min(u, n) for u, n in zip(unit, shape, strict=True)]
  axis = dims.index(time_dim)
  units = max(1, target // (math.prod(copy) * itemsize))
  copy[axis] = min(shape[axis], copy[axis] * units)
  stored = [
    c if axis_ == axis or d % c == 0 else d
    for axis_, (d, c) in enumerate(zip(dask_chunks, copy, strict=True))
  ]
  return tuple(stored), tuple(copy)


def copy(
  stage: Stage,
  run: icechunk_utils.Run,
  save: SaveConfig,
  *,
  label: str,
  metadata: Mapping[str, Any],
  retries: RetryConfig,
) -> None:
  """The groups of `stage`, opened lazily in Dask chunks of their copies, written into `run`'s
  repository in one commit, with their encodings and attributes as computed, and the layout of
  `[save]`; then `main` moves to it (`Run.finish`, with the recipe's retention).

  The arrays and coordinates are written first, then each variable in pieces along the time
  dimension of as many Dask chunks as the copy has threads (one round of uploads; a variable
  without it is one piece). A piece that fails with a transient error is written again as
  `retries` says (the recipe's `[retries]`; `block_timeout` bounds each attempt of a piece): what
  it had uploaded never reaches the session, and the pieces before it stay. After each piece, the
  log tells how much is copied and how long the rest should take. On 1 Dec one upload that
  outlasted its bound ended the run, written in one go, after 5.3 h of computing. The commit is
  retried the same way: like the fork each piece starts with, it uploads a snapshot, which
  icechunk refuses if it reached the store late (on 11 Dec a fork's 10 minutes ended a copy of
  1.5 h); a failed attempt leaves the session's changes as they were.

  The copy runs in this process, on local threads, at most `stage.threads`: Dask's distributed
  schedulers have no such setting, and every copy task holds a whole stored unit."""
  groups = {group: prepare_for_writing(_reopened(stage, group), save) for group in stage.restored}
  threads = stage.threads or dask_threads()
  pieces = [
    (group, name, region)
    for group, dataset in groups.items()
    for name, var in dataset.data_vars.items()
    for region in _regions(var, stage.time_dim, threads)
  ]
  total = sum(_nbytes(groups[group][name], region) for group, name, region in pieces)
  logger.info(
    f"Copying groups {list(groups)} into {run.path} ({label}) with {save}: {len(pieces)} pieces,"
    f" {total / 2**30:.1f} GiB before compression, {threads} threads"
  )
  local: dict[str, Any] = {"scheduler": "threads"}
  if stage.threads is not None:
    local["num_workers"] = stage.threads
  session = run.session()
  icechunk_utils.empty(session)
  started, done = time.monotonic(), 0
  with dask.config.set(local):
    for group, dataset in groups.items():
      icechunk_utils.create_group(session, dataset, group, save.shard_order)
    for count, (group, name, region) in enumerate(pieces, start=1):
      what = f"Copy of {group}/{name}" + "".join(
        f" {dim} [{part.start}, {part.stop})" for dim, part in region.items()
      )
      piece = xr.Dataset({name: groups[group][name].variable.isel(region)})
      write = functools.partial(
        icechunk_utils.write_region, session, piece, group, region, shard_order=save.shard_order
      )
      with_retries(write, retries, what)
      done += _nbytes(groups[group][name], region)
      elapsed = time.monotonic() - started
      logger.info(
        f"{what} written ({count}/{len(pieces)}): {done / 2**30:.1f} of {total / 2**30:.1f} GiB"
        f" in {elapsed / 60:.0f} min, {elapsed / max(done, 1) * (total - done) / 60:.0f} min left"
      )
  with_retries(
    functools.partial(run.commit, session, label, metadata), retries, f"Commit of {run.path}"
  )
  run.finish(save.retention())


def _reopened(stage: Stage, group: str) -> xr.Dataset:
  """A group of `stage`, opened lazily in Dask chunks of its copy, with its encodings and
  attributes as computed."""
  attrs, variables = stage.restored[group]
  reopened = xr.open_zarr(stage.path, group=group, consolidated=False, chunks=None)
  reopened = reopened.assign(
    {
      name: var.chunk(
        dict(zip(var.dims, stage.copies[group][name] or var.encoding["chunks"], strict=True))
      )
      for name, var in reopened.data_vars.items()
    }
  )
  for name, (var_attrs, encoding) in variables.items():
    reopened[name].attrs = dict(var_attrs)
    reopened[name].encoding = dict(encoding)
  reopened.attrs = dict(attrs)
  assert isinstance(reopened, xr.Dataset)
  return reopened


def _regions(var: xr.DataArray, dim: str, chunks: int) -> list[dict[str, slice]]:
  """The regions of `var`'s pieces: `chunks` of its Dask chunks along `dim` each, or the whole
  variable if it does not have `dim`."""
  if dim not in var.dims or var.chunks is None:
    return [{}]
  sizes = var.chunks[var.dims.index(dim)]
  bounds = [0, *itertools.accumulate(sizes)]
  return [
    {dim: slice(bounds[i], bounds[min(i + chunks, len(sizes))])}
    for i in range(0, len(sizes), chunks)
  ]


def _nbytes(var: xr.DataArray, region: Mapping[str, slice]) -> int:
  """Bytes of `var` in `region`, before compression (nothing is read)."""
  return var.isel(region).nbytes


def _copy_threads(units: list[int], budget: Budget, upload: Upload) -> int | None:
  """Threads for the copy: as many as hold `COPIES` times the largest unit each within the
  budget's memory, and upload it within `upload.in_flight` together, at least one (None: all of
  Dask's).

  Each copy task holds its unit, the pieces read for it and its encoded form: 3.1 GiB for a shard
  of 8 bins, 49 levels and the 0.25 deg grid (1.6 GB); 32 of them did not fit in 110 GB, and 8
  copied as fast as 16 (logbook, 21 Nov). Uploads share the link: more at once only make each
  longer, and 14 shards of 1.6 GB (about 0.9 GB stored) uploaded at once all outlasted icechunk's
  bound on an attempt (logbook, 1 Dec). The units are counted before compression, an upper bound
  of what is uploaded."""
  largest = max(units, default=0)
  if not largest:
    return None
  fits = min(budget.usable // (COPIES * largest), upload.in_flight // largest)
  return None if fits >= budget.threads else max(1, int(fits))
