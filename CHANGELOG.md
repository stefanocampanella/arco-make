# Changelog

Versions follow [Semantic Versioning](https://semver.org). The public interface is the recipes, the
commands and their options, the layout of outputs, and the commit metadata that `download --resume` and
`--extend` read (`arcomake_block`, `arcomake_recipe`). Before 1.0.0 a minor version may change it in ways
that break: 1.0.0 will declare it stable, once a production dataset has been made with it. A version that
changes what an unchanged recipe writes says so here.

## 0.4.0 (2026-12-23)

The climatology leaves arco-make: its only user, moby-dick, computes its own. **A breaking change for
climatology recipes, which no longer run**; `download`, `process` and `validate` write what they wrote, and
their fingerprints do not change. Its image is `oras://ghcr.io/stefanocampanella/arco-make:v0.4.0`.

- **`compute-climatology` is removed**, with its recipes (`[[events]]`, `[[postprocess_climatology]]`, ...).
  Version 0.3.1 and its image remain, to reproduce what they wrote.
- **`ARCOMAKE_UPLOAD_RATE` and `ARCOMAKE_UPLOAD_MARGIN` are no longer settings**: only the climatology's copy
  read them. A settings file that has them gets the warning for unknown keys.
- numba is no longer a direct dependency (xarray-regrid still requires it).

## 0.3.1 (2026-12-12)

The climatology's copy into its output, after two production runs lost their computing to a snapshot
that reached the store late (pull request #34; logbook, 11 Dec). What an unchanged recipe writes does not
change, nor does its fingerprint. Its image is `oras://ghcr.io/stefanocampanella/arco-make:v0.3.1`.

- **A snapshot that reached the store late is retried.** Icechunk refuses a snapshot that the store dates
  more than 10 minutes after the snapshot's own time (`FormatError`, "snapshot timestamp is invalid"),
  and an upload left unanswered gets there late: its attempt waits 10 minutes too before trying again. It
  ended two copies of statistics, at the fork each piece starts with; it is now transient, and the piece
  is written again as the recipe's `[retries]` says. The same kind's other error (a snapshot older than
  its parent) is not retried.
- **The copy's commit is retried** the same way: like a fork, it uploads a snapshot. A failed attempt
  leaves the session's changes as they were.

## 0.3.0 (2026-12-10)

Zero-inflated variables in the climatology, and the attributes of the streaming path's statistics (pull
requests #31 and #32; logbook, 5 and 6 Dec). **What an unchanged recipe writes changes with
`--streaming`:** its statistics' variables now carry the input's attributes. Fingerprints do not change.
Its image is `oras://ghcr.io/stefanocampanella/arco-make:v0.3.0`.

- **Events of zero-inflated variables** (`[[events]]` in a climatology recipe, new). An event is `variable
  >= threshold`, e.g. a wet day (`tp >= 0.001` m) or sea ice present (`siconc >= 0.15`). Its probability
  per bin, weighted over the window like the climatology, goes to a third group of the output,
  `probability`, named after the event, with its own `[[postprocess_probability]]` steps. The variables it
  conditions (`conditioned`, its own variable or others: sea-ice volume and velocities on concentration)
  keep their names in `climatology` and `anomaly_std`, but their statistics are those of the steps where
  it occurs: NaN in bins where it never does. Probability × conditional climatology is the climatology of
  the variable taken as 0 outside the event, which is the unconditional climatology only where the
  variable is 0 there (not for drizzle below the threshold). A recipe that declares events does not load
  in 0.2.2; recipes without them write as before and keep their fingerprint.
- **With `--streaming`, the statistics keep the input variables' attributes** (units, names, standard
  names), as `--graph` always did: the streaming path stored none. Attributes a recipe does not override
  are the input's as they are, on both paths: its `postprocess_*` steps say what the statistics are.
- **With `--streaming`, a postprocess step may name several variables** (`assign_var_attrs`, one table
  per variable): it failed on each series, which holds its own variable only. The attribute steps now
  apply to the output's layout only, whose attributes are the stored ones.

## 0.2.2 (2026-12-01)

The climatology's copy into its output, after a production run lost its computing to one upload (pull
request #29; logbook, 1 Dec). What an unchanged recipe writes does not change, nor does its fingerprint.
Its image is `oras://ghcr.io/stefanocampanella/arco-make:v0.2.2`.

- **The copy uploads as many stored units at once as end in time.** Its threads were bounded by memory
  only: 14 uploads of 1.5 GiB shards shared the link and one outlasted icechunk's bound on an attempt
  (10 min). They are now bounded by the upload too, from the new settings `ARCOMAKE_UPLOAD_RATE` (bytes per
  second, all uploads together; default 20 MB/s) and `ARCOMAKE_UPLOAD_MARGIN` (default 2).
- **The copy writes in pieces, each retried.** Each variable is written in pieces along time, one round of
  uploads each, in one commit as before; a piece that fails with a transient error is written again, as
  the recipe's new `[retries]` table says (as a download's; left out of the fingerprint). A recipe that
  sets it does not load in 0.2.1.
- **The copy logs its progress** after each piece: what is copied and the time left.

## 0.2.1 (2026-11-28)

Fixes from the first weeks of a production download (pull request #27; logbook, 28 Nov). What an
unchanged recipe writes does not change, nor does its fingerprint: a download started with 0.2.0 resumes
with this version. Its image is `oras://ghcr.io/stefanocampanella/arco-make:v0.2.1`.

- **Icechunk requests use arco-make's timeouts and retries.** Icechunk keeps the settings of a storage's
  first request: the output was asked whether it exists, with icechunk's defaults, then opened on the same
  storage, so every download wrote with a 3.1 s connect timeout and no bound on an attempt (a connect
  timeout failed a run; an upload left unanswered most likely hung one for 3 h). Each opening now has a
  storage of its own, a run opens the repository to write itself, and the check whether the output exists
  asks with arco-make's read settings.
- **Icechunk storage errors of the network are transient:** a connection reset, a timeout or a
  throttling answer while writing redoes the block (`[retries]`) instead of failing the run.
- **`[retries] block_timeout`** (new, none by default) bounds each attempt of a block: past it, every
  thread's stack goes to standard error, child processes are ended and the process exits with status 124;
  `--resume` continues. A recipe that sets it does not load in 0.2.0.

## 0.2.0 (2026-11-25)

Most of arco-make was rewritten (pull requests #1 to #26; reasons and measurements are in
[docs/logbook.md](docs/logbook.md)). Recipes and outputs of 0.1.0 do not carry over: see below.

The image of this version is `oras://ghcr.io/stefanocampanella/arco-make:v0.2.0`: from this version on,
each version tag publishes its own image, besides `latest` (the tip of `master`).

### Upgrading from 0.1.0

Commands:

- Outputs are [Icechunk](https://icechunk.io) repositories (Zarr format 3, with versions), not Zarr
  format 2 stores; read them with xarray's `engine = "icechunk"` or icechunk itself (README, "Recipes").
  Zip outputs and the `unpack` command are removed.
- `--overwrite` is now `--replace`: it writes a new version of an existing repository and refuses
  anything else at the path.
- `compute-climatology RECIPE INPUT OUTPUT` writes one repository with the groups `climatology` and
  `anomaly_std`, in place of two output paths.
- Every command runs on `--dask-setup threads` by default (`compute-climatology` used `mpi`);
  `--dask-setup mpi` needs the `mpi` extra.

Recipes (unknown keys, unknown steps and wrong arguments are now errors when the recipe is loaded):

- `[save] compressor` is now `compressors`, a list of Zarr v3 codecs, e.g.
  `compressors = [{name = "blosc", configuration = {cname = "lz4", clevel = 1, shuffle = "shuffle"}}]`.
  Outputs are compressed unless the recipe says `compressors = []`. `[save] consolidated` is removed.
- Download recipes give no chunk sizes: parts' `chunks`, `chunk` steps and regrid `output_chunks` are
  refused, and arco-make plans the chunks of each block. They must give the stored layout, `[save] chunks`
  (and optionally `shards`).
- `start` and `end` may be left out of a recipe and given as `--start`/`--end`.
- A Google Cloud Storage part's `storage_options.requests_timeout` is refused: parts take `timeout`.
- Statistics recipes: `use_flox` is removed; `bins`, `reference_period` and `split_dims` are new.
- Removed steps: `diff_std`, `gaussian_blur_extrapolate`. Some steps take other arguments
  ([docs/steps.md](docs/steps.md)): a 0.1.0 recipe that no longer fits fails when loaded, naming the key.

### New

- `download --resume` continues a failed run; `--extend` appends to an output from its last block. Every
  run writes on its own branch and moves `main` only once it succeeds; retention of old versions
  (`[save] keep_history`, `keep_versions`). Blocks with transient errors are redone (`[retries]`).
- Forecast runs along `init_time` x `lead_time`, with a rolling window (`[forecast]`); the engine
  `ecmwfopendata` (ECMWF open data) and forecast requests to the Early Warning Data Store.
- Checks run on each block before it is committed (`[checks]`).
- Provenance in each commit's metadata: arco-make's version and commit, Python, the system, key package
  versions, the recipe's fingerprint.
- Shards (`[save] shards`, `shard_order`), regrid grids named once (`[grids]`), parts' `rename`,
  `coordinate_tolerance`, `time_offset` and `static_time`, and the steps `sin_cos`, `coverage_attrs`,
  `cell_bounds` and `cell_area`, among others (`arco-make steps`, [docs/steps.md](docs/steps.md)).
- Settings and credentials from `~/.arcomakerc`; `--memory-limit`; `download --plan`.
- `compute-climatology --streaming`: each series apart, as many at a time as fit in memory.

### Changed output for an unchanged recipe

- Outputs without `[save] compressor` were uncompressed; they are now compressed (N1).
- The climatology counts the values each bin has: missing years no longer bias it (with the new
  `bins = "day_of_year"`, Feb 29 falls in Feb 28's bin).
- Statistics keep every coordinate of the input without time (cell bounds included).
- `regrid` passes variables without the horizontal dimensions through.

### Fixed (bugs of 0.1.0)

- A failed read of a Zarr source chunk (a timeout, a connection error) was read as NaN, silently (N8).
- `[save] chunks = -1` over smaller Dask chunks wrote overlapping chunks concurrently and lost values,
  silently (N10).
- Reads from Google Cloud Storage could wait forever (N7); concurrent GRIB opens could crash ecCodes (N6).
- These and the other fixes are listed with their tests in [docs/logbook.md](docs/logbook.md) (N and B
  items).
