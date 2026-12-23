# SPDX-FileCopyrightText: 2026 Stefano Campanella
# SPDX-License-Identifier: MIT
"""End-to-end runs of the commands on the sample recipes in `tests/data` (offline)."""

import pathlib

import numpy as np
import pytest
import xarray as xr
from click.testing import CliRunner, Result

from arcomake import cli
from tests.conftest import open_output, output_group, render_recipe

THREADS = ["--dask-setup", "threads"]


def run(*args: str) -> Result:
  result = CliRunner().invoke(cli, list(args), catch_exceptions=False)
  return result


@pytest.fixture
def recipes(tmp_path: pathlib.Path, sources: pathlib.Path) -> dict[str, pathlib.Path]:
  directory = tmp_path / "recipes"
  directory.mkdir()
  names = ["download", "validate", "process"]
  return {
    name: render_recipe(f"sample_{name}.toml", directory, SOURCES=str(sources)) for name in names
  }


@pytest.fixture
def downloaded(tmp_path: pathlib.Path, recipes) -> pathlib.Path:
  output = tmp_path / "dataset.zarr"
  result = run("download", *THREADS, str(recipes["download"]), str(output))
  assert result.exit_code == 0, result.output
  return output


def test_download_sample_recipe(downloaded: pathlib.Path):
  """The sample recipe gives a merged, regridded, filled dataset with the requested layout."""
  ds = open_output(downloaded)
  assert ds.sizes == {"time": 5, "depth": 3, "lat": 4, "lon": 4}
  assert set(ds.data_vars) == {"t2m", "thetao", "thetao_bottom", "zos", "deptho", "sea_mask"}
  assert ds.attrs["title"] == "Synthetic sample dataset"
  assert (
    str(ds.time.values[0])[:10] == "2020-02-26" and str(ds.time.values[-1])[:10] == "2020-03-01"
  )
  # Inside the sea mask there are no gaps left; outside it, the 3D field is missing.
  assert ds.thetao.where(ds.sea_mask).notnull().sum() == ds.sea_mask.sum() * ds.sizes["time"]
  group = output_group(downloaded)
  assert group["thetao"].chunks == (1, 1, 4, 4)
  assert group["thetao"].dtype == np.float32
  assert group["time"].dtype == np.int32


def test_download_refuses_to_replace_without_the_flag(downloaded: pathlib.Path, recipes):
  """An existing output is never replaced without `--replace` (intent 6)."""
  result = CliRunner().invoke(
    cli, ["download", *THREADS, str(recipes["download"]), str(downloaded)]
  )
  assert result.exit_code != 0
  assert "already exists" in result.output
  result = run("download", *THREADS, "--replace", str(recipes["download"]), str(downloaded))
  assert result.exit_code == 0, result.output


def test_blocks_equal_one_block(tmp_path: pathlib.Path, downloaded: pathlib.Path, recipes):
  """Downloading in blocks of `step`, appended to the output, gives the same dataset as one block
  (intent 7); static variables are written once."""
  recipe = recipes["download"]
  whole = recipe.with_name("one_block.toml")
  text = recipe.read_text()
  assert 'step = "2D"' in text
  whole.write_text(text.replace('step = "2D"', 'step = "5D"'))
  output = tmp_path / "one_block.zarr"
  result = run("download", *THREADS, str(whole), str(output))
  assert result.exit_code == 0, result.output
  xr.testing.assert_identical(open_output(output).load(), open_output(downloaded).load())
  assert "time" not in open_output(downloaded).deptho.dims


def test_validate_sample_dataset(downloaded: pathlib.Path, recipes):
  """The sample dataset passes its checks, with `--fail`."""
  result = run("validate", "--fail", str(recipes["validate"]), str(downloaded))
  assert result.exit_code == 0, result.output


def test_validate_takes_the_dates_of_the_download(
  tmp_path: pathlib.Path, downloaded: pathlib.Path, recipes
):
  """`--start` and `--end` set the time check's bounds, so that a script passes the same dates to
  `download` and `validate` (the arco-ocean recipe had an end typed years too early, C11); a
  recipe without the check gets it from them."""
  args = ("validate", "--fail", str(recipes["validate"]), str(downloaded))
  late = run(*args[:2], "--end", "2020-03-03", *args[2:])
  assert late.exit_code != 0 and "Validation failed" in late.output
  without = tmp_path / "no_time_check.toml"
  text = recipes["validate"].read_text()
  without.write_text(
    text.split("[checks.valid_time_coordinate]")[0] + text.split('freq = "1D"\n')[1]
  )
  assert "valid_time_coordinate" not in without.read_text()
  dates = ("--start", "2020-02-26", "--end", "2020-03-02")
  assert run("validate", "--fail", *dates, str(without), str(downloaded)).exit_code == 0
  only_start = run("validate", "--fail", "--start", "2020-02-26", str(without), str(downloaded))
  assert only_start.exit_code != 0 and "end" in only_start.output


def test_validate_without_dates_fails_before_reading(
  tmp_path: pathlib.Path, downloaded: pathlib.Path, recipes
):
  """A time check without dates (the recipe's or the command's) fails at once, also without
  `--fail`: as a warning, the time axis went unchecked and validate exited 0."""
  text = recipes["validate"].read_text()
  undated = tmp_path / "undated.toml"
  undated.write_text(
    text.replace("start = 2020-02-26T00:00:00\n", "").replace("end = 2020-03-02T00:00:00\n", "")
  )
  assert "start =" not in undated.read_text()
  result = run("validate", str(undated), str(downloaded))
  assert result.exit_code != 0 and "give --start and --end" in result.output


def test_process_sample_dataset(tmp_path: pathlib.Path, downloaded: pathlib.Path, recipes):
  """`process` applies the recipe steps (here a time mean of the dynamic variables)."""
  output = tmp_path / "mean.zarr"
  result = run("process", *THREADS, str(recipes["process"]), str(downloaded), str(output))
  assert result.exit_code == 0, result.output
  mean = open_output(output)
  expected = open_output(downloaded).t2m.mean("time")
  xr.testing.assert_allclose(mean.t2m.load(), expected.load())
  assert "sea_mask" not in mean


def test_zip_outputs_are_refused_before_any_work(recipes, tmp_path: pathlib.Path):
  """Zip outputs were removed with Zarr v3: a `.zip` output path fails at once, before any
  download, instead of becoming a directory with that name."""
  output = tmp_path / "piece.zip"
  result = CliRunner().invoke(cli, ["download", *THREADS, str(recipes["download"]), str(output)])
  assert result.exit_code != 0 and "zip outputs are not supported" in result.output
  assert not output.exists()


@pytest.mark.parametrize("setup", ["localcluster", "processes"])
def test_download_on_worker_processes_writes_what_threads_write(
  tmp_path: pathlib.Path,
  recipes,
  downloaded: pathlib.Path,
  isolated_tempdir: pathlib.Path,
  setup: str,
):
  """Worker processes (the backends and steps pickled to them) write the same output: a local
  cluster's workers see the run's temporary directory, and filter the warnings this process
  filters; Dask's process pool too (it was warned about, untested)."""
  import dask

  output = tmp_path / "cluster.zarr"
  options = {"n_workers": 2, "threads_per_worker": 1, "local_directory": str(isolated_tempdir)}
  with dask.config.set({"localcluster": options, "distributed.dashboard.enabled": False}):
    result = run("download", "--dask-setup", setup, str(recipes["download"]), str(output))
  assert result.exit_code == 0, result.output
  xr.testing.assert_identical(open_output(output).load(), open_output(downloaded).load())
