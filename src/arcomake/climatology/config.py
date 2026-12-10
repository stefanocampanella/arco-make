# SPDX-FileCopyrightText: 2026 Stefano Campanella
# SPDX-License-Identifier: MIT
"""The recipe of `compute-climatology` (`ClimatologyConfig`) and the output's groups."""

import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from arcomake.dataset_utils import (
  ReadConfig,
  SaveConfig,
)
from arcomake.datetime_utils import naive_utc
from arcomake.processing_utils import ProcessingStepConfig
from arcomake.retries import RetryConfig

# Weighting scheme applied to the steps of the (centered) window used to
# compute the climatology. The weights depend only on the distance from the
# center of the window and are therefore constant from one year to the next.
WeightingType = Literal["constant", "gaussian", "geometric"]


# How time steps fall into bins: by position in each period, or by day of a 365-day year.
BinningType = Literal["position", "day_of_year"]


# The groups of the output repository: the climatology and the anomaly standard deviation.
GROUPS = ("climatology", "anomaly_std")


# The group of the events' probabilities, written when the recipe declares `[[events]]`.
PROBABILITY_GROUP = "probability"


class EventConfig(BaseModel):
  """An event of a zero-inflated variable, `variable >= threshold` (a wet day, sea ice present):
  its probability per bin is written to the group `probability` as `name`, and the statistics of
  the variables in `conditioned` are computed over the steps where it occurs."""

  model_config = ConfigDict(extra="forbid")

  name: str = Field(min_length=1, description="The probability's variable in `probability`")
  variable: str = Field(min_length=1, description="The variable compared with the threshold")
  threshold: float = Field(allow_inf_nan=False, description="The event: variable >= threshold")
  conditioned: list[str] = Field(
    default_factory=list,
    description=(
      "Variables whose climatology and anomaly std are computed only where the event occurs"
      " (NaN in bins where it never does); they keep their names"
    ),
  )


# Commit metadata: how the statistics were computed ("graph" or "streaming").
METHOD_KEY = "arcomake_method"


class ReferencePeriod(BaseModel):
  """The right-open interval `[start, end)` of the input the statistics are computed over."""

  model_config = ConfigDict(extra="forbid")

  start: datetime.datetime
  end: datetime.datetime

  @field_validator("start", "end")
  @classmethod
  def _without_zone(cls, value: datetime.datetime) -> datetime.datetime:
    # Compared with the time axis, which has no zone.
    naive = naive_utc(value, "reference_period dates are stamps of the time axis")
    assert naive is not None
    return naive

  @model_validator(mode="after")
  def _ordered(self) -> "ReferencePeriod":
    if self.start >= self.end:
      raise ValueError(f"reference_period start ({self.start}) must be before end ({self.end})")
    return self


class ClimatologyConfig(BaseModel):
  model_config = ConfigDict(extra="forbid")

  time_dim: str = "time"
  period: int = Field(ge=1, description="Number of climatology bins")
  bins: BinningType = Field(
    default="position",
    description=(
      'How steps fall into bins: "position" (step k of each period of `period` steps is in bin k)'
      ' or "day_of_year" (daily data, 365 bins, Feb 29 in Feb 28\'s bin)'
    ),
  )
  reference_period: ReferencePeriod | None = Field(
    default=None, description="Compute the statistics over [start, end) only (default: all)"
  )
  window: int = Field(ge=1, description="Number of bins to average over")
  weighting: WeightingType
  weighting_scale: float | None = Field(
    default=None, ge=0.0, description="Scale of the weighting function in bins"
  )
  split_dims: list[str] | None = Field(
    default=None,
    description=(
      "With --streaming (series computed apart): each data variable, and each index along these"
      ' dimensions, is a series (e.g. ["depth"]; default: one series per variable). Warned'
      " about without --streaming"
    ),
  )
  events: list[EventConfig] = Field(
    default_factory=list,
    description=(
      "Events of zero-inflated variables (e.g. wet days, sea ice present): their probabilities in"
      " the group `probability`, and the statistics of the variables they condition computed"
      " where they occur"
    ),
  )
  read: ReadConfig
  preprocess: list[ProcessingStepConfig] = Field(default_factory=list)
  postprocess_climatology: list[ProcessingStepConfig] = Field(default_factory=list)
  postprocess_anomaly_std: list[ProcessingStepConfig] = Field(default_factory=list)
  postprocess_probability: list[ProcessingStepConfig] = Field(default_factory=list)
  save: SaveConfig
  # How often a piece of the copy into the output is written again after a transient error, and
  # how long an attempt may take (`staging.copy`); left out of the recipe's fingerprint, like a
  # download's.
  retries: RetryConfig = Field(default_factory=RetryConfig)

  @model_validator(mode="after")
  def _no_save_group(self) -> "ClimatologyConfig":
    if self.save.group is not None:
      raise ValueError(f"[save] group is not supported: the output's groups are {GROUPS}")
    return self

  @model_validator(mode="after")
  def _split_dims_not_time(self) -> "ClimatologyConfig":
    if self.split_dims is not None and self.time_dim in self.split_dims:
      raise ValueError(f"split_dims cannot include the time dimension {self.time_dim!r}")
    return self

  @model_validator(mode="after")
  def _day_of_year_bins(self) -> "ClimatologyConfig":
    if self.bins == "day_of_year" and self.period != 365:
      raise ValueError(f'bins = "day_of_year" needs period = 365, got {self.period}')
    return self

  @model_validator(mode="after")
  def _events(self) -> "ClimatologyConfig":
    names = [event.name for event in self.events]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
      raise ValueError(f"events {repeated} are declared more than once")
    conditioned = [name for event in self.events for name in event.conditioned]
    twice = sorted({name for name in conditioned if conditioned.count(name) > 1})
    if twice:
      raise ValueError(f"variables {twice} are conditioned by more than one event (or twice)")
    if self.postprocess_probability and not self.events:
      raise ValueError("postprocess_probability needs [[events]]: without them, no probability")
    return self

  def groups(self) -> tuple[str, ...]:
    """The output's groups: `GROUPS`, and `PROBABILITY_GROUP` with events."""
    return (*GROUPS, PROBABILITY_GROUP) if self.events else GROUPS

  def postprocess_steps(self) -> dict[str, list[ProcessingStepConfig]]:
    """The postprocess steps of each of the output's groups."""
    steps = {
      "climatology": self.postprocess_climatology,
      "anomaly_std": self.postprocess_anomaly_std,
      PROBABILITY_GROUP: self.postprocess_probability,
    }
    return {group: steps[group] for group in self.groups()}
