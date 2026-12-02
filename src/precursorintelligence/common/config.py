"""Configuration loading and validation.

Two files make up the settings:
  * ``configs/ingestion/sources.yaml`` - what to download and the security rules (same in every environment)
  * ``configs/<env>.yaml``             - which storage / database backends to use (dev, prod)

The gold node also reads ``configs/labels.yaml`` and ``configs/splits.yaml`` (their own loaders below), the
validate command ``configs/validation.yaml``, and the ML pipeline ``configs/ml.yaml``.

``${VAR}`` and ``${VAR:-default}`` placeholders are expanded from the process environment, so secrets
(database URLs, bucket names) never have to be written into a config file.
"""

from __future__ import annotations

import os
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MODULE_ROOT = Path(__file__).resolve().parents[3]  # repository root (src layout, editable install)
PROJECT_ROOT_ENV = "PI_PROJECT_ROOT"


def project_root() -> Path:
    """Directory holding ``configs/``; relative paths in the configs resolve against it.

    Defaults to the repository root. Set ``PI_PROJECT_ROOT`` when the package is installed non-editable
    (e.g. in a Docker image) so ``configs/`` is found outside site-packages.
    """
    override = os.environ.get(PROJECT_ROOT_ENV)
    return Path(override).expanduser().resolve() if override else MODULE_ROOT


_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


class ConfigError(ValueError):
    """Raised when a configuration file is missing, malformed or unsafe."""


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):

        def repl(m: re.Match[str]) -> str:
            name, default = m.group(1), m.group(2)
            resolved = os.environ.get(name, default)
            if resolved is None:
                raise ConfigError(
                    f"environment variable {name} is required by the config but not set"
                )
            return resolved

        return _ENV_PATTERN.sub(repl, value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"config file must contain a mapping: {path}")
    expanded: dict[str, Any] = _expand_env(data)
    return expanded


# --------------------------------------------------------------------------- sources.yaml


class Endpoints(BaseModel):
    archive: str
    current: str
    metastore_item: str


class SourceCfg(BaseModel):
    name: str
    base_url: str
    api_prefix: str
    theme_slug: str
    endpoints: Endpoints
    allowed_download_path_regex: str

    @field_validator("base_url")
    @classmethod
    def _https_only(cls, v: str) -> str:
        if not v.startswith("https://"):
            raise ValueError("source.base_url must use https://")
        return v.rstrip("/")

    @field_validator("allowed_download_path_regex")
    @classmethod
    def _anchored(cls, v: str) -> str:
        if not (v.startswith("^") and v.endswith("$")):
            raise ValueError("allowed_download_path_regex must be anchored with ^...$")
        re.compile(v)
        return v


class ScopeCfg(BaseModel):
    include_types: list[str] = Field(default_factory=lambda: ["theme", "current"])
    min_zip_date: date
    max_zip_date: date | None = None
    vintage_start: str

    @field_validator("vintage_start")
    @classmethod
    def _yyyy_mm(cls, v: str) -> str:
        if not re.fullmatch(r"\d{4}-\d{2}", v):
            raise ValueError("vintage_start must be YYYY-MM")
        return v


class TableSpec(BaseModel):
    dataset_id: str | None = None
    patterns: list[str]
    extract: bool = True
    has_processing_date: bool = True  # False: the vintage is expected to come from the file name

    @field_validator("patterns")
    @classmethod
    def _compile(cls, v: list[str]) -> list[str]:
        for p in v:
            re.compile(p)
        return v


class ExtractCfg(BaseModel):
    only_in_scope: bool = True


class HttpCfg(BaseModel):
    user_agent: str
    connect_timeout_s: float = 10
    read_timeout_s: float = 120
    max_retries: int = 5
    backoff_initial_s: float = 2
    backoff_max_s: float = 60
    max_parallel_downloads: int = Field(3, ge=1, le=8)
    chunk_bytes: int = 8 * 1024 * 1024
    max_redirects: int = 3


class ZipLimits(BaseModel):
    max_members: int = 500
    max_total_uncompressed_bytes: int = 5 * 1024**3
    max_compression_ratio: float = 100.0
    ratio_check_min_bytes: int = 10 * 1024**2
    allowed_extensions: list[str] = Field(
        default_factory=lambda: [".csv", ".json", ".pdf", ".xlsx", ".txt"]
    )
    max_nested_depth: int = 0


class SecurityCfg(BaseModel):
    verify_tls: bool = True
    max_download_bytes: int = 2 * 1024**3
    allowed_content_types: list[str] = Field(default_factory=lambda: ["application/zip"])
    zip: ZipLimits = Field(default_factory=ZipLimits)

    @field_validator("verify_tls")
    @classmethod
    def _tls_must_be_on(cls, v: bool) -> bool:
        if not v:
            raise ValueError("security.verify_tls=false is not allowed")
        return v


class ReleaseCheckCfg(BaseModel):
    """check_release (spec §2.0)."""

    # A partial CMS release (not all 7 datasets at one new month) alerts once after this long.
    partial_alert_days: float = Field(default=3, gt=0)
    # A proceed that would only repeat the last one (same deployed commit, its run started, nothing new at CMS)
    # is BLOCKED within this window, so a failure that repeats does not start a failing run, and an email,
    # every hour.
    repeat_after_hours: float = Field(default=24, gt=0)


class SourcesConfig(BaseModel):
    source: SourceCfg
    scope: ScopeCfg
    tables: dict[str, TableSpec]
    out_of_scope_patterns: list[str] = Field(default_factory=list)  # known CMS files not ingested
    extract: ExtractCfg = Field(default_factory=ExtractCfg)
    http: HttpCfg
    security: SecurityCfg = Field(default_factory=SecurityCfg)
    release_check: ReleaseCheckCfg = Field(default_factory=ReleaseCheckCfg)

    @field_validator("out_of_scope_patterns")
    @classmethod
    def _compile_out_of_scope(cls, v: list[str]) -> list[str]:
        for p in v:
            re.compile(p)
        return v


# --------------------------------------------------------------------------- env/<name>.yaml


class ObjectStoreCfg(BaseModel):
    kind: str  # local | memory (tests) | gcs | <any registered adapter>
    root: str
    immutable: str | None = None
    storage_options: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _root_matches_kind(self) -> ObjectStoreCfg:
        # an empty or scheme-less root (e.g. PI_BUCKET_URI set but empty) would make fsspec silently fall
        # back to the local disk, so every layer would land inside the container instead of the bucket
        scheme = {"gcs": "gs://", "memory": "memory://"}.get(self.kind)
        if scheme and not self.root.startswith(scheme):
            raise ValueError(
                f"object_store.root for kind {self.kind!r} must start with {scheme}, got {self.root!r}"
            )
        return self


class MetadataStoreCfg(BaseModel):
    url: str


class TableSinkCfg(BaseModel):
    kind: str = "parquet"
    prefix: str = "bronze"
    options: dict[str, Any] = Field(default_factory=dict)


class LoggingCfg(BaseModel):
    config: str = "configs/logging.yaml"
    log_dir: str = "./logs"
    console_format: Literal["text", "json"] = "text"


class RunLockCfg(BaseModel):
    # A lock older than this was left by a killed run and may be taken over; null = never.
    stale_after_hours: float | None = Field(default=12.0, gt=0)

    @property
    def stale_after(self) -> timedelta | None:
        return None if self.stale_after_hours is None else timedelta(hours=self.stale_after_hours)


class BigQueryCfg(BaseModel):
    """Where ``publish`` loads the month's scores (ML spec §11 Phase 2; the dataset and tables are Terraform's), and
    where ``mirror-metadata`` copies the metadata store (data spec §0.6; the dataset is Terraform's, its tables the
    mirror's)."""

    model_config = ConfigDict(extra="forbid")

    project: str
    dataset: str
    meta_dataset: str
    location: str


class EnvConfig(BaseModel):
    env: str
    object_store: ObjectStoreCfg
    # registered model versions' packages, outside the run folders (ML spec §9.4); only the ML tasks need it
    package_store: ObjectStoreCfg | None = None
    metadata_store: MetadataStoreCfg
    table_sink: TableSinkCfg = Field(default_factory=TableSinkCfg)
    logging: LoggingCfg = Field(default_factory=LoggingCfg)
    run_lock: RunLockCfg = Field(default_factory=RunLockCfg)
    # the scores' BigQuery dataset: prod only; without it publish loads nothing (dev, the toy chain)
    bigquery: BigQueryCfg | None = None

    @model_validator(mode="before")
    @classmethod
    def _unset_package_store(cls, data: Any) -> Any:
        # prod.yaml's root is ${PI_PACKAGES_URI:-}: unset means no package store (build_package_store refuses),
        # never another environment's, and the nodes that don't need one load as before
        store = data.get("package_store") if isinstance(data, dict) else None
        if isinstance(store, dict) and not str(store.get("root") or "").strip():
            data = {**data, "package_store": None}
        # likewise prod.yaml's dataset ${PI_BIGQUERY_DATASET:-}: unset means publish loads nothing
        bq = data.get("bigquery") if isinstance(data, dict) else None
        if isinstance(bq, dict) and not str(bq.get("dataset") or "").strip():
            data = {**data, "bigquery": None}
        return data


class Settings(BaseModel):
    sources: SourcesConfig
    env: EnvConfig
    module_root: Path

    def resolve_path(self, p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else (self.module_root / path).resolve()


# --------------------------------------------------------------------------- gold: labels.yaml, splits.yaml


class LabelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: Literal["citations", "penalties"]
    horizon_months: int = Field(gt=0)


class LabelsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gplus_severities: list[str]
    buffers_months: dict[Literal["citations", "penalties"], Annotated[int, Field(ge=0)]]
    censor_requires_buffer: bool = True
    labels: dict[str, LabelSpec]

    @field_validator("gplus_severities")
    @classmethod
    def _known_severities(cls, v: list[str]) -> list[str]:
        if not v or any(s not in "ABCDEFGHIJKL" or len(s) != 1 for s in v):
            raise ValueError(f"gplus_severities must be a non-empty list of A-L, got {v}")
        return v

    @model_validator(mode="after")
    def _every_source_has_a_buffer(self) -> LabelsConfig:
        missing = {s.source for s in self.labels.values()} - set(self.buffers_months)
        if missing:
            raise ValueError(f"buffers_months has no entry for {sorted(missing)}")
        return self

    def buffer(self, label: str) -> int:
        return self.buffers_months[self.labels[label].source]


class SplitsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spine_start: str  # first spine month t, and where training starts (spec §9.5)
    test_months: int = Field(ge=1)
    calib_months: int = Field(ge=0)
    # [] turns the training-month gate off (gold then logs a warning and records it in the run manifest)
    required_labels: list[str]

    @field_validator("required_labels")
    @classmethod
    def _no_repeats(cls, v: list[str]) -> list[str]:
        if len(set(v)) != len(v):
            raise ValueError(f"required_labels repeats a label: {v}")
        return v

    @field_validator("spine_start")
    @classmethod
    def _yyyy_mm(cls, v: str) -> str:
        if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", v):
            raise ValueError("spine_start must be YYYY-MM")
        return v


class GoldRowsPerT(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min: int = Field(ge=1)
    max: int = Field(ge=1)

    @model_validator(mode="after")
    def _ordered(self) -> GoldRowsPerT:
        if self.min > self.max:
            raise ValueError(f"rows_per_t: min {self.min} is above max {self.max}")
        return self


class GoldShareBand(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected: float = Field(gt=0, lt=1)
    tolerance: float = Field(gt=0, lt=1)


class GoldPriorCfg(BaseModel):
    """Spec §11.2 "sanity vs prior analysis": shares among mature standard surveys from ``surveys_from`` on."""

    model_config = ConfigDict(extra="forbid")

    surveys_from: str
    survey_type: str = Field(min_length=1)
    ij_severities: list[str]
    g_plus_share: GoldShareBand
    ij_share: GoldShareBand
    same_day_penalty_share: GoldShareBand

    @field_validator("surveys_from")
    @classmethod
    def _yyyy_mm(cls, v: str) -> str:
        if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", v):
            raise ValueError("surveys_from must be YYYY-MM")
        return v


class GoldSparseOk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class GoldHandTraceCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    per_class: int = Field(ge=0)
    months_around: int = Field(ge=1)
    seed: int = 0


class GoldChecksConfig(BaseModel):
    """``configs/gold_checks.yaml``: the thresholds of the gold verification gate (spec §11, gold/verify.py)."""

    model_config = ConfigDict(extra="forbid")

    rows_per_t: GoldRowsPerT
    max_month_change_pct: float = Field(gt=0)
    min_non_null_rate_train: float = Field(ge=0, lt=1)
    sparse_ok: list[GoldSparseOk] = []
    base_rate_jump_pp: float = Field(gt=0)
    hand_trace: GoldHandTraceCfg
    prior: GoldPriorCfg | None  # null: skip the check (it needs the full archive)


_SEVERITIES = "ABCDEFGHIJKL"
_YYYY_MM_RE = r"\d{4}-(0[1-9]|1[0-2])"


class FeaturesConfig(BaseModel):
    """``configs/features.yaml``: the values gold's feature formulas use (spec §8)."""

    model_config = ConfigDict(extra="forbid")

    severity_points: dict[str, Annotated[float, Field(ge=0)]]
    severity_bands: dict[str, list[str]]
    std_survey_due_days: Annotated[int, Field(gt=0)]
    occupancy_cap: Annotated[float, Field(gt=0)]
    citation_categories: dict[str, str]
    infection_control_category: str
    footnote_reasons: dict[str, str]
    rating_method_change: str
    penalty_regime_change: str
    # Not in features.yaml: gold sets it from the run's labels config, so features and labels use one G+ set.
    # None (the toy world and feature tests) = configs/labels.yaml.
    gplus_severities: list[str] | None = None

    @model_validator(mode="before")
    @classmethod
    def _gplus_comes_from_labels(cls, data: Any) -> Any:
        if isinstance(data, dict) and "gplus_severities" in data:
            raise ValueError("gplus_severities belongs in labels.yaml, not features.yaml")
        return data

    @model_validator(mode="after")
    def _check(self) -> FeaturesConfig:
        if sorted(self.severity_points) != list(_SEVERITIES):
            raise ValueError("severity_points must give points for exactly A-L")
        banded = sorted(s for band in self.severity_bands.values() for s in band)
        if banded != list(_SEVERITIES):
            raise ValueError("severity_bands must cover A-L once each")
        for name in ("rating_method_change", "penalty_regime_change"):
            if not re.fullmatch(_YYYY_MM_RE, getattr(self, name)):
                raise ValueError(f"{name} must be YYYY-MM")
        return self


class FeatureSpec(BaseModel):
    """One ``configs/feature_registry.yaml`` entry (spec §8)."""

    model_config = ConfigDict(extra="forbid")

    name: str
    family: str
    source_table: str
    formula: str
    first_available_vintage: str
    dtype: Literal["f64", "i64", "bool", "str"]
    model_use: Literal["model", "ablation_only", "product_only"]

    @field_validator("first_available_vintage")
    @classmethod
    def _yyyy_mm(cls, v: str) -> str:
        if not re.fullmatch(_YYYY_MM_RE, v):
            raise ValueError("first_available_vintage must be YYYY-MM")
        return v


class FeatureRegistry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    meta: dict[str, Any] = Field(alias="_meta")
    features: list[FeatureSpec]

    @model_validator(mode="after")
    def _unique_names(self) -> FeatureRegistry:
        names = [f.name for f in self.features]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"feature_registry: duplicate names {dupes}")
        return self

    def family(self, family: str) -> list[FeatureSpec]:
        return [f for f in self.features if f.family == family]


def load_feature_registry(path: str | Path | None = None) -> FeatureRegistry:
    """Load and validate ``configs/feature_registry.yaml``."""
    return _load_model(
        FeatureRegistry, path or project_root() / "configs" / "feature_registry.yaml"
    )


def load_features_config(path: str | Path | None = None) -> FeaturesConfig:
    """Load and validate ``configs/features.yaml``."""
    return _load_model(FeaturesConfig, path or project_root() / "configs" / "features.yaml")


class QmMeasure(BaseModel):
    model_config = ConfigDict(extra="forbid")

    table: Literal["mds_qm_by_vintage", "claims_qm_by_vintage"]
    codes: list[str] = Field(min_length=1)  # CMS measure codes, oldest first; two codes = a bridge


class QmMeasuresConfig(BaseModel):
    """``configs/qm_measures.yaml``: the quality measures gold builds (spec §8.6; Checkpoint 4)."""

    model_config = ConfigDict(extra="forbid")

    measures: dict[str, QmMeasure] = Field(min_length=1)  # feature name -> source; registry order
    deltas: list[str] = []  # measures that also get d6_qm_<name>
    definition_changes: dict[str, str] = {}  # flag column -> first month of the new definition

    @model_validator(mode="after")
    def _check(self) -> QmMeasuresConfig:
        bad = [n for n in self.measures if not re.fullmatch(r"[a-z][a-z0-9_]*", n)]
        if bad:
            raise ValueError(f"measure names must be snake_case column names: {bad}")
        codes = [c for m in self.measures.values() for c in m.codes]
        repeated = sorted({c for c in codes if codes.count(c) > 1})
        if repeated:
            raise ValueError(f"a measure code may map to one measure only: {repeated}")
        unknown = [n for n in self.deltas if n not in self.measures]
        if unknown or len(set(self.deltas)) != len(self.deltas):
            raise ValueError(f"deltas must name each measure at most once, got {self.deltas}")
        months = [m for m in self.definition_changes.values() if not re.fullmatch(_YYYY_MM_RE, m)]
        if months:
            raise ValueError(f"definition_changes months must be YYYY-MM, got {months}")
        return self


def load_qm_measures_config(path: str | Path | None = None) -> QmMeasuresConfig:
    """Load and validate ``configs/qm_measures.yaml``."""
    return _load_model(QmMeasuresConfig, path or project_root() / "configs" / "qm_measures.yaml")


class ValidationLayer(BaseModel):
    """Where one layer's monthly tables are and how a month is found (``configs/validation.yaml``)."""

    model_config = ConfigDict(extra="forbid")

    # one file per month under <layer>/<table>/<partition_key>=YYYY-MM/, or one file split by month_column
    partition_key: str | None = None
    month_column: str | None = None
    tables: list[str] = Field(min_length=1)
    all_months: bool = False  # check every month by default, not only the latest

    @model_validator(mode="after")
    def _one_month_source(self) -> ValidationLayer:
        if (self.partition_key is None) == (self.month_column is None):
            raise ValueError("give exactly one of partition_key and month_column")
        return self


class DriftConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    row_count_change_pct: float = Field(gt=0)
    null_rate_jump_pts: float = Field(gt=0)
    mean_shift_std: float = Field(gt=0)
    skip_columns: list[str] = []  # fnmatch patterns, e.g. "y_*"


class ValidationConfig(BaseModel):
    """``configs/validation.yaml``: the validate command's tables, schema folder and drift thresholds."""

    model_config = ConfigDict(extra="forbid")

    schema_dir: str
    low_cardinality_max: int = Field(gt=0)
    top_values: int = Field(gt=0)
    layers: dict[Literal["silver", "gold"], ValidationLayer]
    drift: DriftConfig

    def schema_path(self, table: str) -> Path:
        path = Path(self.schema_dir)
        return (path if path.is_absolute() else project_root() / path) / f"{table}.yaml"


def load_validation_config(path: str | Path | None = None) -> ValidationConfig:
    """Load and validate ``configs/validation.yaml``."""
    return _load_model(ValidationConfig, path or project_root() / "configs" / "validation.yaml")


def load_labels_config(path: str | Path | None = None) -> LabelsConfig:
    """Load and validate ``configs/labels.yaml``."""
    return _load_model(LabelsConfig, path or project_root() / "configs" / "labels.yaml")


def load_splits_config(path: str | Path | None = None) -> SplitsConfig:
    """Load and validate ``configs/splits.yaml``."""
    return _load_model(SplitsConfig, path or project_root() / "configs" / "splits.yaml")


def load_gold_checks_config(path: str | Path | None = None) -> GoldChecksConfig:
    """Load and validate ``configs/gold_checks.yaml``."""
    return _load_model(GoldChecksConfig, path or project_root() / "configs" / "gold_checks.yaml")


# --------------------------------------------------------------------------- ml.yaml (docs/ML_PIPELINE_SPEC.md)

_KEY_PART = r"[A-Za-z0-9._-]+"
_Positive = Annotated[float, Field(gt=0)]
_NonNegative = Annotated[float, Field(ge=0)]
_Fraction = Annotated[float, Field(gt=0, lt=1)]


def _unique(v: list[str], what: str) -> list[str]:
    if len(set(v)) != len(v):
        raise ValueError(f"{what} repeats an entry: {v}")
    return v


def _ordered_pair(v: tuple[float, float], what: str) -> tuple[float, float]:
    if not v[0] < v[1]:
        raise ValueError(f"{what} must be [low, high] with low < high, got {list(v)}")
    return v


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MlFeaturesCfg(_Strict):
    exclude: list[str] = []
    regime_sensitive: list[str] = []

    @field_validator("exclude", "regime_sensitive")
    @classmethod
    def _no_repeats(cls, v: list[str]) -> list[str]:
        return _unique(v, "features list")


class MlWindowsCfg(_Strict):
    train_months: int = Field(ge=1)
    min_train_months: int = Field(ge=1)
    eval_gap: Literal["production_lag", "purge"]

    @model_validator(mode="after")
    def _min_fits(self) -> MlWindowsCfg:
        if self.min_train_months > self.train_months:
            raise ValueError("windows.min_train_months is larger than windows.train_months")
        return self


class MlFoldsCfg(_Strict):
    k: int = Field(ge=2)


class LrParams(_Strict):
    C: _Positive
    max_iter: int = Field(ge=1)
    onehot_min_frequency: int = Field(ge=1)


class LgbmParams(_Strict):
    """``members.lgbm``: the LightGBM parameters (scikit-learn-style names, which LightGBM accepts as aliases). An
    unknown key is a config error (Appendix B, exit 3), never a parameter LightGBM silently ignores. A key left out
    (``None``) takes LightGBM's own default; ``n_estimators`` has none here: the number of rounds is always stated."""

    n_estimators: int = Field(ge=1)
    learning_rate: _Positive | None = None
    num_leaves: int | None = Field(default=None, ge=2)
    max_depth: int | None = None
    min_child_samples: int | None = Field(default=None, ge=1)
    subsample: Annotated[float, Field(gt=0, le=1)] | None = None
    subsample_freq: int | None = Field(default=None, ge=0)
    colsample_bytree: Annotated[float, Field(gt=0, le=1)] | None = None
    reg_alpha: _NonNegative | None = None
    reg_lambda: _NonNegative | None = None
    min_split_gain: _NonNegative | None = None
    cat_smooth: _NonNegative | None = None
    seed: int | None = None
    deterministic: bool | None = None
    force_col_wise: bool | None = None
    num_threads: int | None = Field(default=None, ge=0)

    def as_dict(self) -> dict[str, bool | int | float]:
        """The keys that are set, as plain values (for LightGBM, MLflow and the tuning proposal)."""
        return self.model_dump(exclude_none=True)


class MlMembersCfg(_Strict):
    lgbm: LgbmParams  # W1 owns the values; tuning proposes new ones
    lr: LrParams


class MlEnsembleCfg(_Strict):
    weights: dict[Literal["lgbm", "lr"], _Positive]


class MlSelectionCfg(_Strict):
    candidates: list[Literal["ensemble", "lgbm", "lr"]] = Field(min_length=1)
    tie_margin: _NonNegative

    @field_validator("candidates")
    @classmethod
    def _no_repeats(cls, v: list[str]) -> list[str]:
        return _unique(v, "selection.candidates")


class MlCalibrationCfg(_Strict):
    method: Literal["platt"]
    fit_recent_months: int = Field(ge=1)


class LeakageFlagCfg(_Strict):
    pr_auc_max: Annotated[float, Field(gt=0, le=1)]
    base_rate_multiple: _Positive


class LeakageCleared(_Strict):
    feature: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class MlChecksCfg(_Strict):
    min_score_facilities: int = Field(ge=1)
    leakage_flag: LeakageFlagCfg
    leakage_cleared: list[LeakageCleared] = []


class BootstrapCfg(_Strict):
    replicates: int = Field(ge=1)
    seed: int


class ShuffledLabelCfg(_Strict):
    n_estimators: int = Field(ge=1)
    shuffles: int = Field(ge=1)  # G2 judges their mean: one shuffle is too noisy for roc_range
    roc_range: tuple[float, float]

    @field_validator("roc_range")
    @classmethod
    def _ordered(cls, v: tuple[float, float]) -> tuple[float, float]:
        return _ordered_pair(v, "shuffled_label.roc_range")


class MlEvaluationCfg(_Strict):
    precision_at: list[_Fraction] = Field(min_length=1)
    ece_bins: int = Field(ge=2)
    bootstrap: BootstrapCfg
    shuffled_label: ShuffledLabelCfg
    development_months: list[str] = []

    @field_validator("development_months")
    @classmethod
    def _yyyy_mm(cls, v: list[str]) -> list[str]:
        bad = [m for m in v if not re.fullmatch(_YYYY_MM_RE, m)]
        if bad:
            raise ValueError(f"development_months must be YYYY-MM, got {bad}")
        return v


class CalibrationGateCfg(_Strict):
    ece_max: _Positive
    slope_range: tuple[float, float]

    @field_validator("slope_range")
    @classmethod
    def _ordered(cls, v: tuple[float, float]) -> tuple[float, float]:
        return _ordered_pair(v, "gates.calibration.slope_range")


class VsChampionGateCfg(_Strict):
    pr_auc_worse_max: _NonNegative
    brier_worse_max: _NonNegative


class RefitGateCfg(_Strict):
    oof_lift_ratio_min: _Positive
    mean_p_band: _Positive
    spearman_min: Annotated[float, Field(ge=-1, le=1)]


class MlGatesCfg(_Strict):
    first_run: Literal["challenger", "promote"]
    calibration: CalibrationGateCfg
    vs_champion: VsChampionGateCfg
    refit: RefitGateCfg


class MlBiasCfg(_Strict):
    slices_config: str
    gate_slices: list[str] = Field(min_length=1)
    gate_min_facilities: int = Field(ge=1)
    gate_min_positives: int = Field(ge=1)
    oe_worse_max: _Positive
    pr_auc_worse_max: _Positive
    oe_abs_max: _Positive
    fdr_alpha: _Fraction
    mitigation: Literal["none", "reweight"]


class MlExplainCfg(_Strict):
    top_raise: int = Field(ge=1)
    top_lower: int = Field(ge=0)
    labels: str
    key_features: int = Field(ge=1)


class MlMonitorCfg(_Strict):
    psi_bins: int = Field(ge=2)
    feature_psi_max: _Positive
    score_psi_max: _Positive
    mean_shift_max: _Positive
    lift_drop_max: _Positive
    champion_lag_months_max: int = Field(ge=0)
    auto_retune: bool  # false: drift and performance flags are reported, but no re-tune starts by itself (§12.2)


class TuningParamCfg(_Strict):
    """One dimension of the tuning search: a ``float`` or ``int`` range ``[low, high]`` (``log``: sampled on a log
    scale) or a ``categorical`` list of ``choices``."""

    kind: Literal["float", "int", "categorical"]
    low: float | None = None
    high: float | None = None
    log: bool = False
    choices: list[float] = []

    @model_validator(mode="after")
    def _shape(self) -> TuningParamCfg:
        if self.kind == "categorical":
            if not self.choices or self.low is not None or self.high is not None or self.log:
                raise ValueError("a categorical tuning parameter takes only choices")
            _unique([str(c) for c in self.choices], "tuning choices")
            return self
        if self.choices or self.low is None or self.high is None:
            raise ValueError(f"a {self.kind} tuning parameter takes low and high, not choices")
        _ordered_pair((self.low, self.high), "tuning range")
        if self.log and self.low <= 0:
            raise ValueError("a log-scale tuning range needs low > 0")
        if self.kind == "int" and not (self.low.is_integer() and self.high.is_integer()):
            raise ValueError("an int tuning range needs integer low and high")
        return self


TUNING_LR_C = "lr_C"  # the tuning.space key of LR's C; every other key is a members.lgbm parameter


class MlTuningCfg(_Strict):
    n_trials: int = Field(ge=1)
    folds: int = Field(ge=2)
    timeout_minutes: _Positive
    early_stopping_rounds: int = Field(ge=1)
    max_rounds: int = Field(ge=1)  # the boosting-round cap early stopping runs within
    seed: int
    space: dict[str, TuningParamCfg] = Field(min_length=1)

    @field_validator("space")
    @classmethod
    def _known(cls, v: dict[str, TuningParamCfg]) -> dict[str, TuningParamCfg]:
        allowed = set(LgbmParams.model_fields) - {"n_estimators"}
        bad = sorted(k for k in v if k != TUNING_LR_C and k not in allowed)
        if bad:
            raise ValueError(
                f"tuning.space keys must be members.lgbm parameters or {TUNING_LR_C}, got {bad}"
            )
        return v


class MlRegistryCfg(_Strict):
    model_name: str = Field(min_length=1)
    experiment: str = Field(min_length=1)
    champion_alias: str = Field(min_length=1)
    challenger_alias: str = Field(min_length=1)


class MlOutputsCfg(_Strict):
    # Object-store keys: root_prefix is "" or "a/b/" (ends with "/"); the others have no leading or trailing "/".
    root_prefix: str = ""
    run_prefix: str
    scores_prefix: str
    status_key: str

    @field_validator("root_prefix")
    @classmethod
    def _prefix(cls, v: str) -> str:
        if v and not re.fullmatch(rf"({_KEY_PART}/)+", v):
            raise ValueError(f"outputs.root_prefix must be empty or like 'ml-dev/', got {v!r}")
        return v

    @field_validator("run_prefix", "scores_prefix", "status_key")
    @classmethod
    def _key(cls, v: str) -> str:
        if not re.fullmatch(rf"{_KEY_PART}(/{_KEY_PART})*", v) or ".." in v.split("/"):
            raise ValueError(
                f"must be a relative object key without leading or trailing '/', got {v!r}"
            )
        return v


class MlConfig(_Strict):
    """``configs/ml.yaml``: every setting of the ML pipeline (docs/ML_PIPELINE_SPEC.md, Appendix B)."""

    version: Literal[1]
    label: str = Field(min_length=1)
    allow_unverified: bool
    features: MlFeaturesCfg
    windows: MlWindowsCfg
    folds: MlFoldsCfg
    members: MlMembersCfg
    ensemble: MlEnsembleCfg
    selection: MlSelectionCfg
    calibration: MlCalibrationCfg
    checks: MlChecksCfg
    evaluation: MlEvaluationCfg
    gates: MlGatesCfg
    bias: MlBiasCfg
    explain: MlExplainCfg
    monitor: MlMonitorCfg
    tuning: MlTuningCfg
    registry: MlRegistryCfg
    outputs: MlOutputsCfg


class EvidenceCfg(_Strict):
    prefix: str  # "agents/evidence/": a relative object key prefix ending with "/"
    citation_months: int = Field(ge=1, le=120)
    penalty_months: int = Field(ge=1, le=120)

    @field_validator("prefix")
    @classmethod
    def _prefix(cls, v: str) -> str:
        if not re.fullmatch(rf"({_KEY_PART}/)+", v) or ".." in v.split("/"):
            raise ValueError(f"evidence.prefix must be like 'agents/evidence/', got {v!r}")
        return v


class AgentsConfig(_Strict):
    """``configs/agents.yaml``: the agents' settings (docs/AGENTS_PLAN.md)."""

    version: Literal[1]
    evidence: EvidenceCfg


def load_agents_config(path: str | Path | None = None) -> AgentsConfig:
    """Load and validate ``configs/agents.yaml``."""
    return _load_model(AgentsConfig, path or project_root() / "configs" / "agents.yaml")


def load_ml_config(path: str | Path | None = None) -> MlConfig:
    """Load and validate ``configs/ml.yaml``."""
    return _load_model(MlConfig, path or project_root() / "configs" / "ml.yaml")


_M = TypeVar("_M", bound=BaseModel)


def _load_model(model: type[_M], path: str | Path) -> _M:
    try:
        return model.model_validate(_read_yaml(Path(path)))
    except ConfigError:
        raise
    except Exception as exc:  # pydantic.ValidationError and yaml errors
        raise ConfigError(str(exc)) from exc


def _absolutize(env: EnvConfig, root: Path) -> EnvConfig:
    """Make relative local paths independent of the current working directory."""
    for store in (env.object_store, env.package_store):
        if store is not None and store.kind == "local" and not Path(store.root).is_absolute():
            store.root = str((root / store.root).resolve())
    url = env.metadata_store.url
    prefix = "sqlite:///"
    if url.startswith(prefix) and ":memory:" not in url:
        db_path = url[len(prefix) :]
        if not Path(db_path).is_absolute():
            env.metadata_store.url = prefix + str((root / db_path).resolve())
    return env


def load_settings(
    env_name: str = "dev",
    *,
    sources_path: str | Path | None = None,
    env_path: str | Path | None = None,
    module_root: Path | None = None,
) -> Settings:
    """Load and validate ``configs/ingestion/sources.yaml`` plus ``configs/<env>.yaml``."""
    module_root = module_root or project_root()
    sources_file = (
        Path(sources_path)
        if sources_path
        else module_root / "configs" / "ingestion" / "sources.yaml"
    )
    env_file = Path(env_path) if env_path else module_root / "configs" / f"{env_name}.yaml"
    try:
        sources = SourcesConfig.model_validate(_read_yaml(sources_file))
        env = EnvConfig.model_validate(_read_yaml(env_file))
    except ConfigError:
        raise
    except Exception as exc:  # pydantic.ValidationError and yaml errors
        raise ConfigError(str(exc)) from exc
    return Settings(sources=sources, env=_absolutize(env, module_root), module_root=module_root)


def load_object_store_cfg(
    env_name: str = "dev", *, env_path: str | Path | None = None, module_root: Path | None = None
) -> ObjectStoreCfg:
    """Only the ``object_store`` block of ``configs/<env>.yaml``, for a reader that needs nothing else (the API).

    Only that block's ``${VAR}`` placeholders are expanded, so a variable another block requires (prod's
    ``PI_DATABASE_URL``) needn't be set where there is no metadata store, e.g. on Cloud Run.
    """
    module_root = module_root or project_root()
    env_file = Path(env_path) if env_path else module_root / "configs" / f"{env_name}.yaml"
    if not env_file.is_file():
        raise ConfigError(f"config file not found: {env_file}")
    try:
        with env_file.open(encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if not isinstance(data, dict) or not isinstance(data.get("object_store"), dict):
            raise ConfigError(f"config file has no object_store mapping: {env_file}")
        cfg = ObjectStoreCfg.model_validate(_expand_env(data["object_store"]))
    except ConfigError:
        raise
    except Exception as exc:  # pydantic.ValidationError and yaml errors
        raise ConfigError(str(exc)) from exc
    if cfg.kind == "local" and not Path(cfg.root).is_absolute():
        cfg.root = str((module_root / cfg.root).resolve())
    return cfg
