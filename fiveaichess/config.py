"""Typed TOML configuration with explicit CLI overrides."""

from dataclasses import asdict, dataclass, fields
import json
from math import isfinite
from pathlib import Path
from types import UnionType
from typing import get_args, get_origin

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


FORMATS = ("fen", "bitboard-bin", "bitboard-parquet", "packed")
PERSPECTIVES = ("white", "side-to-move")
INFERENCE_BACKENDS = ("torch", "numpy", "sparse", "incremental", "native-scalar", "native", "native-bitboards", "native-incremental",
                      "native-incremental-scalar", "int8", "int16")
COMPRESSIONS = ("zstd", "snappy", "gzip", "none")


def choice(name, value, options):
    if value not in options:
        raise ValueError(f"{name} must be one of {', '.join(options)}")


def bounds(name, value, minimum, maximum=None):
    if value < minimum or (maximum is not None and value > maximum):
        interval = f"at least {minimum}" if maximum is None else f"between {minimum} and {maximum}"
        raise ValueError(f"{name} must be {interval}")


@dataclass(frozen=True)
class PreprocessingConfig:
    source: Path | None = None
    output: Path | None = None
    format: str = "packed"
    compression: str = "zstd"
    score_perspective: str | None = None
    verify_stockfish: Path | None = None
    source_revision: str | None = None
    max_positions: int = 100_000
    min_depth: int = 0
    seed: int = 42
    split_percentages: tuple[int, ...] = (90, 5, 5)
    workers: int = 0
    source_batch_size: int = 4096
    shard_rows: int = 16_384
    max_output_bytes: int = 18_000_000_000

    def __post_init__(self):
        choice("format", self.format, FORMATS)
        choice("compression", self.compression, COMPRESSIONS)
        if self.score_perspective is not None:
            choice("score_perspective", self.score_perspective, PERSPECTIVES)
        bounds("min_depth", self.min_depth, 0)
        bounds("workers", self.workers, 0)
        for key in ("max_positions", "source_batch_size", "shard_rows", "max_output_bytes"):
            bounds(key, getattr(self, key), 1)
        if (len(self.split_percentages) != 3 or min(self.split_percentages) < 1
                or sum(self.split_percentages) != 100):
            raise ValueError("split_percentages must be three positive percentages summing to 100")


@dataclass(frozen=True)
class TrainingConfig:
    data_dir: Path = Path("data/capri_training")
    output: Path | None = None
    hidden_widths: tuple[int, ...] = (128, 32)
    activation: str = "relu"
    device: str = "cpu"
    precision: str = "fp32"
    optimizer: str = "adam"
    learning_rate: float = 0.001
    scheduler: str = "constant"
    scheduler_period: int = 20
    scheduler_patience: int = 2
    min_learning_rate: float = 0.0
    warm_start: Path | None = None
    profile_batches: int = 0
    loss: str = "huber"
    huber_delta: float = 1.0
    target_scale_cp: float = 100.0
    clip_cp: float | None = None
    batch_size: int = 256
    epochs: int = 5
    train_samples: int = 10_000
    validation_samples: int = 2_000
    test_samples: int | None = None
    workers: int = 0
    threads: int = 2
    seed: int = 42
    decode_device: str = "device"
    pin_memory: bool = False
    non_blocking: bool = False
    early_stopping_patience: int = 0

    def __post_init__(self):
        if not self.hidden_widths or min(self.hidden_widths) < 1:
            raise ValueError("hidden_widths must contain positive integers")
        choice("activation", self.activation, ("relu",))
        if self.device not in ("cpu", "auto", "cuda") and not (
            self.device.startswith("cuda:") and self.device[5:].isascii() and self.device[5:].isdecimal()
        ):
            raise ValueError("device must be cpu, auto, cuda or cuda:N")
        choice("precision", self.precision, ("fp32", "fp16", "bf16"))
        choice("optimizer", self.optimizer, ("adam", "adamw"))
        choice("loss", self.loss, ("huber", "mse"))
        choice("scheduler", self.scheduler, ("constant", "plateau", "cosine"))
        bounds("scheduler_period", self.scheduler_period, 1)
        bounds("scheduler_patience", self.scheduler_patience, 0)
        bounds("profile_batches", self.profile_batches, 0)
        bounds("min_learning_rate", self.min_learning_rate, 0, self.learning_rate)
        choice("decode_device", self.decode_device, ("device", "cpu"))
        for key in ("learning_rate", "huber_delta", "target_scale_cp", "clip_cp"):
            value = getattr(self, key)
            if value is not None and (not isfinite(value) or value <= 0):
                raise ValueError(f"{key} must be finite and positive")
        for key in ("batch_size", "epochs", "train_samples", "validation_samples", "threads"):
            bounds(key, getattr(self, key), 1)
        if self.test_samples is not None:
            bounds("test_samples", self.test_samples, 1)
        for key in ("workers", "early_stopping_patience"):
            bounds(key, getattr(self, key), 0)
        bounds("seed", self.seed, 0, 2**63 - 2)
        if self.device == "cpu" and (self.precision != "fp32" or self.pin_memory or self.non_blocking):
            raise ValueError("Mixed precision, pinned memory and asynchronous transfer require CUDA")

    @property
    def checkpoint_path(self) -> Path:
        return self.output or self.data_dir / "capri_mlp.pt"


@dataclass(frozen=True)
class InferenceConfig:
    evaluator: str = "material"
    checkpoint: Path | None = None
    expected_hidden_widths: tuple[int, ...] | None = None
    device: str = "cpu"
    cpu_threads: int = 1
    encoder: str = "piece-map"
    backend: str = "torch"
    native_library: Path | None = None
    time_budget_seconds: float = 5.0
    adaptive_stopping: bool = True
    soft_time_fraction: float = 0.5
    stable_transitions: int = 2
    stable_score_change_cp: int = 25
    quiescence: bool = False
    quiescence_depth: int = 6
    quiescence_evasions: int = 8
    quiescence_nodes: int = 0
    transposition_table: bool = False
    tt_entries: int = 65536
    tt_memory_mib: int | None = None
    tt_move_ordering: bool = False
    pv_ordering: bool = False
    promotion_ordering: bool = False
    claim_draws: bool = False
    search_instrumentation: bool = False
    mvv_lva: bool = False
    killer_moves: bool = False
    history_heuristic: bool = False
    search_debug: bool = False
    telemetry: Path | None = None

    def __post_init__(self):
        choice("evaluator", self.evaluator, ("material", "neural"))
        if self.expected_hidden_widths is not None and (
            not self.expected_hidden_widths or min(self.expected_hidden_widths) < 1
        ):
            raise ValueError("expected_hidden_widths must contain positive integers")
        choice("device", self.device, ("cpu",))
        choice("encoder", self.encoder, ("piece-map", "bitboards"))
        choice("backend", self.backend, INFERENCE_BACKENDS)
        if self.evaluator == "neural" and self.backend.startswith("native") and self.native_library is None:
            raise ValueError("native_library is required for a native backend")
        bounds("cpu_threads", self.cpu_threads, 1)
        bounds("quiescence_depth", self.quiescence_depth, 0, 32)
        bounds("quiescence_evasions", self.quiescence_evasions, 1, 32)
        bounds("quiescence_nodes", self.quiescence_nodes, 0)
        bounds("tt_entries", self.tt_entries, 1, 4_194_304)
        if self.tt_memory_mib is not None:
            bounds("tt_memory_mib", self.tt_memory_mib, 1, 4096)
        if not isfinite(self.time_budget_seconds) or self.time_budget_seconds <= 0:
            raise ValueError("time_budget_seconds must be finite and positive")
        if not isfinite(self.soft_time_fraction) or not 0 < self.soft_time_fraction <= 1:
            raise ValueError("soft_time_fraction must be above 0 and at most 1")
        bounds("stable_transitions", self.stable_transitions, 1)
        bounds("stable_score_change_cp", self.stable_score_change_cp, 0)
        if self.evaluator == "material" and self.checkpoint is not None:
            raise ValueError("checkpoint requires evaluator = 'neural'")

    @property
    def checkpoint_path(self) -> Path:
        return self.checkpoint or Path("data/capri_training/capri_mlp.pt")


def typed_value(key, value, annotation):
    if get_origin(annotation) is UnionType:
        if value is None:
            return None
        return typed_value(key, value, get_args(annotation)[0])
    if get_origin(annotation) is tuple:
        if isinstance(value, (tuple, list)):
            return tuple(typed_value(key, item, get_args(annotation)[0]) for item in value)
    elif annotation is Path:
        if isinstance(value, Path) or (isinstance(value, str) and value.strip()):
            return Path(value)
    elif annotation is float and type(value) in (float, int):
        try:
            number = float(value)
        except OverflowError:
            number = float("inf")
        if isfinite(number):
            return number
    elif type(value) is annotation:
        return value
    raise ValueError(f"Invalid value for {key}: {value!r} (expected {annotation})")


def load_config(config_type, path: Path | None = None, overrides: dict | None = None):
    values = {}
    if path is not None:
        with path.open("rb") as file:
            values = tomllib.load(file)
    annotations = {field.name: field.type for field in fields(config_type)}
    validated = {}
    # Validate file keys and types even when a CLI flag overrides them.
    for source in (values, overrides or {}):
        if unknown := source.keys() - annotations.keys():
            raise ValueError(f"Unknown configuration keys: {', '.join(sorted(unknown))}")
        for key, value in source.items():
            validated[key] = typed_value(key, value, annotations[key])
    return config_type(**validated)


def config_dict(config) -> dict:
    """Return a checkpoint/JSON-safe snapshot."""
    return {key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(config).items()}


def save_config(config, path: Path) -> None:
    lines = [f"{key} = {json.dumps(value, ensure_ascii=False)}"
             for key, value in config_dict(config).items() if value is not None]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
