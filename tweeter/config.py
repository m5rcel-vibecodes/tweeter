"""Configuration: YAML files mapped onto dataclasses, with `--set a.b=c` overrides."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    # Where the raw tweets come from.
    dataset_name: str = "gk4u/x_dataset_3"
    dataset_config: str | None = None
    split: str = "train"
    # Optional glob of files inside the dataset repo, e.g. "data/train-0000*.parquet",
    # to read only part of a very large dataset.
    data_files: str | list[str] | None = None
    streaming: bool = True
    # "auto": read Hub parquet files directly with pyarrow (low memory, samples across files);
    # falls back to `datasets.load_dataset` for anything else. "datasets" forces the fallback.
    reader: str = "auto"
    # With the parquet reader: take at most this many rows from one row group before moving on,
    # so the sample spans many files (and time periods) instead of one.
    rows_per_group: int = 10_000
    read_batch_size: int = 5_000
    text_column: str = "text"
    # Column holding a topic/hashtag label (SN13-style datasets call it `label`).
    topic_column: str | None = "label"
    # Column holding a list of hashtags, used as a fallback topic.
    hashtags_column: str | None = "tweet_hashtags"

    # How much to keep.
    max_examples: int = 200_000  # kept (clean, unique) tweets
    max_scan: int | None = None  # stop after reading this many raw rows
    val_fraction: float = 0.01
    shuffle_buffer: int = 10_000  # 0 disables shuffling of the stream
    seed: int = 42

    # Cleaning / filtering.
    min_chars: int = 20
    max_chars: int = 400
    min_words: int = 3
    drop_retweets: bool = True
    url_replacement: str = ""  # "" removes links; e.g. "<url>" keeps a placeholder
    anonymize_mentions: bool = True  # @someone -> @user
    english_only: bool = True  # the default base model (SmolLM2) is English-centric
    max_hashtags: int | None = 5  # drop hashtag-stuffed spam
    dedup: bool = True

    output_dir: str = "data/processed"


@dataclass
class LoraSettings:
    enabled: bool = False
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )


@dataclass
class ModelConfig:
    base_model: str = "HuggingFaceTB/SmolLM2-135M"
    tokenizer: str | None = None  # defaults to base_model
    from_scratch: bool = False
    # Architecture used when from_scratch is true (a small Llama-style decoder).
    scratch: dict[str, Any] = field(
        default_factory=lambda: {
            "hidden_size": 256,
            "intermediate_size": 768,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "max_position_embeddings": 512,
        }
    )
    lora: LoraSettings = field(default_factory=LoraSettings)


@dataclass
class FormatConfig:
    # How each training example is laid out. The model learns to continue after "Tweet: ".
    topic_template: str = "Topic: {topic}\nTweet: "
    plain_template: str = "Tweet: "


@dataclass
class TrainConfig:
    output_dir: str = "outputs/tweeter"
    block_size: int = 256
    num_train_epochs: float = 1.0
    max_steps: int = -1
    per_device_train_batch_size: int = 16
    per_device_eval_batch_size: int = 16
    gradient_accumulation_steps: int = 2
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup: float = 0.03  # fraction of steps (<1) or number of steps (>=1)
    lr_scheduler_type: str = "cosine"
    logging_steps: int = 20
    eval_steps: int = 500
    save_steps: int = 500
    save_total_limit: int = 2
    precision: str = "auto"  # auto | bf16 | fp16 | fp32
    gradient_checkpointing: bool = False
    num_proc: int = 4
    max_eval_samples: int | None = 2000
    report_to: str = "none"  # e.g. "tensorboard", "wandb"
    seed: int = 42
    resume_from_checkpoint: str | bool | None = None


@dataclass
class GenerationDefaults:
    max_new_tokens: int = 80
    temperature: float = 0.9
    top_p: float = 0.95
    top_k: int = 50
    repetition_penalty: float = 1.1


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    format: FormatConfig = field(default_factory=FormatConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    generation: GenerationDefaults = field(default_factory=GenerationDefaults)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _build(cls: type, values: dict[str, Any] | None):
    """Recursively build a dataclass from a dict, rejecting unknown keys."""
    values = values or {}
    known = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys: {sorted(unknown)}")
    kwargs = {}
    for name, value in values.items():
        default = getattr(cls(), name)
        if dataclasses.is_dataclass(default) and isinstance(value, dict):
            kwargs[name] = _build(type(default), value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def _apply_override(raw: dict[str, Any], override: str) -> None:
    if "=" not in override:
        raise ValueError(f"Override must look like section.key=value, got {override!r}")
    path, value = override.split("=", 1)
    keys = path.strip().split(".")
    node = raw
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = yaml.safe_load(value)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    raw: dict[str, Any] = {}
    if path:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    for override in overrides or []:
        _apply_override(raw, override)
    return _build(Config, raw)
