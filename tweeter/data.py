"""Download, clean, deduplicate and split the tweet dataset into local JSONL files."""

from __future__ import annotations

import fnmatch
import json
import logging
import random
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from .clean import clean_text, dedup_key, is_directed_reply, is_retweet, is_toxic, keep_text, normalize_topic, split_bucket
from .config import Config, DataConfig, FormatConfig

log = logging.getLogger(__name__)


def _hub_parquet_files(cfg: DataConfig) -> list[str]:
    """Parquet files of a Hub dataset repo, filtered by `data_files` globs if given."""
    from huggingface_hub import HfApi

    files = [f for f in HfApi().list_repo_files(cfg.dataset_name, repo_type="dataset") if f.endswith(".parquet")]
    patterns = [cfg.data_files] if isinstance(cfg.data_files, str) else (cfg.data_files or [])
    if patterns:
        files = [f for f in files if any(fnmatch.fnmatch(f, pat) for pat in patterns)]
    if cfg.split and any(f"{cfg.split}-" in Path(f).name or f"/{cfg.split}/" in f for f in files):
        files = [f for f in files if f"{cfg.split}-" in Path(f).name or f"/{cfg.split}/" in f]
    return sorted(files)


def iter_hub_parquet(cfg: DataConfig) -> Iterator[dict[str, Any]]:
    """Stream rows straight from the Hub's parquet files, reading only the needed columns.

    Files and row groups are visited in a seeded random order and at most `rows_per_group`
    rows are taken from each, so even a small sample covers many parts of a huge dataset.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    files = _hub_parquet_files(cfg)
    if not files:
        raise FileNotFoundError(f"No parquet files found in {cfg.dataset_name}")
    rng = random.Random(cfg.seed)
    rng.shuffle(files)
    fs = HfFileSystem()
    wanted = [c for c in (cfg.text_column, cfg.topic_column, cfg.hashtags_column) if c]

    # Round-robin over files: one random, not-yet-used row group per file per pass.
    remaining: dict[str, list[int]] = {}
    while True:
        progressed = False
        for path in files:
            if path not in remaining:
                with fs.open(f"datasets/{cfg.dataset_name}/{path}", "rb") as f:
                    order = list(range(pq.ParquetFile(f).metadata.num_row_groups))
                rng.shuffle(order)
                remaining[path] = order
            if not remaining[path]:
                continue
            group = remaining[path].pop()
            progressed = True
            log.info("Reading %s (row group %d)", path, group)
            with fs.open(f"datasets/{cfg.dataset_name}/{path}", "rb", block_size=8 * 2**20) as f:
                pf = pq.ParquetFile(f)
                columns = [c for c in wanted if c in pf.schema_arrow.names]
                if cfg.text_column not in columns:
                    raise KeyError(f"Column {cfg.text_column!r} not in {pf.schema_arrow.names}")
                taken = 0
                for batch in pf.iter_batches(batch_size=cfg.read_batch_size, row_groups=[group], columns=columns):
                    rows = batch.to_pylist()
                    rng.shuffle(rows)
                    yield from rows
                    taken += len(rows)
                    if taken >= cfg.rows_per_group:
                        break
        if not progressed:
            return


def load_raw_rows(cfg: DataConfig) -> Iterable[dict[str, Any]]:
    """Stream rows from the Hugging Face Hub (or a local path) without downloading everything."""
    if cfg.reader == "auto" and not Path(cfg.dataset_name).exists():
        try:
            if _hub_parquet_files(cfg):
                return iter_hub_parquet(cfg)
        except Exception as e:  # not a parquet repo, offline, ...
            log.warning("Direct parquet reading unavailable (%s); using datasets.load_dataset", e)

    from datasets import load_dataset

    kwargs: dict[str, Any] = {"split": cfg.split, "streaming": cfg.streaming}
    if cfg.data_files:
        kwargs["data_files"] = cfg.data_files
    ds = load_dataset(cfg.dataset_name, cfg.dataset_config, **kwargs)
    if cfg.shuffle_buffer and cfg.streaming:
        ds = ds.shuffle(seed=cfg.seed, buffer_size=cfg.shuffle_buffer)
    elif cfg.shuffle_buffer:
        ds = ds.shuffle(seed=cfg.seed)
    return ds


def process_rows(rows: Iterable[dict[str, Any]], cfg: DataConfig, stats: dict[str, int] | None = None) -> Iterator[dict[str, Any]]:
    """Turn raw dataset rows into clean `{"text", "topic"}` records."""
    stats = stats if stats is not None else {}
    for key in ("scanned", "kept", "empty", "retweet", "filtered", "toxic_or_reply", "duplicate"):
        stats.setdefault(key, 0)
    seen: set[bytes] = set()

    for row in rows:
        if cfg.max_scan is not None and stats["scanned"] >= cfg.max_scan:
            break
        if stats["kept"] >= cfg.max_examples:
            break
        stats["scanned"] += 1

        raw = row.get(cfg.text_column)
        if not isinstance(raw, str) or not raw.strip():
            stats["empty"] += 1
            continue
        if cfg.drop_retweets and is_retweet(raw):
            stats["retweet"] += 1
            continue

        text = clean_text(raw, url_replacement=cfg.url_replacement, anonymize_mentions=cfg.anonymize_mentions)
        if not keep_text(text, cfg.min_chars, cfg.max_chars, cfg.min_words, cfg.english_only, cfg.max_hashtags):
            stats["filtered"] += 1
            continue
        if (cfg.drop_toxic and is_toxic(text)) or (cfg.drop_replies and is_directed_reply(text)):
            stats["toxic_or_reply"] += 1
            continue

        if cfg.dedup:
            key = dedup_key(text)
            if key in seen:
                stats["duplicate"] += 1
                continue
            seen.add(key)

        label = row.get(cfg.topic_column) if cfg.topic_column else None
        hashtags = row.get(cfg.hashtags_column) if cfg.hashtags_column else None
        stats["kept"] += 1
        yield {"text": text, "topic": normalize_topic(label, hashtags)}


def prepare(cfg: Config, rows: Iterable[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Write `train.jsonl` and `val.jsonl` to `cfg.data.output_dir`. Returns a summary."""
    dcfg = cfg.data
    out = Path(dcfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if rows is None:
        log.info("Streaming %s (split=%s)...", dcfg.dataset_name, dcfg.split)
        rows = load_raw_rows(dcfg)

    stats: dict[str, int] = {}
    counts = {"train": 0, "val": 0}
    start = time.time()
    with open(out / "train.jsonl", "w", encoding="utf-8") as ftrain, open(out / "val.jsonl", "w", encoding="utf-8") as fval:
        files = {"train": ftrain, "val": fval}
        for rec in process_rows(rows, dcfg, stats):
            bucket = split_bucket(rec["text"], dcfg.val_fraction)
            files[bucket].write(json.dumps(rec, ensure_ascii=False) + "\n")
            counts[bucket] += 1
            if stats["kept"] % 10_000 == 0:
                log.info("kept %d / scanned %d (%.0fs)", stats["kept"], stats["scanned"], time.time() - start)

    summary = {"dataset": dcfg.dataset_name, "train_examples": counts["train"], "val_examples": counts["val"], **stats}
    if cfg.chat.enabled and cfg.chat.general_sources:
        from .chat import load_general_chats, write_general_chats

        c = cfg.chat
        chats = load_general_chats(c.general_sources, c.general_max_examples, c.general_max_turns, c.general_max_reply_chars, dcfg.seed)
        write_general_chats(out / "general_chat.jsonl", chats)
        summary["general_chat_examples"] = len(chats)
    with open(out / "stats.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log.info("Done: %s", summary)
    return summary


def format_example(text: str, topic: str | None, fmt: FormatConfig) -> str:
    prefix = fmt.topic_template.format(topic=topic) if topic else fmt.plain_template
    return prefix + text


def build_prompt(fmt: FormatConfig, topic: str | None = None, start: str = "") -> str:
    if topic:
        topic = normalize_topic(topic) or topic
    return format_example(start, topic, fmt)
