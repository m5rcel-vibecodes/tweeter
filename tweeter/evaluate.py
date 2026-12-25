"""Measure perplexity on the held-out tweets and print sample generations."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .config import Config
from .generate import Tweeter
from .train import tokenize_and_pack


def perplexity(tweeter: Tweeter, cfg: Config, max_samples: int = 2000, batch_size: int = 8) -> dict[str, float]:
    import torch
    from datasets import load_dataset

    val_file = Path(cfg.data.output_dir) / "val.jsonl"
    if not val_file.exists() or val_file.stat().st_size == 0:
        raise FileNotFoundError(f"No validation data at {val_file}")
    ds = load_dataset("json", data_files=str(val_file), split="train")
    ds = ds.select(range(min(max_samples, len(ds))))
    cfg.format = tweeter.fmt
    packed = tokenize_and_pack(ds, tweeter.tokenizer, cfg)
    if len(packed) == 0:
        raise ValueError("Validation set too small for one block.")

    model = tweeter.model
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(packed), batch_size):
            ids = torch.tensor(packed[i : i + batch_size]["input_ids"], device=model.device)
            loss = model(input_ids=ids, labels=ids).loss
            n = ids.numel() - ids.shape[0]
            total_loss += loss.item() * n
            total_tokens += n
    mean = total_loss / total_tokens
    return {"eval_loss": mean, "perplexity": math.exp(min(mean, 50)), "tokens": total_tokens}


def distinct_n(texts: list[str], n: int = 2) -> float:
    grams: list[tuple[str, ...]] = []
    for t in texts:
        words = t.split()
        grams.extend(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
    return len(set(grams)) / len(grams) if grams else 0.0


def evaluate(model_dir: str, cfg: Config, topics: list[str] | None = None, samples: int = 3) -> dict[str, Any]:
    tw = Tweeter.load(model_dir)
    report: dict[str, Any] = perplexity(tw, cfg)
    generations: dict[str, list[str]] = {}
    for topic in topics or [None, "#ai", "#bitcoin", "#football"]:
        generations[topic or "(no topic)"] = tw.generate(topic=topic, n=samples, seed=0)
    all_texts = [t for ts in generations.values() for t in ts]
    report["distinct_1"] = distinct_n(all_texts, 1)
    report["distinct_2"] = distinct_n(all_texts, 2)
    report["samples"] = generations
    return report
