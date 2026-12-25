"""Fine-tune (or train from scratch) a causal language model on the prepared tweets."""

from __future__ import annotations

import json
import logging
import math
from itertools import chain
from pathlib import Path
from typing import Any

from .config import Config
from .data import format_example

log = logging.getLogger(__name__)

META_FILE = "tweeter_config.json"


def load_tokenizer(cfg: Config):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.model.tokenizer or cfg.model.base_model)
    if tok.eos_token is None:
        raise ValueError("The tokenizer has no EOS token; Tweeter needs one to separate tweets.")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def build_model(cfg: Config, tok):
    import torch
    from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

    if cfg.model.from_scratch:
        arch = dict(cfg.model.scratch)
        arch.setdefault("max_position_embeddings", max(512, cfg.train.block_size))
        mconf = LlamaConfig(
            vocab_size=len(tok),
            bos_token_id=tok.bos_token_id,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
            tie_word_embeddings=True,
            **arch,
        )
        model = LlamaForCausalLM(mconf)
        log.info("Initialised a new model from scratch: %.1fM parameters", model.num_parameters() / 1e6)
    else:
        model = AutoModelForCausalLM.from_pretrained(cfg.model.base_model, dtype=torch.float32)
        if len(tok) > model.get_input_embeddings().weight.shape[0]:
            model.resize_token_embeddings(len(tok))
        log.info("Loaded %s: %.1fM parameters", cfg.model.base_model, model.num_parameters() / 1e6)

    if cfg.model.lora.enabled:
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as e:  # pragma: no cover
            raise ImportError("LoRA needs `pip install peft`") from e
        lcfg = cfg.model.lora
        model = get_peft_model(
            model,
            LoraConfig(
                r=lcfg.r,
                lora_alpha=lcfg.alpha,
                lora_dropout=lcfg.dropout,
                target_modules=lcfg.target_modules,
                task_type="CAUSAL_LM",
            ),
        )
        model.print_trainable_parameters()
    return model


def tokenize_and_pack(dataset, tok, cfg: Config):
    """Format each tweet, append EOS, then concatenate and cut into `block_size` chunks."""
    block = cfg.train.block_size
    fmt = cfg.format
    eos = tok.eos_token_id

    def tokenize(batch: dict[str, list[Any]]):
        texts = [format_example(t, p, fmt) for t, p in zip(batch["text"], batch["topic"])]
        ids = tok(texts, add_special_tokens=False)["input_ids"]
        return {"input_ids": [x + [eos] for x in ids]}

    def pack(batch: dict[str, list[list[int]]]):
        flat = list(chain.from_iterable(batch["input_ids"]))
        total = (len(flat) // block) * block
        chunks = [flat[i : i + block] for i in range(0, total, block)]
        return {"input_ids": chunks, "attention_mask": [[1] * block for _ in chunks]}

    nproc = cfg.train.num_proc if cfg.train.num_proc and cfg.train.num_proc > 1 else None
    tokenized = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names, num_proc=nproc, desc="Tokenizing")
    return tokenized.map(pack, batched=True, batch_size=1000, num_proc=nproc, desc=f"Packing into {block}-token blocks")


def tokenize_and_pack_chat(conversations, tok, cfg: Config):
    """Tokenise chat conversations with prompt masking, then pack ids and labels into blocks."""
    from .chat import tokenize_conversation

    block = cfg.train.block_size

    def tokenize(batch: dict[str, list[Any]]):
        out = {"input_ids": [], "labels": []}
        for messages in batch["messages"]:
            enc = tokenize_conversation(messages, tok)
            out["input_ids"].append(enc["input_ids"])
            out["labels"].append(enc["labels"])
        return out

    def pack(batch: dict[str, list[list[int]]]):
        ids = list(chain.from_iterable(batch["input_ids"]))
        labels = list(chain.from_iterable(batch["labels"]))
        total = (len(ids) // block) * block
        return {
            "input_ids": [ids[i : i + block] for i in range(0, total, block)],
            "labels": [labels[i : i + block] for i in range(0, total, block)],
            "attention_mask": [[1] * block for _ in range(0, total, block)],
        }

    nproc = cfg.train.num_proc if cfg.train.num_proc and cfg.train.num_proc > 1 else None
    tokenized = conversations.map(tokenize, batched=True, remove_columns=conversations.column_names, num_proc=nproc, desc="Tokenizing chats")
    return tokenized.map(pack, batched=True, batch_size=1000, num_proc=nproc, desc=f"Packing into {block}-token blocks")


def build_chat_datasets(cfg: Config, data_dir: Path) -> dict[str, Any]:
    from datasets import Dataset

    from .chat import build_conversations, read_jsonl

    c = cfg.chat
    general = [r["messages"] for r in read_jsonl(data_dir / "general_chat.jsonl")]
    n_val_general = max(1, len(general) // 50) if general else 0
    train_convos = list(build_conversations(read_jsonl(data_dir / "train.jsonl"), general[n_val_general:], c.system_prompt,
                                            cfg.data.seed, c.multi_turn_fraction, c.identity_copies))
    val_tweets = read_jsonl(data_dir / "val.jsonl")[: cfg.train.max_eval_samples or None]
    val_convos = list(build_conversations(val_tweets, general[:n_val_general], c.system_prompt, cfg.data.seed + 1, 0.0, 0))
    out = {"train": Dataset.from_list(train_convos)}
    if val_convos:
        out["validation"] = Dataset.from_list(val_convos)
    log.info("Chat conversations: %d train, %d validation (%d general chats)", len(train_convos), len(val_convos), len(general))
    return out


def install_chat_template(tok, system_prompt: str) -> None:
    """Make the saved tokenizer default to the Tweeter system prompt when none is given."""
    template = tok.chat_template or ""
    default = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
    if default in template:
        tok.chat_template = template.replace(default, system_prompt.replace("'", "\\'"))


def _precision_flags(choice: str) -> dict[str, bool]:
    import torch

    if choice == "auto":
        if torch.cuda.is_available():
            choice = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        else:
            choice = "fp32"
    return {"bf16": choice == "bf16", "fp16": choice == "fp16"}


def write_meta(out_dir: Path, cfg: Config, extra: dict[str, Any] | None = None) -> None:
    meta = {
        "format": cfg.to_dict()["format"],
        "generation": cfg.to_dict()["generation"],
        "base_model": None if cfg.model.from_scratch else cfg.model.base_model,
        "from_scratch": cfg.model.from_scratch,
        "dataset": cfg.data.dataset_name,
        "block_size": cfg.train.block_size,
        "chat": {"enabled": cfg.chat.enabled, "system_prompt": cfg.chat.system_prompt},
        **(extra or {}),
    }
    with open(out_dir / META_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def train(cfg: Config) -> Path:
    import torch
    from datasets import load_dataset
    from transformers import (
        DataCollatorForLanguageModeling,
        GenerationConfig,
        Trainer,
        TrainingArguments,
        default_data_collator,
        set_seed,
    )

    tcfg = cfg.train
    set_seed(tcfg.seed)
    data_dir = Path(cfg.data.output_dir)
    files = {"train": str(data_dir / "train.jsonl")}
    if (data_dir / "val.jsonl").exists() and (data_dir / "val.jsonl").stat().st_size > 0:
        files["validation"] = str(data_dir / "val.jsonl")
    if not Path(files["train"]).exists():
        raise FileNotFoundError(f"{files['train']} not found: run `tweeter prepare` first.")

    tok = load_tokenizer(cfg)
    if cfg.chat.enabled:
        if not tok.chat_template:
            raise ValueError("chat.enabled needs a base model with a chat template (e.g. SmolLM2-360M-Instruct).")
        packed = {split: tokenize_and_pack_chat(ds, tok, cfg) for split, ds in build_chat_datasets(cfg, data_dir).items()}
    else:
        raw = load_dataset("json", data_files=files)
        if "validation" in raw and tcfg.max_eval_samples:
            raw["validation"] = raw["validation"].select(range(min(tcfg.max_eval_samples, len(raw["validation"]))))
        packed = {split: tokenize_and_pack(ds, tok, cfg) for split, ds in raw.items()}
    if len(packed["train"]) == 0:
        raise ValueError("Not enough training text to fill a single block; lower train.block_size or add data.")
    eval_ds = packed.get("validation")
    if eval_ds is not None and len(eval_ds) == 0:
        eval_ds = None
    log.info("Train blocks: %d, eval blocks: %d", len(packed["train"]), len(eval_ds) if eval_ds else 0)

    model = build_model(cfg, tok)
    if tcfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    out_dir = Path(tcfg.output_dir)
    warmup = tcfg.warmup if tcfg.warmup < 1 else int(tcfg.warmup)
    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=tcfg.num_train_epochs,
        max_steps=tcfg.max_steps,
        per_device_train_batch_size=tcfg.per_device_train_batch_size,
        per_device_eval_batch_size=tcfg.per_device_eval_batch_size,
        gradient_accumulation_steps=tcfg.gradient_accumulation_steps,
        learning_rate=tcfg.learning_rate,
        weight_decay=tcfg.weight_decay,
        warmup_steps=warmup,
        lr_scheduler_type=tcfg.lr_scheduler_type,
        logging_steps=tcfg.logging_steps,
        eval_strategy="steps" if eval_ds is not None else "no",
        eval_steps=tcfg.eval_steps,
        save_strategy="steps",
        save_steps=tcfg.save_steps,
        save_total_limit=tcfg.save_total_limit,
        report_to=tcfg.report_to,
        seed=tcfg.seed,
        dataloader_num_workers=0,
        dataloader_pin_memory=torch.cuda.is_available(),
        **_precision_flags(tcfg.precision),
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=packed["train"],
        eval_dataset=eval_ds,
        data_collator=default_data_collator if cfg.chat.enabled else DataCollatorForLanguageModeling(tok, mlm=False),
        processing_class=tok,
    )
    result = trainer.train(resume_from_checkpoint=tcfg.resume_from_checkpoint)

    metrics: dict[str, Any] = {"train_loss": result.training_loss, "train_steps": result.global_step}
    if eval_ds is not None:
        ev = trainer.evaluate()
        metrics["eval_loss"] = ev["eval_loss"]
        metrics["eval_perplexity"] = math.exp(min(ev["eval_loss"], 50))
    log.info("Metrics: %s", metrics)

    final_dir = out_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model = trainer.model
    if cfg.model.lora.enabled:
        model = model.merge_and_unload()
    g = cfg.generation
    model.generation_config = GenerationConfig(
        do_sample=True,
        max_new_tokens=g.max_new_tokens,
        temperature=g.temperature,
        top_p=g.top_p,
        top_k=g.top_k,
        repetition_penalty=g.repetition_penalty,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    model.config.use_cache = True
    if tcfg.save_dtype != "float32":
        model = model.to(getattr(torch, tcfg.save_dtype))
    if cfg.chat.enabled:
        install_chat_template(tok, cfg.chat.system_prompt)
    model.save_pretrained(final_dir)
    tok.save_pretrained(final_dir)
    write_meta(final_dir, cfg, {"metrics": metrics, "device": "cuda" if torch.cuda.is_available() else "cpu"})
    stats_file = data_dir / "stats.json"
    if stats_file.exists():
        (final_dir / "data_stats.json").write_text(stats_file.read_text(encoding="utf-8"), encoding="utf-8")
    log.info("Saved model to %s", final_dir)
    return final_dir
