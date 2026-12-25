"""Load a trained Tweeter model and generate tweets."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from .config import FormatConfig
from .data import build_prompt
from .train import META_FILE


@dataclass
class Tweeter:
    model: Any
    tokenizer: Any
    fmt: FormatConfig
    defaults: dict[str, Any]

    @classmethod
    def load(cls, model_dir: str | Path, device: str | None = None) -> "Tweeter":
        """Load from a local folder or a Hugging Face Hub repo id."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_dir = str(model_dir)
        tok = AutoTokenizer.from_pretrained(model_dir)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = AutoModelForCausalLM.from_pretrained(model_dir).to(device).eval()

        meta = _read_meta(model_dir)
        fmt_values = {f.name: meta.get("format", {}).get(f.name, getattr(FormatConfig(), f.name)) for f in fields(FormatConfig)}
        return cls(model=model, tokenizer=tok, fmt=FormatConfig(**fmt_values), defaults=meta.get("generation", {}))

    def generate(
        self,
        topic: str | None = None,
        start: str = "",
        n: int = 1,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        repetition_penalty: float | None = None,
        seed: int | None = None,
    ) -> list[str]:
        import torch

        if seed is not None:
            torch.manual_seed(seed)
        d = self.defaults
        prompt = build_prompt(self.fmt, topic, start)
        inputs = self.tokenizer([prompt] * n, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
        temp = temperature if temperature is not None else d.get("temperature", 0.9)
        kwargs = dict(
            max_new_tokens=max_new_tokens or d.get("max_new_tokens", 80),
            do_sample=temp > 0,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            repetition_penalty=repetition_penalty or d.get("repetition_penalty", 1.1),
        )
        if temp > 0:
            kwargs.update(temperature=temp, top_p=top_p or d.get("top_p", 0.95), top_k=top_k or d.get("top_k", 50))
        with torch.no_grad():
            out = self.model.generate(**inputs, **kwargs)
        new_tokens = out[:, inputs["input_ids"].shape[1] :]
        texts = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        return [_tidy(start + t, self.fmt) for t in texts]


def _tidy(text: str, fmt: FormatConfig) -> str:
    # Stop if the model starts writing the next example's header.
    for marker in {fmt.plain_template.strip(), fmt.topic_template.split("{")[0].strip()}:
        if marker and f"\n{marker}" in text:
            text = text.split(f"\n{marker}")[0]
    return text.strip()


def _read_meta(model_dir: str) -> dict[str, Any]:
    local = Path(model_dir) / META_FILE
    if local.exists():
        return json.loads(local.read_text(encoding="utf-8"))
    try:  # a Hub repo id
        from huggingface_hub import hf_hub_download

        return json.loads(Path(hf_hub_download(model_dir, META_FILE)).read_text(encoding="utf-8"))
    except Exception:
        return {}
