"""Load a trained Tweeter model and generate tweets or chat with it."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from dataclasses import dataclass, field, fields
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
    meta: dict[str, Any] = field(default_factory=dict)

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
        device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        dtype = torch.float32 if device == "cpu" else "auto"
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype).to(device).eval()

        meta = _read_meta(model_dir)
        fmt_values = {f.name: meta.get("format", {}).get(f.name, getattr(FormatConfig(), f.name)) for f in fields(FormatConfig)}
        return cls(model=model, tokenizer=tok, fmt=FormatConfig(**fmt_values), defaults=meta.get("generation", {}), meta=meta)

    @property
    def is_chat(self) -> bool:
        return bool(self.meta.get("chat", {}).get("enabled")) and bool(self.tokenizer.chat_template)

    @property
    def system_prompt(self) -> str | None:
        return self.meta.get("chat", {}).get("system_prompt")

    def _sampling(self, max_new_tokens, temperature, top_p, top_k, repetition_penalty) -> dict[str, Any]:
        d = self.defaults
        temp = temperature if temperature is not None else d.get("temperature", 0.9)
        kwargs: dict[str, Any] = dict(
            max_new_tokens=max_new_tokens or d.get("max_new_tokens", 80),
            do_sample=temp > 0,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            repetition_penalty=repetition_penalty or d.get("repetition_penalty", 1.1),
        )
        if temp > 0:
            kwargs.update(temperature=temp, top_p=top_p or d.get("top_p", 0.95), top_k=top_k or d.get("top_k", 50))
        return kwargs

    def _chat_prompt(self, messages: list[dict[str, str]], assistant_prefix: str = "") -> str:
        if self.system_prompt and (not messages or messages[0]["role"] != "system"):
            messages = [{"role": "system", "content": self.system_prompt}, *messages]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + assistant_prefix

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
        """Write `n` tweets, optionally about `topic` and/or starting with `start`."""
        import torch

        if seed is not None:
            torch.manual_seed(seed)
        if self.is_chat:
            from .clean import normalize_topic

            t = normalize_topic(topic) if topic else None
            request = f"Write a tweet about {t}." if t else "Write a tweet."
            prompt = self._chat_prompt([{"role": "user", "content": request}], start)
        else:
            prompt = build_prompt(self.fmt, topic, start)
        inputs = self.tokenizer([prompt] * n, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, **self._sampling(max_new_tokens, temperature, top_p, top_k, repetition_penalty))
        texts = self.tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        return [_tidy(start + t, self.fmt) for t in texts]

    def chat(
        self,
        messages: list[dict[str, str]],
        on_token: Callable[[str], None] | None = None,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        repetition_penalty: float | None = None,
    ) -> str:
        """Reply to a conversation (list of {"role", "content"}). `on_token` receives text as it streams."""
        import torch
        from transformers import TextIteratorStreamer

        if self.is_chat:
            prompt = self._chat_prompt(messages)
        else:  # completion model: treat the last user message as a topic
            prompt = build_prompt(self.fmt, messages[-1]["content"] if messages else None)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        kwargs = self._sampling(max_new_tokens or self.defaults.get("max_new_tokens", 120), temperature, top_p, top_k, repetition_penalty)
        if on_token is None:
            with torch.no_grad():
                out = self.model.generate(**inputs, **kwargs)
            return _tidy(self.tokenizer.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True), self.fmt)

        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        thread = threading.Thread(target=lambda: self.model.generate(**inputs, **kwargs, streamer=streamer), daemon=True)
        thread.start()
        pieces = []
        for piece in streamer:
            pieces.append(piece)
            on_token(piece)
        thread.join()
        return _tidy("".join(pieces), self.fmt)


def _tidy(text: str, fmt: FormatConfig) -> str:
    # Stop if a completion model starts writing the next example's header.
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
