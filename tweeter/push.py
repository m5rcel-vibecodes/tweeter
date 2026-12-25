"""Publish a trained Tweeter model to the Hugging Face Hub with a model card."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from .train import META_FILE

log = logging.getLogger(__name__)


CHAT_USAGE = """
```bash
pip install "git+https://github.com/m5rcel-vibecodes/tweeter"
tweeter --model hf:{repo_id}
```

```python
from transformers import pipeline

chat = pipeline("text-generation", model="{repo_id}")
messages = [{{"role": "user", "content": "write a tweet about #ai"}}]
print(chat(messages, max_new_tokens=80, do_sample=True, temperature=0.8)[0]["generated_text"][-1]["content"])
```

The chat template already includes Tweeter's system prompt: *{system}*
"""

COMPLETION_USAGE = """
```python
from transformers import pipeline

generator = pipeline("text-generation", model="{repo_id}")
print(generator("Topic: #ai\\nTweet: ", max_new_tokens=60, do_sample=True, temperature=0.9)[0]["generated_text"])
```

Prompt format: `Topic: <topic>\\nTweet: ` (or just `Tweet: `); the model writes the tweet and stops.
"""


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def render_model_card(model_dir: Path, repo_id: str, license: str = "apache-2.0") -> str:
    meta = _load_json(model_dir / META_FILE)
    stats = _load_json(model_dir / "data_stats.json")
    metrics = meta.get("metrics", {})
    dataset = meta.get("dataset", "gk4u/x_dataset_3")
    base = meta.get("base_model")

    front = ["---", f"license: {license}", "language:", "- en", "- multilingual", "library_name: transformers",
             "pipeline_tag: text-generation", "tags:", "- tweets", "- twitter", "- x", "- text-generation",
             "datasets:", f"- {dataset}"]
    if base:
        front += [f"base_model: {base}"]
    front += ["---"]

    def num(value, spec=",d"):
        return format(value, spec) if isinstance(value, (int, float)) else "n/a"

    is_chat = bool(meta.get("chat", {}).get("enabled"))
    if is_chat:
        usage = CHAT_USAGE.format(repo_id=repo_id, system=meta["chat"].get("system_prompt", ""))
    else:
        usage = COMPLETION_USAGE.format(repo_id=repo_id)
    body = f"""
# Tweeter

Tweeter is a small language model that writes short social-media posts in the style of X (Twitter).
{"You can chat with it, or ask it for a tweet about any topic. " if is_chat else ""}It was {"fine-tuned from [" + base + "](https://huggingface.co/" + base + ")" if base else "trained from scratch"}
on [{dataset}](https://huggingface.co/datasets/{dataset}), a collection of public X posts.

## Quick start
{usage}
## Training data

| | |
|---|---|
| Rows read | {num(stats.get("scanned"))} |
| Tweets kept (clean, de-duplicated) | {num(stats.get("kept"))} |
| Train / validation | {num(stats.get("train_examples"))} / {num(stats.get("val_examples"))} |
| Dropped: retweets / filtered / duplicates | {num(stats.get("retweet"))} / {num(stats.get("filtered"))} / {num(stats.get("duplicate"))} |

Cleaning: HTML entities unescaped, links removed, `@mentions` replaced with `@user`, retweets dropped,
posts with fewer than 3 real words or outside the length limits dropped, near-duplicates removed.

## Results

| Metric | Value |
|---|---|
| Training steps | {num(metrics.get("train_steps"))} |
| Final training loss | {num(metrics.get("train_loss"), ".3f")} |
| Validation loss | {num(metrics.get("eval_loss"), ".3f")} |
| Validation perplexity | {num(metrics.get("eval_perplexity"), ".1f")} |

## Limitations and risks

- The model imitates public social-media text, so it can produce false claims, spam-like or crypto-promotional
  posts, offensive language and biased opinions. Do not present its output as fact or as a real person's words.
- It is small, so it loses coherence in long outputs. It is meant for experiments, demos and creative use.
- Do not use it to impersonate people, run inauthentic accounts or generate spam: that breaks X's rules and,
  in many places, the law.
"""
    return "\n".join(front) + "\n" + body


def push(
    model_dir: str,
    repo_id: str,
    private: bool = False,
    token: str | None = None,
    license: str = "apache-2.0",
    extra_files: list[str] | None = None,
    commit_message: str = "Upload Tweeter model",
) -> str:
    from huggingface_hub import HfApi

    path = Path(model_dir)
    if not (path / "config.json").exists():
        raise FileNotFoundError(f"{path} does not look like a saved model (no config.json).")
    (path / "README.md").write_text(render_model_card(path, repo_id, license), encoding="utf-8")

    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    url = api.upload_folder(repo_id=repo_id, folder_path=str(path), commit_message=commit_message,
                            ignore_patterns=["checkpoint-*", "*.pt", "optimizer*", "scheduler*", "rng_state*"])
    for extra in extra_files or []:
        api.upload_file(path_or_fileobj=extra, path_in_repo=Path(extra).name, repo_id=repo_id,
                        commit_message=f"Add {Path(extra).name}")
    log.info("Uploaded to %s", url)
    return f"https://huggingface.co/{repo_id}"
