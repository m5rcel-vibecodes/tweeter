"""Turn tweets into chat conversations so Tweeter can be talked to like an assistant.

Every training conversation starts with the Tweeter system prompt. Most are requests for
tweets ("write a tweet about #ai", "what's on your mind?", "another one") answered with real
posts from the dataset; some are short everyday chats from open chat datasets, so the model
keeps its conversational skills; a few teach it who it is.
"""

from __future__ import annotations

import ast
import json
import logging
import random
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = (
    "You are Tweeter, a small AI trained on public posts from X. "
    "You talk like a tweet: short, casual and to the point."
)

TOPIC_REQUESTS = [
    "Write a tweet about {t}.",
    "Tweet something about {w}.",
    "Can you post something on {t}?",
    "Give me a tweet about {w}",
    "What's your take on {w}?",
    "{t}",
    "Post about {w}",
    "Say something about {w}.",
    "I need a tweet for {t}",
    "Hot take on {w}?",
    "write me a post about {w}",
    "Thoughts on {w}?",
]
PLAIN_REQUESTS = [
    "Write a tweet.",
    "Tweet something.",
    "What's on your mind?",
    "Post something.",
    "Give me a random tweet.",
    "Say something!",
    "What are you thinking about right now?",
    "Write a post for X.",
    "Tweet me something interesting.",
    "hey, post something",
    "Got a tweet for me?",
    "What's happening?",
]
START_REQUESTS = [
    'Write a tweet that starts with "{s}"',
    "Finish this tweet: {s}",
    "Continue this post: {s}",
    "Start a tweet with: {s}",
]
FOLLOW_UPS = ["Another one.", "One more!", "Again", "Give me another", "more", "Another one about {w}", "Do another on {t}"]

IDENTITY = [
    ("Who are you?", "I'm Tweeter, a small AI trained on public posts from X. Ask me for a tweet about anything."),
    ("What's your name?", "Tweeter. Short posts are my whole personality."),
    ("What are you?", "A tiny language model that learned to write by reading a lot of tweets. I run on your own computer."),
    ("Who made you?", "I was fine-tuned from SmolLM2 on posts from the gk4u/x_dataset_3 dataset, as the Tweeter project."),
    ("What can you do?", "Write tweets on any topic, finish a post you started, or just chat. Try: write a tweet about #ai"),
    ("Are you a real person?", "Nope, I'm an AI. Everything I post is generated, so don't take it as fact."),
    ("Are you ChatGPT?", "No, I'm Tweeter, a much smaller model that only knows how to talk like X."),
    ("hi", "hey! want a tweet about something? give me a topic"),
    ("Hello", "Hello! I'm Tweeter. Give me a topic and I'll post about it."),
    ("Can I trust what you say?", "Not really. I imitate social media, so I can be wrong, biased or just making it up. Double-check anything important."),
    ("How do I use you?", "Just type a topic like #football, ask me to write a tweet, or give me the first words of a post."),
    ("What data were you trained on?", "Public X posts from the gk4u/x_dataset_3 dataset, with links removed and @handles replaced by @user."),
    ("Tell me about yourself", "I'm Tweeter: a 360M-parameter model fine-tuned on public X posts. I write short, tweet-style replies."),
    ("What should I call you?", "Tweeter works 🐦"),
    ("Who built you?", "The Tweeter project, by fine-tuning SmolLM2 on tweets. I run locally on your machine."),
    ("Are you an AI?", "Yep, a small one. I'm Tweeter."),
    ("thanks", "anytime 🙌"),
    ("bye", "logging off ✌️"),
]


def topic_word(topic: str) -> str:
    return topic.lstrip("#").replace("_", " ")


def tweet_conversation(tweets: list[dict[str, Any]], rng: random.Random, system_prompt: str) -> list[dict[str, str]]:
    """One conversation built from 1-3 tweets: first request, then optional follow-ups."""
    messages = [{"role": "system", "content": system_prompt}]
    for i, rec in enumerate(tweets):
        text, topic = rec["text"], rec.get("topic")
        words = text.split()
        if i == 0:
            roll = rng.random()
            if roll < 0.15 and len(words) >= 6 and "\n" not in " ".join(words[:5]):
                start = " ".join(words[: rng.randint(2, 4)])
                request = rng.choice(START_REQUESTS).format(s=start)
            elif topic:
                request = rng.choice(TOPIC_REQUESTS).format(t=topic, w=topic_word(topic))
            else:
                request = rng.choice(PLAIN_REQUESTS)
        else:
            follow = rng.choice(FOLLOW_UPS)
            if "{" in follow and not topic:
                follow = "Another one."
            request = follow.format(t=topic, w=topic_word(topic)) if topic else follow
        messages.append({"role": "user", "content": request})
        messages.append({"role": "assistant", "content": text})
    return messages


def _parse_messages(value: Any) -> list[dict[str, str]] | None:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            try:
                value = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                return None
    if not isinstance(value, list):
        return None
    out = []
    for m in value:
        if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant") or not isinstance(m.get("content"), str):
            return None
        out.append({"role": m["role"], "content": m["content"].strip()})
    return out


def trim_turns(turns: list[dict[str, str]], max_turns: int) -> list[dict[str, str]]:
    """Cut a conversation to at most `max_turns` messages, ending on an assistant reply."""
    turns = turns[:max_turns]
    while turns and turns[-1]["role"] != "assistant":
        turns = turns[:-1]
    return turns


def keep_general_chat(messages: list[dict[str, str]], max_turns: int, max_reply_chars: int) -> bool:
    turns = [m for m in messages if m["role"] != "system"]
    if not turns or turns[0]["role"] != "user" or turns[-1]["role"] != "assistant" or len(turns) > max_turns:
        return False
    for i, t in enumerate(turns):
        if t["role"] != ("user" if i % 2 == 0 else "assistant"):
            return False
    replies = [t["content"] for t in turns if t["role"] == "assistant"]
    if any(len(r) > max_reply_chars or "```" in r for r in replies):
        return False
    lowered = " ".join(replies).lower()
    return "smollm" not in lowered and "hugging face" not in lowered


def load_general_chats(sources: list[str], max_examples: int, max_turns: int, max_reply_chars: int, seed: int) -> list[list[dict[str, str]]]:
    """Read short, clean conversations from Hub parquet files given as "repo_id:path/in/repo.parquet"."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    chats: list[list[dict[str, str]]] = []
    for source in sources:
        repo, _, path = source.partition(":")
        with fs.open(f"datasets/{repo}/{path}", "rb") as f:
            table = pq.read_table(f, columns=["messages"])
        kept = 0
        for value in table.column("messages").to_pylist():
            msgs = _parse_messages(value)
            if not msgs:
                continue
            turns = trim_turns([m for m in msgs if m["role"] != "system"], max_turns)
            if keep_general_chat(turns, max_turns, max_reply_chars):
                chats.append(turns)
                kept += 1
        log.info("General chat: kept %d conversations from %s", kept, source)
    random.Random(seed).shuffle(chats)
    return chats[:max_examples]


def build_conversations(
    tweets: Iterable[dict[str, Any]],
    general: list[list[dict[str, str]]],
    system_prompt: str,
    seed: int,
    multi_turn_fraction: float = 0.2,
    identity_copies: int = 20,
) -> Iterator[dict[str, Any]]:
    """Yield {"messages": [...]} conversations: tweets, general chats and identity Q&A, shuffled.

    Follow-up turns ("another one") always use a tweet with the same topic as the first one,
    so the model learns to stay on topic.
    """
    rng = random.Random(seed)
    groups: dict[str | None, list[dict[str, Any]]] = {}
    for rec in tweets:
        groups.setdefault(rec.get("topic"), []).append(rec)
    convos: list[list[dict[str, str]]] = []
    for topic in sorted(groups, key=lambda t: (t is None, t or "")):
        items = groups[topic]
        rng.shuffle(items)
        i = 0
        while i < len(items):
            n = rng.choice([2, 3]) if rng.random() < multi_turn_fraction else 1
            convos.append(tweet_conversation(items[i : i + n], rng, system_prompt))
            i += n
    for chat in general:
        convos.append([{"role": "system", "content": system_prompt}, *chat])
    for _ in range(identity_copies):
        for q, a in IDENTITY:
            convos.append([{"role": "system", "content": system_prompt}, {"role": "user", "content": q}, {"role": "assistant", "content": a}])
    rng.shuffle(convos)
    for c in convos:
        yield {"messages": c}


def tokenize_conversation(messages: list[dict[str, str]], tok) -> dict[str, list[int]]:
    """Token ids plus labels that are -100 everywhere except the assistant replies (and their end token)."""
    full = tok.apply_chat_template(messages, tokenize=False)
    spans = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prefix = tok.apply_chat_template(messages[:i], tokenize=False, add_generation_prompt=True)
        upto = tok.apply_chat_template(messages[: i + 1], tokenize=False)
        if not full.startswith(upto) or not upto.startswith(prefix):
            raise ValueError("Chat template is not prefix-consistent; cannot mask prompts.")
        spans.append((len(prefix), len(upto)))
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    labels = []
    for tid, (start, _end) in zip(enc["input_ids"], enc["offset_mapping"]):
        inside = any(a <= start < b for a, b in spans)
        labels.append(tid if inside else -100)
    return {"input_ids": enc["input_ids"], "labels": labels}


def write_general_chats(path: Path, chats: list[list[dict[str, str]]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for c in chats:
            f.write(json.dumps({"messages": c}, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
