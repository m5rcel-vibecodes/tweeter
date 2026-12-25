"""Pure text-cleaning and filtering helpers for tweets."""

from __future__ import annotations

import hashlib
import html
import re
import unicodedata

URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"(?<![\w@])@\w{1,30}")
RETWEET_RE = re.compile(r"^\s*RT\s+@\w+", re.IGNORECASE)
SPACES_RE = re.compile(r"[ \t\u00a0\u2000-\u200b\u3000]+")
NEWLINES_RE = re.compile(r"\n{3,}")
WORD_RE = re.compile(r"[^\W\d_]{2,}", re.UNICODE)

_ENGLISH_STOPWORDS = frozenset(
    "the an and or but is are was were be been to of in on for with at by from this that it its "
    "i you he she we they my your our their him her us them not just what when how why who "
    "all can will do does did have has had am i'm it's don't you're".split()
)
# Frequent function words of other Latin-script languages common on X (es, pt, fr, id, de, it, tl).
_OTHER_STOPWORDS = frozenset(
    "el la los las que de del en y es un una por para con lo se su pero muy más mas como esta está "
    "não nao uma com os mas é ele ela você voce isso "
    "le les des et est une pour pas qui dans sur avec ce je tu il elle nous vous "
    "yang dan di ini itu tidak aku kamu ada dengan untuk dari ke juga sudah "
    "der die das und ist nicht ich du mit auf ein eine zu sie wir "
    "il che di non per una sono questo "
    "ang ng mga sa na ako ko ka".split()
)
# Slurs, insults and the harshest profanity. Tweets matching this are dropped when data.drop_toxic is on,
# so a chat model trained on them does not insult the person it talks to.
TOXIC_RE = re.compile(
    r"\b(fuck\w*|f\*+k\w*|cunt\w*|bitch\w*|idiot\w*|moron\w*|retard\w*|stupid\w*|dumbass\w*|dumb\s*fuck\w*|"
    r"kys|kill\s+yourself|kill\s+urself|whore\w*|slut\w*|n[i1]gg\w*|fag\w*|twat\w*|wank\w*|pedo\w*|nazi\w*|"
    r"shut\s+up|loser\w*|pathetic|scum\w*|trash\s+human)\b",
    re.IGNORECASE,
)
# Replies aimed at another person ("You're wrong", "@user lol") read as hostile coming from an assistant.
DIRECTED_RE = re.compile(r"^(@user\b|you\b|your\b|you'?re\b|you’re\b|ur\b|u\b)", re.IGNORECASE)


def is_toxic(text: str) -> bool:
    return bool(TOXIC_RE.search(text))


def is_directed_reply(text: str) -> bool:
    return bool(DIRECTED_RE.match(text.strip()))


NULL_TOPICS = frozenset({"", "null", "none", "nan", "n/a"})


def is_retweet(text: str) -> bool:
    return bool(RETWEET_RE.match(text or ""))


def clean_text(text: str, url_replacement: str = "", anonymize_mentions: bool = True) -> str:
    """Normalise a raw tweet: unescape HTML, drop control chars, handle links and @mentions."""
    if not text:
        return ""
    text = html.unescape(text)
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Drop control characters (keep newlines) and zero-width joiners used as filler.
    text = "".join(ch for ch in text if ch == "\n" or unicodedata.category(ch)[0] != "C")
    text = URL_RE.sub(url_replacement, text)
    if anonymize_mentions:
        text = MENTION_RE.sub("@user", text)
    text = SPACES_RE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = NEWLINES_RE.sub("\n\n", text)
    return text.strip()


def content_words(text: str) -> list[str]:
    """Words that are not hashtags, mentions or link placeholders."""
    tokens = [t for t in text.split() if not t.startswith(("#", "@", "<url"))]
    return WORD_RE.findall(" ".join(tokens))


def looks_english(text: str) -> bool:
    """Cheap heuristic: mostly ASCII letters and more English than other function words."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    if sum(c.isascii() for c in letters) / len(letters) < 0.9:
        return False
    words = [w.lower().strip(".,!?;:\"()…“”") for w in text.replace("’", "'").split()]
    english = sum(w in _ENGLISH_STOPWORDS for w in words)
    other = sum(w in _OTHER_STOPWORDS for w in words)
    return english >= 1 and english > other


def keep_text(
    text: str,
    min_chars: int = 20,
    max_chars: int = 400,
    min_words: int = 3,
    english_only: bool = False,
    max_hashtags: int | None = 5,
) -> bool:
    if not (min_chars <= len(text) <= max_chars):
        return False
    if max_hashtags is not None and sum(t.startswith("#") for t in text.split()) > max_hashtags:
        return False
    if len(content_words(text)) < min_words:
        return False
    if english_only and not looks_english(text):
        return False
    return True


def dedup_key(text: str) -> bytes:
    """Hash of a loosely normalised tweet so near-identical copies collide."""
    norm = re.sub(r"[\W_]+", "", text.lower())
    return hashlib.blake2b(norm.encode("utf-8"), digest_size=8).digest()


def normalize_topic(label, hashtags=None) -> str | None:
    """Pick a topic: the dataset label if meaningful, otherwise the first hashtag."""
    candidates: list[str] = []
    if isinstance(label, str):
        candidates.append(label)
    if isinstance(hashtags, str):
        candidates.append(hashtags)
    elif hashtags is not None:
        try:
            candidates.extend(h for h in hashtags if isinstance(h, str))
        except TypeError:
            pass
    for cand in candidates:
        topic = cand.strip().lower()
        if topic.lower() in NULL_TOPICS:
            continue
        topic = re.sub(r"\s+", " ", topic)[:50]
        if not topic.startswith("#") and re.fullmatch(r"\w+", topic):
            topic = "#" + topic
        return topic
    return None


def split_bucket(text: str, val_fraction: float) -> str:
    """Deterministic train/validation split by content hash."""
    h = int.from_bytes(hashlib.md5(text.encode("utf-8")).digest()[:4], "big")
    return "val" if (h % 100_000) < val_fraction * 100_000 else "train"
