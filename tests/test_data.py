import json

from tweeter.config import FormatConfig, load_config
from tweeter.data import build_prompt, format_example, prepare


def rows():
    yield {"text": "RT @a: retweeted content here and there", "label": "NULL", "tweet_hashtags": []}
    yield {"text": "Bitcoin just hit a new high today, what a ride", "label": "#bitcoin", "tweet_hashtags": ["#bitcoin"]}
    yield {"text": "bitcoin just hit a NEW high today!!! what a ride", "label": "#bitcoin", "tweet_hashtags": []}
    yield {"text": "ok", "label": "NULL", "tweet_hashtags": []}
    yield {"text": None, "label": "NULL", "tweet_hashtags": []}
    for i in range(50):
        yield {"text": f"Morning thoughts number {i}: coffee first, then the world @friend https://t.co/x",
               "label": "NULL", "tweet_hashtags": ["#Coffee"] if i % 2 else []}


def test_prepare_writes_clean_split(tmp_path):
    cfg = load_config(None, [f"data.output_dir={tmp_path}", "data.val_fraction=0.2"])
    summary = prepare(cfg, rows())
    assert summary["retweet"] == 1
    assert summary["duplicate"] == 1
    assert summary["filtered"] == 1
    assert summary["empty"] == 1
    assert summary["kept"] == 51
    assert summary["train_examples"] + summary["val_examples"] == 51
    records = [json.loads(line) for f in ("train.jsonl", "val.jsonl") for line in (tmp_path / f).read_text().splitlines()]
    texts = {r["text"] for r in records}
    assert "Bitcoin just hit a new high today, what a ride" in texts
    assert all("https://" not in t and "@friend" not in t for t in texts)
    topics = {r["topic"] for r in records}
    assert {"#bitcoin", "#coffee", None} <= topics
    assert json.loads((tmp_path / "stats.json").read_text())["kept"] == 51


def test_max_examples_limits(tmp_path):
    cfg = load_config(None, [f"data.output_dir={tmp_path}", "data.max_examples=5"])
    assert prepare(cfg, rows())["kept"] == 5


def test_format_and_prompt():
    fmt = FormatConfig()
    assert format_example("hello", "#ai", fmt) == "Topic: #ai\nTweet: hello"
    assert format_example("hello", None, fmt) == "Tweet: hello"
    assert build_prompt(fmt, "AI", "I think") == "Topic: #ai\nTweet: I think"


def test_config_overrides_and_unknown_keys(tmp_path):
    cfg = load_config("configs/cpu-quick.yaml", ["train.max_steps=7", "model.lora.r=4"])
    assert load_config(None, ["train.learning_rate=1e-4", "data.max_examples=2e5"]).train.learning_rate == 1e-4
    assert load_config(None, ["data.max_examples=2e5"]).data.max_examples == 200000
    assert cfg.train.max_steps == 7 and cfg.model.lora.r == 4 and cfg.data.max_examples == 20000
    bad = tmp_path / "bad.yaml"
    bad.write_text("train:\n  nope: 1\n")
    try:
        load_config(bad)
    except ValueError as e:
        assert "nope" in str(e)
    else:
        raise AssertionError("unknown key accepted")
