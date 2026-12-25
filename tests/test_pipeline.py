"""End-to-end: prepare -> train (tiny model from scratch) -> generate -> eval -> model card. No network."""

import json
import random

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")


def make_tokenizer(path, texts):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=400, special_tokens=["<|endoftext|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(texts, trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|endoftext|>", bos_token="<|endoftext|>")
    fast.save_pretrained(path)


def fake_rows(n=400):
    rng = random.Random(0)
    subjects = ["the market", "my cat", "this game", "the new phone", "our team"]
    verbs = ["is amazing", "looks wild", "needs work", "made my day", "is trending"]
    tags = [["#crypto"], ["#cats"], ["#gaming"], [], ["#football"]]
    for i in range(n):
        j = rng.randrange(5)
        yield {"text": f"Honestly {subjects[j]} {verbs[rng.randrange(5)]} today, number {i}",
               "label": "NULL", "tweet_hashtags": tags[j]}


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    from tweeter.config import load_config
    from tweeter.data import prepare
    from tweeter.train import train

    root = tmp_path_factory.mktemp("e2e")
    tok_dir = root / "tok"
    make_tokenizer(tok_dir, [r["text"] for r in fake_rows()] + ["Topic: #x\nTweet: "])
    cfg = load_config("configs/scratch-tiny.yaml", [
        f"data.output_dir={root / 'data'}",
        "data.english_only=false",
        "data.val_fraction=0.1",
        f"model.tokenizer={tok_dir}",
        "model.scratch={hidden_size: 32, intermediate_size: 64, num_hidden_layers: 1, num_attention_heads: 2, num_key_value_heads: 2}",
        f"train.output_dir={root / 'out'}",
        "train.block_size=32",
        "train.max_steps=6",
        "train.per_device_train_batch_size=4",
        "train.eval_steps=3",
        "train.save_steps=3",
        "train.logging_steps=2",
        "train.num_proc=1",
    ])
    prepare(cfg, fake_rows())
    return cfg, train(cfg)


def test_train_saves_model(trained):
    _, final = trained
    for name in ("config.json", "model.safetensors", "tokenizer.json", "tweeter_config.json", "generation_config.json"):
        assert (final / name).exists(), name
    meta = json.loads((final / "tweeter_config.json").read_text())
    assert meta["metrics"]["train_steps"] == 6
    assert "eval_loss" in meta["metrics"]


def test_generate(trained):
    from tweeter.generate import Tweeter

    _, final = trained
    tw = Tweeter.load(final, device="cpu")
    out = tw.generate(topic="#cats", start="Honestly", n=2, max_new_tokens=10, seed=1)
    assert len(out) == 2 and all(t.startswith("Honestly") for t in out)
    assert len(tw.generate(n=1, max_new_tokens=5, temperature=0)) == 1


def test_evaluate(trained):
    from tweeter.evaluate import evaluate

    cfg, final = trained
    report = evaluate(str(final), cfg, topics=["#cats"], samples=2)
    assert report["perplexity"] > 1 and report["tokens"] > 0
    assert len(report["samples"]["#cats"]) == 2


def test_model_card(trained):
    from tweeter.push import render_model_card

    _, final = trained
    card = render_model_card(final, "someone/tweeter")
    assert card.startswith("---\nlicense: apache-2.0")
    assert "gk4u/x_dataset_3" in card and "someone/tweeter" in card and "Validation perplexity" in card
