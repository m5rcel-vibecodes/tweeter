import random

import pytest

from tweeter.chat import build_conversations, keep_general_chat, trim_turns, tweet_conversation

CHATML = (
    "{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}"
    "{{ '<|im_start|>system\\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\\n' }}{% endif %}"
    "{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n'}}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)


def chat_tokenizer(path, texts):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=500, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(texts, trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", bos_token="<|im_start|>", pad_token="<|im_end|>")
    fast.chat_template = CHATML
    fast.save_pretrained(path)
    return fast


def test_tweet_conversation_shapes():
    rng = random.Random(0)
    tweets = [{"text": "Bitcoin is pumping again, wild week", "topic": "#bitcoin"}, {"text": "gm everyone have a great day", "topic": None}]
    msgs = tweet_conversation(tweets, rng, "SYS")
    assert msgs[0] == {"role": "system", "content": "SYS"}
    assert [m["role"] for m in msgs[1:]] == ["user", "assistant", "user", "assistant"]
    assert msgs[2]["content"] == tweets[0]["text"] and msgs[4]["content"] == tweets[1]["text"]


def test_build_conversations_mix():
    tweets = [{"text": f"tweet number {i} is here", "topic": "#x" if i % 2 else None} for i in range(50)]
    general = [[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]]
    convos = list(build_conversations(tweets, general, "SYS", seed=1, identity_copies=1))
    assert all(c["messages"][0]["content"] == "SYS" for c in convos)
    assert any(c["messages"][1]["content"] == "Hi" for c in convos)
    assert any(c["messages"][1]["content"] == "Who are you?" for c in convos)
    assistant_tweets = [m["content"] for c in convos for m in c["messages"] if m["role"] == "assistant" and m["content"].startswith("tweet")]
    assert sorted(assistant_tweets) == sorted(t["text"] for t in tweets)


def test_follow_ups_stay_on_topic():
    tweets = [{"text": f"cats tweet {i} here", "topic": "#cats"} for i in range(30)] + \
             [{"text": f"golf tweet {i} here", "topic": "#golf"} for i in range(30)]
    convos = list(build_conversations(tweets, [], "SYS", seed=2, multi_turn_fraction=1.0, identity_copies=0))
    for c in convos:
        replies = [m["content"].split()[0] for m in c["messages"] if m["role"] == "assistant"]
        assert len(set(replies)) == 1


def test_trim_and_keep():
    turns = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]
    assert trim_turns(turns, 8) == turns[:2]
    assert keep_general_chat(turns[:2], 8, 100)
    assert not keep_general_chat([{"role": "user", "content": "a"}, {"role": "assistant", "content": "x" * 200}], 8, 100)
    assert not keep_general_chat([{"role": "user", "content": "a"}, {"role": "assistant", "content": "I am SmolLM"}], 8, 100)


def test_tokenize_conversation_masks_prompt(tmp_path):
    pytest.importorskip("transformers")
    from tweeter.chat import tokenize_conversation

    tok = chat_tokenizer(tmp_path, ["hello there friend", "write a tweet about cats", "cats are great"])
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "write a tweet"},
            {"role": "assistant", "content": "cats are great"}, {"role": "user", "content": "more"},
            {"role": "assistant", "content": "hello friend"}]
    enc = tokenize_conversation(msgs, tok)
    assert len(enc["input_ids"]) == len(enc["labels"])
    learned = tok.decode([t for t, l in zip(enc["input_ids"], enc["labels"]) if l != -100])
    assert "cats are great" in learned and "hello friend" in learned
    assert "write a tweet" not in learned and "more" not in learned and "S" not in learned.replace("<|im_end|>", "")


def test_chat_end_to_end(tmp_path):
    pytest.importorskip("torch")
    from tweeter.config import load_config
    from tweeter.data import prepare
    from tweeter.generate import Tweeter
    from tweeter.train import train

    rows = [{"text": f"Honestly my cat is the best roommate ever, day {i}", "label": "NULL", "tweet_hashtags": ["#cats"]} for i in range(200)]
    tok_dir = tmp_path / "tok"
    chat_tokenizer(tok_dir, [r["text"] for r in rows] + ["Write a tweet about #cats. You are Tweeter"])
    cfg = load_config(None, [
        f"data.output_dir={tmp_path / 'data'}", "data.val_fraction=0.1",
        f"model.tokenizer={tok_dir}", "model.from_scratch=true",
        "model.scratch={hidden_size: 32, intermediate_size: 64, num_hidden_layers: 1, num_attention_heads: 2, num_key_value_heads: 2}",
        "chat.enabled=true", "chat.general_sources=[]", "chat.identity_copies=1",
        f"train.output_dir={tmp_path / 'out'}", "train.block_size=64", "train.max_steps=4",
        "train.per_device_train_batch_size=4", "train.eval_steps=2", "train.save_steps=4", "train.num_proc=1",
        "train.save_dtype=bfloat16",
    ])
    prepare(cfg, rows)
    final = train(cfg)
    tw = Tweeter.load(final, device="cpu")
    assert tw.is_chat and "Tweeter" in tw.system_prompt
    assert "Tweeter" in tw.tokenizer.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False)
    streamed = []
    reply = tw.chat([{"role": "user", "content": "hi"}], on_token=streamed.append, max_new_tokens=8)
    assert reply == "".join(streamed).strip()
    assert len(tw.generate(topic="cats", n=2, max_new_tokens=6)) == 2

    from tweeter.push import render_model_card

    card = render_model_card(final, "someone/tweeter")
    assert "tweeter --model hf:someone/tweeter" in card and '"role": "user"' in card
