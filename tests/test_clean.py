from tweeter.clean import (
    clean_text,
    content_words,
    dedup_key,
    is_retweet,
    keep_text,
    looks_english,
    normalize_topic,
    split_bucket,
)


def test_clean_removes_links_and_anonymizes_mentions():
    raw = "Big news from @OpenSource_Dev &amp; friends!   https://t.co/abc123 \r\n\r\n\r\nmore"
    assert clean_text(raw) == "Big news from @user & friends!\n\nmore"


def test_clean_url_placeholder_and_keep_mentions():
    assert clean_text("see www.example.com @bob", url_replacement="<url>", anonymize_mentions=False) == "see <url> @bob"


def test_email_is_not_a_mention():
    assert "@user" not in clean_text("mail me at me@example.org please")


def test_retweet_detection():
    assert is_retweet("RT @someone: hello")
    assert not is_retweet("ART is great @someone")


def test_content_words_ignore_tags():
    assert content_words("#btc @user <url> to the moon") == ["to", "the", "moon"]


def test_keep_text_filters():
    assert keep_text("This is a perfectly normal tweet about things")
    assert not keep_text("#a #b #c @user @user hello there")  # too few real words
    assert not keep_text("short")
    assert not keep_text("x" * 500 + " a b c")
    assert not keep_text("buy now cheap stuff #a #b #c #d #e #f")
    assert keep_text("buy now cheap stuff #a #b #c #d #e #f", max_hashtags=None)
    assert not keep_text("これは日本語のツイートです、とても良い天気", min_words=1, english_only=True)


def test_looks_english():
    assert looks_english("I think this is the best day")
    assert looks_english("I’m arguing Sweden, Denmark and Poland’s is. Which is factual lol")
    assert not looks_english("Hoy es un día muy bonito, más o menos")
    assert not looks_english("Aquí la interseccionalidad le atraviesa de pleno a Fina por mujer, lesbiana y pobre")
    assert not looks_english("Padahal sisa 4 pertandingan loh waktu yang tidak tepat minimal abisin dulu")
    assert not looks_english("Quand les écolos mènent la France à la catastrophe économique")


def test_dedup_key_is_loose():
    assert dedup_key("Hello, World!!") == dedup_key("hello world")
    assert dedup_key("hello world") != dedup_key("hello there")


def test_normalize_topic():
    assert normalize_topic("NULL", ["Bitcoin", "eth"]) == "#bitcoin"
    assert normalize_topic("#AI") == "#ai"
    assert normalize_topic(None, None) is None
    assert normalize_topic("null", []) is None
    assert normalize_topic(None, "crypto") == "#crypto"


def test_split_bucket_deterministic():
    texts = [f"tweet number {i}" for i in range(5000)]
    buckets = [split_bucket(t, 0.1) for t in texts]
    assert buckets == [split_bucket(t, 0.1) for t in texts]
    assert 300 < buckets.count("val") < 700


def test_toxic_and_directed():
    from tweeter.clean import is_directed_reply, is_toxic

    assert is_toxic("Fuck you, you're an idiot")
    assert not is_toxic("Football season is finally back, let's go")
    assert is_directed_reply("You're not a Christian.") and is_directed_reply("@user lol same")
    assert not is_directed_reply("Young people love this") and not is_directed_reply("Yours truly is tired")
