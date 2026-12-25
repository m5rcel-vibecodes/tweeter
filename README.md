# Tweeter

A small AI model you can chat with that talks like X (Twitter). It runs on your own computer.

Tweeter is [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) fine-tuned on
public posts from [`gk4u/x_dataset_3`](https://huggingface.co/datasets/gk4u/x_dataset_3), turned into conversations.
The `tweeter` command downloads the model from the Tweeter website and opens a chat.

[![Tweeter CLI demo: downloading the model from the website and chatting](docs/demo.png)](docs/demo.mp4)

*Live demo ([docs/demo.mp4](docs/demo.mp4)): the CLI reads the website's model list, downloads the model and chats. Real outputs, unedited; silent pauses over 1.5 s shortened.*

```text
$ tweeter
╭────────────────────────────────────────────────────╮
│ Tweeter · tweeter-chat-360m 0.1.0                  │
│ Chat away. /tweet <topic> · /reset · /help · /exit │
╰────────────────────────────────────────────────────╯
you › hi! who are you?
tweeter › I'm Tweeter, a small AI trained on public posts from X. Ask me for a tweet about anything.
you › /tweet #football
tweeter › The only way to win is to lose with grace.
#Football
```

The published model, `tweeter-chat-360m` 0.1.0, is on Hugging Face at [m5ruk/tweeter](https://huggingface.co/m5ruk/tweeter)
(validation perplexity 14.3 after 300 steps on CPU). It writes convincing single tweets and handles everyday chat.
Like any 360M model it invents facts, and "another one" follow-ups often drift off topic. Training longer with
`configs/chat-gpu.yaml` improves both.

What's in this repo:

| Part | Where |
|---|---|
| `tweeter` CLI: chat, tweets, model download | [`tweeter/cli.py`](tweeter/cli.py), [`tweeter/hub.py`](tweeter/hub.py) |
| Landing website, plus the `manifest.json` the CLI downloads models from | [`site/`](site/) |
| Data pipeline: stream, clean and deduplicate the 162 GB dataset | [`tweeter/data.py`](tweeter/data.py), [`tweeter/clean.py`](tweeter/clean.py) |
| Chat training data and training | [`tweeter/chat.py`](tweeter/chat.py), [`tweeter/train.py`](tweeter/train.py), [`configs/`](configs/) |
| Hugging Face upload with a generated model card, plus a Space demo | [`tweeter/push.py`](tweeter/push.py), [`space/`](space/) |
| GGUF export for Ollama / LM Studio / llama.cpp | [`scripts/export_gguf.sh`](scripts/export_gguf.sh), [`Modelfile`](Modelfile) |
| Demo video recorder | [`scripts/demo/`](scripts/demo/) |

Why it is built this way is explained in [PLAN.md](PLAN.md).

---

## 1. Use Tweeter

```bash
pip install "git+https://github.com/m5rcel-vibecodes/tweeter"
tweeter
```

The first run downloads the model (about 720 MB) from the Tweeter website, checks every file's SHA-256 and
caches it in `~/.cache/tweeter`. After that it starts in a few seconds and works offline. You need Python 3.10+;
a CPU is enough.

| Command | What it does |
|---|---|
| `tweeter` / `tweeter chat` | Interactive chat with streamed replies |
| `tweeter ask "what's trending?"` | One message, one reply (good for scripts) |
| `tweeter generate --topic "#ai" -n 3` | Write tweets; `--start "Last night"` sets the first words |
| `tweeter download [name]` | Download a model without chatting |
| `tweeter models` | Models on the website and on this computer |
| `tweeter remove <name>` | Delete a downloaded model |

Inside the chat: `/tweet #football` writes a tweet, `/temp 0.6` makes replies calmer (higher is wilder),
`/reset` starts over, `/exit` or Ctrl-D quits.

Options for chat, ask and generate: `--model` takes a model name from the website, a local folder, or
`hf:<user>/<repo>` for the Hugging Face Hub. `--site` (or the `TWEETER_SITE` variable) points at another Tweeter website.
`--temperature`, `--top-p` and `--max-new-tokens` control sampling.

From Python:

```python
from tweeter.generate import Tweeter
from tweeter.hub import resolve_model

tw = Tweeter.load(resolve_model(None))            # downloads the default model from the website
print(tw.chat([{"role": "user", "content": "hot take on pineapple pizza?"}]))
print(tw.generate(topic="#music", n=2))
```

## 2. The website

[`site/`](site/) is a static landing page (`index.html`) with a `manifest.json` that lists the published models:

```json
{
  "default": "tweeter-chat-360m",
  "models": {
    "tweeter-chat-360m": {
      "version": "0.1.0",
      "files": [{"name": "model.safetensors", "url": "https://huggingface.co/m5ruk/tweeter/resolve/<commit>/model.safetensors",
                 "size": 723674912, "sha256": "..."}]
    }
  }
}
```

The CLI reads `<site>/manifest.json`, downloads the files of the chosen model and verifies their checksums. The
published model files live in the Hugging Face repo [m5ruk/tweeter](https://huggingface.co/m5ruk/tweeter), pinned
to a commit. File URLs can point anywhere (Hugging Face, GitHub Releases, or paths relative to the site). The page's
model table is built from the same file.

**Put the site online (one time):** in the GitHub repo go to **Settings → Pages → Build and deployment → Source:
GitHub Actions**. After that, the [`Deploy website`](.github/workflows/pages.yml) workflow publishes `site/` to
`https://m5rcel-vibecodes.github.io/tweeter/` on every push to `main` that touches `site/`. That address is the
CLI's default (`DEFAULT_SITE` in [`tweeter/hub.py`](tweeter/hub.py)). Until the site is live, the CLI falls back to
reading `site/manifest.json` from the `main` branch on GitHub.

To try the site locally: `python -m http.server -d site 8000`, then `TWEETER_SITE=http://localhost:8000/ tweeter`.

## 3. Train your own Tweeter

```bash
git clone https://github.com/m5rcel-vibecodes/tweeter && cd tweeter
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"                                  # NVIDIA GPU: install the CUDA build of torch first

tweeter prepare -c configs/chat.yaml                     # stream, clean and split the data (~1 min)
tweeter train   -c configs/chat.yaml                     # fine-tune; saves outputs/tweeter-chat/final
tweeter chat    --model outputs/tweeter-chat/final       # talk to your model
tweeter eval    -c configs/chat.yaml --model outputs/tweeter-chat/final
```

| Config | Model | Data | Rough time |
|---|---|---|---|
| `chat.yaml` | **chat**, SmolLM2-360M-Instruct | 20k tweets + 3k chats, 300 steps | ~1.5 h on a 4-core CPU |
| `chat-gpu.yaml` | **chat**, SmolLM2-360M-Instruct | 200k tweets + 20k chats, 1 epoch | ~1 h on a T4, less on newer GPUs |
| `cpu-quick.yaml` | tweet completion, SmolLM2-135M | 20k tweets, 300 steps | ~30 min on CPU |
| `default.yaml` | tweet completion, SmolLM2-135M | 200k tweets, 1 epoch | ~5 h CPU, ~15 min GPU |
| `gpu.yaml` | tweet completion, SmolLM2-360M | 2M tweets | ~1–2 h on a 16 GB GPU |
| `lora-1.7b.yaml` | tweet completion, SmolLM2-1.7B + LoRA | 1M tweets | a few hours on a 24 GB GPU |
| `scratch-tiny.yaml` | brand-new small model | 300k tweets, 3 epochs | ~1–2 h on CPU |

Chat models are trained on conversations built from real tweets ("Write a tweet about #ai" → a tweet with that
hashtag; "Another one" → the next tweet). They also see short everyday chats from
[everyday-conversations](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k) and
[smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk), and a few "who are you?" answers.
Only the assistant's replies count toward the loss. Completion models just learn `Topic: #ai\nTweet: <tweet>`.

Any setting can be changed without editing files, for example
`--set data.max_examples=100000 --set train.learning_rate=5e-5 --set data.english_only=false`.
All options are documented in [`tweeter/config.py`](tweeter/config.py).

> No GPU? A free [Google Colab](https://colab.research.google.com) or [Kaggle](https://www.kaggle.com/code) notebook
> with a T4 runs `configs/chat-gpu.yaml`: clone the repo there and run the same commands.

## 4. Publish a new model version on the website

```bash
# 1. Upload the model (and its model card) to Hugging Face
tweeter push --model outputs/tweeter-chat/final --repo-id m5ruk/tweeter

# 2. Add it to the website's manifest, pinned to that Hugging Face commit, with checksums
tweeter release --model outputs/tweeter-chat/final --name tweeter-chat-360m --version 0.2.0 --default --hf-repo m5ruk/tweeter

# 3. Commit and push site/manifest.json to main: the website updates, and `tweeter` downloads the new version
```

You can host the files elsewhere: for a GitHub release, run `gh release create v0.2.0 outputs/tweeter-chat/final/*`,
then `tweeter release ... --base-url https://github.com/m5rcel-vibecodes/tweeter/releases/download/v0.2.0/`.

## 5. Put it on Hugging Face

1. Create an account at https://huggingface.co/join and a **Write** token at https://huggingface.co/settings/tokens.
2. Log in on your computer. The token is stored locally, never in this repo:

   ```bash
   hf auth login
   ```

3. Upload the model with a generated model card (licence, dataset, base model, data statistics, metrics, usage, limitations):

   ```bash
   tweeter push --model outputs/tweeter-chat/final --repo-id YOUR_USERNAME/tweeter
   # --private to keep it private, --extra-file path/to/tweeter-q8_0.gguf to add a GGUF build
   ```

   This creates `https://huggingface.co/YOUR_USERNAME/tweeter`. People can then use it in several ways:

   ```bash
   tweeter --model hf:YOUR_USERNAME/tweeter
   ```

   ```python
   from transformers import pipeline
   chat = pipeline("text-generation", model="YOUR_USERNAME/tweeter")
   print(chat([{"role": "user", "content": "write a tweet about #ai"}], max_new_tokens=80)[0]["generated_text"][-1])
   ```

   Then run `tweeter release --hf-repo YOUR_USERNAME/tweeter ...` (section 4) so the website and CLI download it.

4. Optional live demo: create a Space at https://huggingface.co/new-space (SDK **Gradio**, free CPU), upload the
   files in [`space/`](space/), and set the Space variable `TWEETER_MODEL=YOUR_USERNAME/tweeter`. From the terminal:

   ```bash
   hf repos create YOUR_USERNAME/tweeter-demo --repo-type space --space-sdk gradio
   hf upload YOUR_USERNAME/tweeter-demo space . --repo-type space
   ```

No CLI? On the website, **New → Model**, then **Files → Add file → Upload files**, and drag in the model folder,
including the `README.md` that `tweeter push` writes.

## 6. Ollama, LM Studio, llama.cpp

```bash
scripts/export_gguf.sh outputs/tweeter-chat/final q8_0      # writes tweeter-q8_0.gguf (~390 MB)
ollama create tweeter -f Modelfile
ollama run tweeter "write a tweet about #coffee"
```

If you upload the `.gguf` to your Hugging Face repo, others can run `ollama run hf.co/YOUR_USERNAME/tweeter`.

## 7. Record the demo video

```bash
python -m http.server -d site 8000 &                       # or use the live website
python scripts/demo/record.py demo.cast --site http://localhost:8000/
npm install @xterm/xterm@5 playwright && node scripts/demo/render.cjs demo.cast docs/demo.mp4
```

## Development

`pip install -e ".[dev]" && pytest` runs unit tests and offline end-to-end runs (prepare → train a tiny model →
chat → download from a local website). GitHub Actions runs them on every push.

## Responsible use

Tweeter imitates public social-media posts, so it can produce false, offensive or spammy text, and it invents things.
Don't present its output as fact or as a real person's words, and don't use it for bots, spam or impersonation.
The dataset is MIT-licensed and SmolLM2 is Apache-2.0; Tweeter models are released under Apache-2.0.
Tweeter is an independent project, not affiliated with X Corp.
