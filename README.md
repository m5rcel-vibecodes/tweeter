# Tweeter

A small AI model that runs on your own computer and writes posts in the style of X (Twitter).
It is trained on [`gk4u/x_dataset_3`](https://huggingface.co/datasets/gk4u/x_dataset_3), a 162 GB collection of public X posts.

```text
$ tweeter generate --topic "#nfl" -n 2
[1] ...
[2] ...
```

- **Data pipeline**: streams just the columns it needs from the Hub, samples across the whole dataset, cleans,
  filters spam, anonymises `@handles`, removes duplicates.
- **Training**: fine-tunes [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) (135M, 360M or 1.7B with
  LoRA), or trains a tiny model from scratch. Works on CPU, NVIDIA GPU or Apple Silicon.
- **Topic control**: ask for a tweet about `#ai`, `#bitcoin`, `football`... and optionally its first words.
- **Runs locally**: Python CLI, `transformers` pipeline, or GGUF for llama.cpp / Ollama / LM Studio.
- **Publishing**: one command uploads the model with a generated model card; a ready-made Gradio Space is included.

The reasoning behind each choice is in [PLAN.md](PLAN.md).

## 1. Install

Python 3.10 or newer.

```bash
git clone https://github.com/m5rcel-vibecodes/tweeter
cd tweeter
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e .                 # add [lora] for LoRA, [demo] for the Gradio app, [dev] for tests
```

If you have an NVIDIA GPU, install the CUDA build of PyTorch first (see https://pytorch.org/get-started/locally/).

## 2. Prepare the data

```bash
tweeter prepare -c configs/cpu-quick.yaml      # 20k tweets, about a minute
# or
tweeter prepare -c configs/default.yaml        # 200k tweets
```

This writes `data/<name>/train.jsonl`, `val.jsonl` and `stats.json`. Nothing close to the full 162 GB is downloaded.

## 3. Train

```bash
tweeter train -c configs/cpu-quick.yaml
```

| Config | What | Rough time |
|---|---|---|
| `cpu-quick.yaml` | SmolLM2-135M, 20k tweets, 300 steps | ~30 min on a 4-core CPU |
| `default.yaml` | SmolLM2-135M, 200k tweets, 1 epoch (~880 steps) | ~5–6 h on a 4-core CPU, ~10–20 min on a GPU |
| `gpu.yaml` | SmolLM2-360M, 2M tweets | ~1–2 h on a 16 GB GPU |
| `lora-1.7b.yaml` | SmolLM2-1.7B with LoRA, 1M tweets | a few hours on a 24 GB GPU |
| `scratch-tiny.yaml` | brand-new small model, 300k tweets, 3 epochs | ~1–2 h on CPU |

The finished model is saved in `outputs/<name>/final/`. Training can be stopped and resumed:
`--set train.resume_from_checkpoint=true`.

Any setting can be changed from the command line without editing a file:

```bash
tweeter prepare -c configs/default.yaml --set data.max_examples=500000 --set data.english_only=false
tweeter train   -c configs/default.yaml --set train.max_steps=2000 --set train.learning_rate=1e-4
```

All options, with comments, are in [`tweeter/config.py`](tweeter/config.py).

> No free GPU at home? Upload the repo to a [Google Colab](https://colab.research.google.com) or
> [Kaggle](https://www.kaggle.com/code) notebook with a T4 GPU and run the same three commands there.

## 4. Use it

```bash
tweeter generate --model outputs/tweeter-quick/final --topic "#ai" -n 5
tweeter generate --model outputs/tweeter-quick/final --topic football --start "Last night's game"
tweeter chat     --model outputs/tweeter-quick/final            # type: #crypto | gm everyone
tweeter eval     -c configs/cpu-quick.yaml                       # perplexity + samples
```

From Python:

```python
from tweeter.generate import Tweeter

tw = Tweeter.load("outputs/tweeter-quick/final")     # or "your-username/tweeter" once it is on the Hub
print(tw.generate(topic="#music", n=3))
```

The prompt format is `Topic: #music\nTweet: ` (or just `Tweet: ` with no topic), so any tool that can run a
`transformers` model can use it.

### With Ollama, llama.cpp or LM Studio

```bash
scripts/export_gguf.sh outputs/tweeter/final q8_0     # writes outputs/tweeter/final/tweeter-q8_0.gguf
ollama create tweeter -f Modelfile                    # edit FROM in Modelfile if you used another folder
ollama run tweeter "#ai"
```

## 5. Put it on Hugging Face

### a) Create an account and a token

1. Sign up at https://huggingface.co/join.
2. Go to https://huggingface.co/settings/tokens, choose **Create new token**, type **Write**, and copy it.
3. Log in on your computer (the token is saved locally and never goes into this repo):

   ```bash
   hf auth login          # older versions of huggingface_hub: huggingface-cli login
   ```

### b) Upload the model

```bash
tweeter push --model outputs/tweeter/final --repo-id YOUR_USERNAME/tweeter
# options: --private, --extra-file outputs/tweeter/final/tweeter-q8_0.gguf
```

This writes a model card (`README.md` with licence, dataset, base model, training statistics, metrics, usage and
limitations) into the model folder, creates the repo `https://huggingface.co/YOUR_USERNAME/tweeter` and uploads:

```text
config.json  generation_config.json  model.safetensors  tokenizer.json  tokenizer_config.json
special_tokens_map.json  tweeter_config.json  data_stats.json  README.md  (+ tweeter-q8_0.gguf)
```

Anyone can then use it with:

```python
from transformers import pipeline
gen = pipeline("text-generation", model="YOUR_USERNAME/tweeter")
print(gen("Topic: #ai\nTweet: ", max_new_tokens=60)[0]["generated_text"])
```

If you upload the `.gguf` file, the model page also offers **Use this model → Ollama / LM Studio / llama.cpp**,
and people can run `ollama run hf.co/YOUR_USERNAME/tweeter`.

Prefer doing it without the CLI? `hf upload YOUR_USERNAME/tweeter outputs/tweeter/final .` uploads the folder, or
create the repo on the website (**New → Model**) and drag the files into **Files → Add file → Upload files**.
Run `tweeter push` once anyway, or copy its generated `README.md`, so the page has a model card.

### c) Optional: a live demo (Hugging Face Space)

1. https://huggingface.co/new-space, SDK **Gradio**, hardware **CPU basic** (free).
2. Upload the three files from [`space/`](space/) (`app.py`, `requirements.txt`, `README.md`).
3. In the Space's **Settings → Variables**, add `TWEETER_MODEL` = `YOUR_USERNAME/tweeter`.

Or from the command line, then add the variable as in step 3:

```bash
hf repos create YOUR_USERNAME/tweeter-demo --repo-type space --space-sdk gradio
hf upload YOUR_USERNAME/tweeter-demo space . --repo-type space
```

## Project layout

```text
configs/            ready-made training recipes (YAML)
tweeter/
  clean.py          text cleaning, spam/language filters, dedup keys, topic extraction
  data.py           streaming reader for the Hub parquet files, `prepare`, prompt format
  train.py          tokenising and packing, model setup (fine-tune, scratch or LoRA), Trainer
  generate.py       `Tweeter` class: load a local or Hub model and write tweets
  evaluate.py       perplexity, diversity and samples
  push.py           model card and upload to the Hub
  cli.py            the `tweeter` command
scripts/export_gguf.sh   GGUF conversion for llama.cpp / Ollama
Modelfile           Ollama recipe
space/              Gradio demo for a Hugging Face Space
tests/              unit tests plus an offline end-to-end run on a tiny model
```

Run the tests with `pip install -e .[dev] && pytest`.

## Responsible use

The model imitates public social-media posts, so it can produce false, offensive or spammy text. Don't present
its output as fact or as a real person's words, and don't use it for bots, impersonation or spam.
The dataset is MIT-licensed and SmolLM2 is Apache-2.0; models trained with these configs are published as Apache-2.0.
