# Tweeter: design plan

## Goal

A small language model that runs on your own machine and writes posts in the style of X (Twitter).
It is trained on [`gk4u/x_dataset_3`](https://huggingface.co/datasets/gk4u/x_dataset_3) and published on the Hugging Face Hub.

## 1. The data

`gk4u/x_dataset_3` is a Bittensor Subnet 13 dump of public X posts (MIT licence).

| Fact | Value (checked December 2026) |
|---|---|
| Size | 162 GB in 105 parquet files of about 1.5 GB (roughly 2.2M rows each, so on the order of 200M+ posts) |
| Columns | `text`, `label`, `tweet_hashtags`, `datetime`, `username_encoded`, `url_encoded` |
| Languages | Mixed: in a sample, about 60% of posts that passed the basic filters were English |
| `label` | Almost always `NULL`; otherwise a hashtag |
| Noise | Betting and "code" spam, ads, hashtag dumps, near-duplicate posts |

That has consequences for the design:

- **We never download all of it.** A small model learns the style of tweets from a few hundred thousand examples,
  and 162 GB will not fit on most laptops. `tweeter prepare` reads the parquet files directly from the Hub,
  pulling only the 3 columns it needs, a few thousand rows at a time (peak memory is about 400 MB).
- **We sample across the whole dataset.** Files and row groups are visited in a seeded random order, with at most
  `rows_per_group` rows (default 10,000) taken from each, so the sample spans many files and time periods.
- **We clean hard.** Links are removed, `@handles` become `@user` (privacy), HTML entities are unescaped, retweets,
  posts with fewer than 3 real words and posts with more than 5 hashtags are dropped, and near-duplicates are removed.
- **English by default.** The base model (SmolLM2) was trained mostly on English. With `data.english_only: false`
  you keep every language (pair it with a multilingual base model such as `Qwen/Qwen2.5-0.5B`).
- **Topics come for free.** The topic of each post is its label, or else its first hashtag. Training on
  `Topic: #ai\nTweet: ...` lets you ask for a tweet on a given subject later.

The cleaned data is written to `train.jsonl` and `val.jsonl` (about a 99/1 split, decided by a hash of the text, so
it is stable) plus `stats.json` with counts of what was dropped and why.

## 2. The model

Training a useful language model from nothing needs far more compute than a laptop has, so the default is to
**fine-tune a small pretrained model** that already knows English and teach it the tweet style:

| Config | Base model | Params | Hardware | Notes |
|---|---|---|---|---|
| `cpu-quick.yaml` | SmolLM2-135M | 135M | Any CPU, 30–60 min | 20k tweets, 300 steps. First run. |
| `default.yaml` | SmolLM2-135M | 135M | CPU (hours) or any GPU (minutes) | 200k tweets, 1 epoch |
| `gpu.yaml` | SmolLM2-360M | 360M | GPU, 16 GB | 2M tweets |
| `lora-1.7b.yaml` | SmolLM2-1.7B + LoRA | 1.7B | GPU, 24 GB | Best quality; adapter is merged at the end |
| `scratch-tiny.yaml` | new Llama-style model | ~9M + embeddings | CPU | Trained from scratch. Weakest, but entirely your own weights |

Why SmolLM2: Apache-2.0 licence, very small, strong for its size, a Llama architecture that `llama.cpp`/Ollama
convert without trouble, and a 49k-token tokenizer that handles emoji and hashtags well.

## 3. Training

- Every example is `prompt + tweet + <|endoftext|>`; examples are concatenated and cut into fixed blocks
  (`block_size`, default 256 tokens) so no compute is wasted on padding.
- Standard causal language-model loss, AdamW, cosine schedule with warmup, done by the Hugging Face `Trainer`
  (checkpoints, resuming, bf16/fp16 on GPU, evaluation on the validation set).
- At the end the model is saved with a `generation_config.json` holding good sampling defaults (temperature 0.9,
  top-p 0.95, repetition penalty 1.1), plus `tweeter_config.json` (prompt format, metrics) and `data_stats.json`.

## 4. Evaluation

`tweeter eval` reports validation loss and perplexity, sample tweets for a few topics, and distinct-1/2 (how varied
the samples are). Perplexity is comparable only between models that use the same tokenizer and the same validation data.

## 5. Running it locally

- Python: `tweeter generate --topic "#ai"` or `tweeter chat`, or plain `transformers.pipeline`.
- llama.cpp / Ollama / LM Studio: `scripts/export_gguf.sh` converts to GGUF; the `Modelfile` makes it an Ollama
  model where the prompt is the topic (`ollama run tweeter "#football"`).

## 6. Publishing

`tweeter push --repo-id <user>/tweeter` writes a model card (README.md with metadata, data statistics, metrics,
usage and limitations) and uploads the model folder. The GGUF file can be uploaded alongside it, and `space/`
holds a Gradio app for a free Hugging Face Space demo. See the README for the steps.

## 7. Risks and how they are handled

| Risk | Mitigation |
|---|---|
| Copying real people's posts or handles | `@handles` anonymised, links removed, deduplication; small model, one epoch |
| Toxic, false or spammy output | Spam filters; limitations stated in the model card; sampling defaults that avoid loops |
| Misuse (bots, impersonation) | Model card says plainly not to use it for inauthentic accounts or impersonation |
| Dataset too big for disk or RAM | Direct, column-pruned, sampled parquet streaming |
| Licence | Dataset MIT, SmolLM2 Apache-2.0, so the model is published as Apache-2.0 |
