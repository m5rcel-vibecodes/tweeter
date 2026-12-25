"""Command line entry point: `tweeter prepare | train | eval | generate | push`."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import load_config


def _add_config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("-c", "--config", default="configs/default.yaml", help="YAML config file")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="Override a config value, e.g. --set data.max_examples=50000 (repeatable)")


def _add_sampling_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", default="outputs/tweeter/final", help="Local folder or Hub repo id")
    p.add_argument("--topic", default=None, help='e.g. "#ai" or "football"')
    p.add_argument("--start", default="", help="Opening words of the tweet")
    p.add_argument("-n", "--num", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tweeter", description="Train and run the Tweeter tweet model.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="Download, clean and split the dataset")
    _add_config_args(p)

    p = sub.add_parser("train", help="Train the model on prepared data")
    _add_config_args(p)

    p = sub.add_parser("eval", help="Perplexity on validation data plus sample tweets")
    _add_config_args(p)
    p.add_argument("--model", default=None, help="Defaults to <train.output_dir>/final")
    p.add_argument("--topics", nargs="*", default=None)

    p = sub.add_parser("generate", help="Write tweets")
    _add_sampling_args(p)

    p = sub.add_parser("chat", help="Interactive prompt: type a topic, get tweets")
    _add_sampling_args(p)

    p = sub.add_parser("push", help="Upload a trained model to the Hugging Face Hub")
    p.add_argument("--model", default="outputs/tweeter/final")
    p.add_argument("--repo-id", required=True, help="e.g. your-username/tweeter")
    p.add_argument("--private", action="store_true")
    p.add_argument("--license", default="apache-2.0")
    p.add_argument("--token", default=None, help="Defaults to HF_TOKEN or your `hf auth login` token")
    p.add_argument("--extra-file", action="append", default=[], help="Extra file to upload, e.g. a .gguf")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "httpcore", "urllib3", "fsspec", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.command == "prepare":
        from .data import prepare

        print(json.dumps(prepare(load_config(args.config, args.overrides)), indent=2))
    elif args.command == "train":
        from .train import train

        print(f"Model saved to {train(load_config(args.config, args.overrides))}")
    elif args.command == "eval":
        from .evaluate import evaluate

        cfg = load_config(args.config, args.overrides)
        print(json.dumps(evaluate(args.model or f"{cfg.train.output_dir}/final", cfg, args.topics), indent=2, ensure_ascii=False))
    elif args.command in ("generate", "chat"):
        from .generate import Tweeter

        tw = Tweeter.load(args.model)
        opts = dict(n=args.num, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p, seed=args.seed)
        if args.command == "generate":
            for i, text in enumerate(tw.generate(topic=args.topic, start=args.start, **opts), 1):
                print(f"[{i}] {text}\n")
        else:
            print("Type a topic (e.g. #ai), optionally followed by ' | opening words'. Empty line quits.")
            while True:
                try:
                    line = input("topic> ").strip()
                except EOFError:
                    break
                if not line:
                    break
                topic, _, start = (part.strip() for part in line.partition("|"))
                for text in tw.generate(topic=topic or None, start=start, **opts):
                    print(f"  - {text}")
    elif args.command == "push":
        from .push import push

        print(push(args.model, args.repo_id, private=args.private, token=args.token, license=args.license, extra_files=args.extra_file))
    return 0


if __name__ == "__main__":
    sys.exit(main())
