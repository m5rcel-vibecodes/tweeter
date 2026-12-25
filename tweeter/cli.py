"""The `tweeter` command.

    tweeter                      chat with the default model (downloads it from the website first)
    tweeter chat | ask | generate
    tweeter download | models | remove
    tweeter prepare | train | eval | push | release
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

from .config import load_config

COMMANDS = {"chat", "ask", "generate", "download", "models", "remove", "prepare", "train", "eval", "push", "release"}


class Style:
    def __init__(self, enabled: bool):
        self.enabled = enabled

    def __call__(self, text: str, code: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text


def _width(text: str) -> int:
    """Columns a string takes in a terminal (emoji and CJK are two wide)."""
    import unicodedata

    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 0 if unicodedata.combining(c) else 1 for c in text)


def _style() -> Style:
    enabled = (sys.stdout.isatty() or os.environ.get("FORCE_COLOR")) and not os.environ.get("NO_COLOR")
    return Style(bool(enabled))


def _add_config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("-c", "--config", default="configs/default.yaml", help="YAML config file")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="Override a config value, e.g. --set data.max_examples=50000 (repeatable)")


def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("-m", "--model", default=None,
                   help="Local folder, model name from the website, or hf:<user/repo>. Default: the website's default model")
    p.add_argument("--site", default=None, help="Tweeter website to download models from (or set TWEETER_SITE)")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--max-new-tokens", type=int, default=None)


def _load(args):
    from .generate import Tweeter
    from .hub import resolve_model

    path = resolve_model(args.model, args.site)
    return Tweeter.load(path), path


def _model_label(tw, path: str) -> str:
    from pathlib import Path

    p = Path(path)
    if (p / ".complete").exists():
        info = json.loads((p / ".complete").read_text())
        return f"{info['name']} {info['version']}"
    return p.name if p.exists() else path


def run_chat(args) -> None:
    s = _style()
    t0 = time.time()
    print(s("Loading Tweeter…", "2"), file=sys.stderr)
    tw, path = _load(args)
    title = f"Tweeter · {_model_label(tw, path)}"
    hint = "Chat away. /tweet <topic> · /reset · /help · /exit"
    width = max(_width(title), _width(hint)) + 2

    def row(text: str, code: str = "") -> str:
        body = s(text, code) if code else text
        return s("│", "36") + " " + body + " " * (width - 1 - _width(text)) + s("│", "36")

    print(s("╭" + "─" * width + "╮", "36"))
    print(row(title, "1"))
    print(row(hint, "2"))
    print(s("╰" + "─" * width + "╯", "36"))
    print(s(f"(loaded in {time.time() - t0:.1f}s)", "2"))

    history: list[dict[str, str]] = []
    opts = dict(temperature=args.temperature, top_p=args.top_p, max_new_tokens=args.max_new_tokens)
    while True:
        try:
            line = input(s("you › ", "1;32")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/exit", "/quit", "/q"):
            break
        if line == "/help":
            print("  /tweet [topic]   write a tweet, e.g. /tweet #football\n"
                  "  /reset           forget the conversation\n"
                  "  /temp <value>    creativity, 0.1 (safe) to 1.5 (wild); now "
                  f"{opts['temperature'] or tw.defaults.get('temperature', 0.9)}\n"
                  "  /exit            quit (or Ctrl-D)")
            continue
        if line == "/reset":
            history.clear()
            print(s("  (conversation cleared)", "2"))
            continue
        if line.startswith("/temp"):
            try:
                opts["temperature"] = float(line.split()[1])
                print(s(f"  (temperature {opts['temperature']})", "2"))
            except (IndexError, ValueError):
                print("  usage: /temp 0.8")
            continue
        if line.startswith("/tweet"):
            topic = line[len("/tweet"):].strip() or None
            print(s("tweeter › ", "1;36") + tw.generate(topic=topic, **opts)[0])
            continue

        history.append({"role": "user", "content": line})
        print(s("tweeter › ", "1;36"), end="", flush=True)
        reply = tw.chat(history[-9:], on_token=lambda piece: print(piece, end="", flush=True), **opts)
        print()
        history.append({"role": "assistant", "content": reply})


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or (argv[0] not in COMMANDS and argv[0] not in ("-h", "--help", "--version")):
        argv = ["chat", *argv]  # `tweeter` alone, or `tweeter --model x`, starts a chat

    parser = argparse.ArgumentParser(prog="tweeter", description="Tweeter: a small AI that talks like X. Run `tweeter` to chat.")
    parser.add_argument("--version", action="version", version=f"tweeter {__import__('tweeter').__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("chat", help="Chat with Tweeter (default command)")
    _add_model_args(p)

    p = sub.add_parser("ask", help="Send one message and print the reply")
    _add_model_args(p)
    p.add_argument("message", nargs="+")

    p = sub.add_parser("generate", help="Write tweets")
    _add_model_args(p)
    p.add_argument("--topic", default=None, help='e.g. "#ai" or "football"')
    p.add_argument("--start", default="", help="Opening words of the tweet")
    p.add_argument("-n", "--num", type=int, default=3)
    p.add_argument("--seed", type=int, default=None)

    p = sub.add_parser("download", help="Download a model from the Tweeter website")
    p.add_argument("name", nargs="?", default=None, help="Model name (default: the website's default)")
    p.add_argument("--site", default=None)
    p.add_argument("--force", action="store_true", help="Download again even if cached")

    p = sub.add_parser("models", help="List models on the website and on this computer")
    p.add_argument("--site", default=None)

    p = sub.add_parser("remove", help="Delete a downloaded model")
    p.add_argument("name")

    p = sub.add_parser("prepare", help="Download, clean and split the training data")
    _add_config_args(p)

    p = sub.add_parser("train", help="Train a model on prepared data")
    _add_config_args(p)

    p = sub.add_parser("eval", help="Perplexity on validation data plus sample tweets")
    _add_config_args(p)
    p.add_argument("--model", default=None, help="Defaults to <train.output_dir>/final")
    p.add_argument("--topics", nargs="*", default=None)

    p = sub.add_parser("push", help="Upload a trained model to the Hugging Face Hub")
    p.add_argument("--model", default="outputs/tweeter-chat/final")
    p.add_argument("--repo-id", required=True, help="e.g. your-username/tweeter")
    p.add_argument("--private", action="store_true")
    p.add_argument("--license", default="apache-2.0")
    p.add_argument("--token", default=None, help="Defaults to HF_TOKEN or your `hf auth login` token")
    p.add_argument("--extra-file", action="append", default=[], help="Extra file to upload, e.g. a .gguf")

    p = sub.add_parser("release", help="Add a trained model to the website's manifest.json")
    p.add_argument("--model", default="outputs/tweeter-chat/final")
    p.add_argument("--name", default="tweeter-chat-360m")
    p.add_argument("--version", required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf-repo", help="Hugging Face repo the files were pushed to (pins its latest commit), e.g. m5ruk/tweeter")
    src.add_argument("--base-url", help="Any URL the files are served from, e.g. a GitHub release download URL")
    p.add_argument("--description", default="")
    p.add_argument("--manifest", default="site/manifest.json")
    p.add_argument("--default", action="store_true", help="Make it the default model")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.command in ("prepare", "train", "eval", "push") else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "httpcore", "urllib3", "fsspec", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if args.command in ("chat", "ask", "generate"):
        os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import warnings

        warnings.filterwarnings("ignore")
        from transformers.utils import logging as hf_logging

        hf_logging.disable_progress_bar()

    if args.command == "chat":
        run_chat(args)
    elif args.command == "ask":
        tw, _ = _load(args)
        reply = tw.chat([{"role": "user", "content": " ".join(args.message)}], on_token=lambda x: print(x, end="", flush=True),
                        temperature=args.temperature, top_p=args.top_p, max_new_tokens=args.max_new_tokens)
        print() if reply else None
    elif args.command == "generate":
        tw, _ = _load(args)
        texts = tw.generate(topic=args.topic, start=args.start, n=args.num, max_new_tokens=args.max_new_tokens,
                            temperature=args.temperature, top_p=args.top_p, seed=args.seed)
        for i, text in enumerate(texts, 1):
            print(f"[{i}] {text}\n")
    elif args.command == "download":
        from .hub import download_model

        print(f"Model ready in {download_model(args.name, args.site, force=args.force)}")
    elif args.command == "models":
        from .hub import fetch_manifest, installed_models

        try:
            manifest, base = fetch_manifest(args.site)
            print(f"On the website ({base}):")
            for name, entry in manifest.get("models", {}).items():
                size = sum(f.get("size", 0) for f in entry.get("files", [])) / 1e6
                star = " (default)" if name == manifest.get("default") else ""
                print(f"  {name:<24} {entry.get('version', ''):<8} {size:>6.0f} MB  {entry.get('description', '')}{star}")
        except ConnectionError as e:
            print(e)
        local = installed_models()
        print("Downloaded:" if local else "Downloaded: none yet (run `tweeter download`)")
        for name, version, path in local:
            print(f"  {name:<24} {version:<8} {path}")
    elif args.command == "remove":
        from .hub import remove_model

        print("Removed." if remove_model(args.name) else f"{args.name} is not downloaded.")
    elif args.command == "prepare":
        from .data import prepare

        print(json.dumps(prepare(load_config(args.config, args.overrides)), indent=2))
    elif args.command == "train":
        from .train import train

        print(f"Model saved to {train(load_config(args.config, args.overrides))}")
    elif args.command == "eval":
        from .evaluate import evaluate

        cfg = load_config(args.config, args.overrides)
        print(json.dumps(evaluate(args.model or f"{cfg.train.output_dir}/final", cfg, args.topics), indent=2, ensure_ascii=False))
    elif args.command == "push":
        from .push import push

        print(push(args.model, args.repo_id, private=args.private, token=args.token, license=args.license, extra_files=args.extra_file))
    elif args.command == "release":
        from pathlib import Path

        from .hub import build_manifest_entry

        path = Path(args.manifest)
        manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"name": "Tweeter", "models": {}}
        if args.hf_repo:
            from huggingface_hub import HfApi

            sha = HfApi().model_info(args.hf_repo).sha
            base = f"https://huggingface.co/{args.hf_repo}/resolve/{sha}/"
        else:
            base = args.base_url if args.base_url.endswith("/") else args.base_url + "/"
        manifest.setdefault("models", {})[args.name] = build_manifest_entry(Path(args.model), base, args.version, args.description)
        if args.default or "default" not in manifest:
            manifest["default"] = args.name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Updated {path}: {args.name} {args.version} ({len(manifest['models'][args.name]['files'])} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
