"""Find, download and cache Tweeter models published on the Tweeter website.

The website serves `manifest.json`, which lists the models and their files:

    {
      "default": "tweeter-chat-360m",
      "models": {
        "tweeter-chat-360m": {
          "version": "0.1.0",
          "description": "...",
          "files": [{"name": "model.safetensors", "url": "https://...", "size": 123, "sha256": "..."}]
        }
      }
    }

File URLs may be absolute or relative to the site, so the files can live on the site itself, on
GitHub Releases or on the Hugging Face Hub. Downloads are checked against their SHA-256 and cached
in ~/.cache/tweeter (or $TWEETER_HOME).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

DEFAULT_SITE = "https://m5rcel-vibecodes.github.io/tweeter/"
# Used when the website cannot be reached: the same manifest straight from the repository.
FALLBACK_MANIFESTS = ["https://raw.githubusercontent.com/m5rcel-vibecodes/tweeter/main/site/manifest.json"]
USER_AGENT = "tweeter-cli"


def site_url(site: str | None = None) -> str:
    site = site or os.environ.get("TWEETER_SITE") or DEFAULT_SITE
    return site if site.endswith("/") else site + "/"


def cache_root() -> Path:
    return Path(os.environ.get("TWEETER_HOME", Path.home() / ".cache" / "tweeter"))


def _open(url: str, timeout: float = 30):
    if url.startswith(("http://", "https://")):
        return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=timeout)
    return open(url.removeprefix("file://"), "rb")


def fetch_manifest(site: str | None = None) -> tuple[dict[str, Any], str]:
    """Return (manifest, base_url). Tries the site, then the fallback mirrors."""
    base = site_url(site)
    candidates = [urljoin(base, "manifest.json")]
    if site is None and not os.environ.get("TWEETER_SITE"):
        candidates += FALLBACK_MANIFESTS
    errors = []
    for url in candidates:
        try:
            with _open(url) as r:
                return json.loads(r.read().decode("utf-8")), url.rsplit("/", 1)[0] + "/"
        except Exception as e:  # network error, 404, bad JSON...
            errors.append(f"{url}: {e}")
    raise ConnectionError("Could not load the Tweeter model list:\n  " + "\n  ".join(errors))


def pick_model(manifest: dict[str, Any], name: str | None) -> tuple[str, dict[str, Any]]:
    models = manifest.get("models", {})
    name = name or manifest.get("default") or next(iter(models), None)
    if not name or name not in models:
        raise KeyError(f"Unknown model {name!r}. Available: {', '.join(models) or 'none'}")
    return name, models[name]


def local_dir(name: str, version: str) -> Path:
    return cache_root() / "models" / name / version


def installed_models() -> list[tuple[str, str, Path]]:
    root = cache_root() / "models"
    if not root.exists():
        return []
    return sorted((p.parent.name, p.name, p) for p in root.glob("*/*") if (p / ".complete").exists())


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path, size: int | None, label: str, quiet: bool) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    bar = None
    if not quiet:
        from tqdm.auto import tqdm

        bar = tqdm(total=size, unit="B", unit_scale=True, unit_divisor=1024, desc=label, leave=True, file=sys.stderr,
                   bar_format="{desc:<24} {percentage:3.0f}%|{bar:30}| {n_fmt}/{total_fmt} {rate_fmt}")
    with _open(url, timeout=60) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
            if bar:
                bar.update(len(chunk))
    if bar:
        bar.close()
    tmp.replace(dest)


def download_model(name: str | None = None, site: str | None = None, force: bool = False, quiet: bool = False) -> Path:
    """Download a model listed on the website (if not cached yet) and return its folder."""
    manifest, base = fetch_manifest(site)
    name, entry = pick_model(manifest, name)
    version = str(entry.get("version", "latest"))
    target = local_dir(name, version)
    if (target / ".complete").exists() and not force:
        return target
    target.mkdir(parents=True, exist_ok=True)
    if not quiet:
        total = sum(f.get("size", 0) for f in entry["files"])
        print(f"Downloading {name} {version} ({total / 1e6:.0f} MB) from {base}", file=sys.stderr)
    for spec in entry["files"]:
        dest = target / spec["name"]
        if dest.exists() and spec.get("sha256") and not force and _sha256(dest) == spec["sha256"]:
            continue
        _download(urljoin(base, spec["url"]), dest, spec.get("size"), spec["name"], quiet)
        if spec.get("sha256") and _sha256(dest) != spec["sha256"]:
            dest.unlink()
            raise ValueError(f"Checksum mismatch for {spec['name']}; the download was corrupted, try again.")
    (target / ".complete").write_text(json.dumps({"name": name, "version": version, "source": base}), encoding="utf-8")
    return target


def resolve_model(model: str | None, site: str | None = None, quiet: bool = False) -> str:
    """Turn a --model value into something `Tweeter.load` accepts.

    None            -> the website's default model (downloaded on first use)
    a local folder  -> that folder
    site:<name>     -> that model from the website
    hf:<user/repo>  -> a Hugging Face Hub repo
    user/repo       -> a Hugging Face Hub repo, if no such local folder exists
    """
    if model is None:
        return str(download_model(None, site, quiet=quiet))
    if model.startswith("site:"):
        return str(download_model(model[5:] or None, site, quiet=quiet))
    if model.startswith("hf:"):
        return model[3:]
    if Path(model).expanduser().exists():
        return str(Path(model).expanduser())
    installed = [p for n, _v, p in installed_models() if n == model]
    if installed:
        return str(installed[-1])
    if model.count("/") == 1:
        return model
    return str(download_model(model, site, quiet=quiet))


def remove_model(name: str) -> bool:
    path = cache_root() / "models" / name
    if path.exists():
        shutil.rmtree(path)
        return True
    return False


def build_manifest_entry(model_dir: Path, base_url: str, version: str, description: str = "") -> dict[str, Any]:
    """Describe a trained model folder for manifest.json (used when publishing a release)."""
    files = []
    for path in sorted(model_dir.iterdir()):
        if path.is_file() and not path.name.startswith(".") and path.suffix != ".gguf" and path.name != "README.md":
            files.append({"name": path.name, "url": urljoin(base_url, path.name), "size": path.stat().st_size, "sha256": _sha256(path)})
    meta_path = model_dir / "tweeter_config.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return {"version": version, "description": description, "base_model": meta.get("base_model"),
            "chat": meta.get("chat", {}).get("enabled", False), "metrics": meta.get("metrics", {}), "files": files}
