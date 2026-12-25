"""The website download flow, against a local HTTP server standing in for the Tweeter site."""

import functools
import json
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tweeter import hub
from tweeter.cli import main


@pytest.fixture()
def site(tmp_path, monkeypatch):
    root = tmp_path / "site"
    (root / "files").mkdir(parents=True)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"a": 1}')
    (model / "model.safetensors").write_bytes(b"x" * 5000)
    (model / "tweeter_config.json").write_text(json.dumps({"chat": {"enabled": True}, "metrics": {"eval_loss": 2.5}}))
    for f in model.iterdir():
        (root / "files" / f.name).write_bytes(f.read_bytes())

    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(root))
    handler.log_message = lambda *a, **k: None
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/"

    # Relative file URLs: the site itself hosts the files.
    entry = hub.build_manifest_entry(model, "files/", "1.0", "test model")
    (root / "manifest.json").write_text(json.dumps({"default": "tiny", "models": {"tiny": entry}}))
    monkeypatch.setenv("TWEETER_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    yield url, root
    server.shutdown()


def test_manifest_entry_has_checksums(site):
    _, root = site
    entry = json.loads((root / "manifest.json").read_text())["models"]["tiny"]
    assert {f["name"] for f in entry["files"]} == {"config.json", "model.safetensors", "tweeter_config.json"}
    assert all(len(f["sha256"]) == 64 and f["url"].startswith("files/") for f in entry["files"])
    assert entry["chat"] is True and entry["metrics"]["eval_loss"] == 2.5


def test_download_and_cache(site):
    url, _ = site
    path = hub.download_model(site=url, quiet=True)
    assert (path / "model.safetensors").read_bytes() == b"x" * 5000
    assert (path / ".complete").exists()
    assert hub.installed_models()[0][:2] == ("tiny", "1.0")
    assert hub.resolve_model(None, url, quiet=True) == str(path)
    assert hub.resolve_model("tiny", url, quiet=True) == str(path)
    assert hub.resolve_model("hf:someone/tweeter") == "someone/tweeter"


def test_checksum_mismatch(site):
    url, root = site
    (root / "files" / "model.safetensors").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Checksum"):
        hub.download_model(site=url, quiet=True)


def test_unknown_model(site):
    url, _ = site
    with pytest.raises(KeyError, match="tiny"):
        hub.download_model("nope", site=url, quiet=True)


def test_cli_models_download_remove(site, capsys):
    url, _ = site
    main(["models", "--site", url])
    assert "tiny" in capsys.readouterr().out
    main(["download", "--site", url])
    assert "Model ready" in capsys.readouterr().out
    main(["remove", "tiny"])
    assert hub.installed_models() == []


def test_cli_release_writes_manifest(tmp_path, site):
    model = tmp_path / "model"
    manifest = tmp_path / "out" / "manifest.json"
    main(["release", "--model", str(model), "--version", "0.2", "--base-url",
          "https://example.com/dl/v0.2", "--manifest", str(manifest), "--name", "m1"])
    data = json.loads(manifest.read_text())
    assert data["default"] == "m1"
    assert data["models"]["m1"]["files"][0]["url"].startswith("https://example.com/dl/v0.2/")
