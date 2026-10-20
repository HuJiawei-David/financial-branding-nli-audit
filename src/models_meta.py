"""Record the revision, licence and parameter count of every model checkpoint used, from the local Hugging Face cache
(offline; no model is loaded). Writes results/models_meta.json."""
from __future__ import annotations

import json
import struct
from math import prod

from huggingface_hub import scan_cache_dir

from src.utils import RESULTS, load_config, write_json

EXTRA = {"lytang/MiniCheck-RoBERTa-Large": "post_hoc:minicheck", "Qwen/Qwen2.5-0.5B-Instruct": "post_hoc:llm_verifier"}


def _params(snapshot) -> int | None:
    n, found = 0, False
    for f in snapshot.files:
        if f.file_name.endswith(".safetensors"):
            with open(f.file_path, "rb") as fh:
                hdr = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
            n += sum(prod(v["shape"]) for k, v in hdr.items() if k != "__metadata__")
            found = True
    if found:
        return n
    for f in snapshot.files:
        if f.file_name.endswith(".bin"):
            import torch
            sd = torch.load(f.file_path, map_location="cpu", weights_only=True)
            return int(sum(v.numel() for v in sd.values()))
    return None


def _license(name: str, snapshot) -> str | None:
    try:  # hub metadata (online); falls back to the cached model card
        from huggingface_hub import model_info

        tags = [t.split(":", 1)[1] for t in (model_info(name).tags or []) if t.startswith("license:")]
        if tags:
            return tags[0]
    except Exception:  # noqa: BLE001
        pass
    for f in snapshot.files:
        if f.file_name == "README.md":
            txt = open(f.file_path, encoding="utf-8", errors="ignore").read()
            if txt.startswith("---"):
                for line in txt.split("---")[1].splitlines():
                    if line.strip().startswith("license:"):
                        return line.split(":", 1)[1].strip().strip("'\"")
    return None


def main():
    cfg = load_config("models")
    roles = {name: f"{grp}:{k}" for grp, d in cfg.items() if isinstance(d, dict) for k, name in d.items()}
    roles.update(EXTRA)
    repos = {r.repo_id: r for r in scan_cache_dir().repos if r.repo_type == "model"}
    out = {}
    for name, role in roles.items():
        r = repos.get(name)
        if r is None:
            out[name] = {"role": role, "revision": None, "license": None, "params": None}
            continue
        main_ = [s for s in r.revisions if "main" in s.refs] or sorted(r.revisions, key=lambda s: s.last_modified)
        snap = main_[0]
        # transformers loads the hub's safetensors conversion (refs/pr/N) when the main revision has only .bin weights
        conv = [s for s in r.revisions if any(x.startswith("refs/pr/") for x in s.refs)]
        wsnap = conv[0] if conv else snap
        out[name] = {"role": role, "revision": snap.commit_hash, "license": _license(name, snap), "params": _params(wsnap)}
        if conv:
            out[name]["weights_revision"] = f"{sorted(conv[0].refs)[0]} ({conv[0].commit_hash})"
    write_json({"models": out}, RESULTS / "models_meta.json")
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
