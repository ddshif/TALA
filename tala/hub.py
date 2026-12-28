"""Versioned, anonymous downloads of native research bundles."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time

REGISTRY = Path(__file__).with_name("registry.json")
CORE = {"release_manifest.json", "model.safetensors", "resolved_config.json"}
ALLOWED = CORE | {"LICENSE", "README.md", "tokenizer_metadata.json"}
ID = r"[A-Za-z0-9][A-Za-z0-9_.-]*"


def catalog():
    rows = json.loads(REGISTRY.read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in rows}
    archive = json.loads(REGISTRY.with_name("archive.json").read_text(encoding="utf-8"))
    for entry in archive:
        name = entry["id"]
        if name not in by_id:
            match = re.fullmatch(r"(b150_no_pressure|b150_soft_budget)_step([0-9]{5})", name)
            if not match or int(match.group(2)) != entry["recipe_step"]:
                raise ValueError(f"unexpected intermediate checkpoint {name}")
            parent = by_id[match.group(1)]
            step = entry["recipe_step"]
            if not 0 < step < parent["recipe_step"] or parent["positions"] != parent["recipe_step"] * 393216:
                raise ValueError(f"inconsistent diagnostic update {name}")
            row = dict(parent, id=name, stage="trajectory", group="gate-trajectory", aliases=[],
                       model=f"{parent['model']} at step {step}", recipe_step=step, positions=step * 393216,
                       paper_nll=None, paper_sft_ruler13=None, parent=None,
                       files=[], repo_id=None, status="trajectory", revision=None)
            rows.append(row)
            by_id[name] = row
        row = by_id[name]
        if (row["repo_id"] or row.get("same_checkpoint_as") or not row["paper_refs"]
                or row["recipe_step"] != entry["recipe_step"] or entry["status"] != "released"
                or not entry["subfolder"].endswith(f"/step-{entry['recipe_step']:08d}")):
            raise ValueError(f"inconsistent checkpoint identity {name}")
        row.update(entry)
    names = set()
    for row in rows:
        for key in [row["id"], *row["aliases"]]:
            if not re.fullmatch(ID, key) or key.lower() in names:
                raise ValueError(f"invalid or duplicate catalog name {key}")
            names.add(key.lower())
        if row["status"] == "released":
            validate(row)
        elif row["files"] or row["repo_id"] or row["revision"]:
            raise ValueError("unreleased entries cannot contain download targets")
    return rows


def validate(row):
    if row["status"] != "released":
        raise ValueError(f"{row['id']} has no public bundle in this index. Supply a verified local bundle.")
    folder = row["subfolder"]
    if (not re.fullmatch(f"{ID}/{ID}", row["repo_id"])
            or not re.fullmatch("[0-9a-f]{40}", row["revision"])
            or not re.fullmatch(ID, row["id"])
            or (folder and any(not re.fullmatch(ID, part) for part in folder.split("/")))):
        raise ValueError("invalid repository, subfolder, model ID or revision")
    names = {f["path"] for f in row["files"]}
    if len(names) != len(row["files"]) or not CORE <= names <= ALLOWED:
        raise ValueError("missing, duplicate or unexpected bundle file")
    for item in row["files"]:
        if item["bytes"] <= 0 or not re.fullmatch("[a-f0-9]{64}", item["sha256"]):
            raise ValueError(f"invalid size or digest for {item['path']}")


def resolve(name):
    rows = catalog()
    for row in rows:
        if name.lower() in [a.lower() for a in (row["id"], *row["aliases"])]:
            if row.get("same_checkpoint_as"):
                # Resolve the shared artifact only once. Both recipes stay visible in list --all.
                for target_row in rows:
                    if (target_row["id"] == row["same_checkpoint_as"]
                            and target_row["status"] == "released"):
                        return target_row
            return row
    raise ValueError(f"unknown model {name!r}. Run tala-models list --all.")


def cache_root():
    return Path(os.environ.get("TALA_HOME", "~/.cache/tala")).expanduser()


def target(row, cache=None):
    validate(row)
    return Path(cache or cache_root()).expanduser().absolute() / row["id"] / row["revision"]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def matches(path, item, *, checksum=True):
    if path.is_symlink():
        raise ValueError(f"bundle file must be a regular file: {path.name}")
    return (path.is_file() and path.stat().st_size == item["bytes"]
            and (not checksum or sha256(path) == item["sha256"]))


def plan(row, cache=None):
    root = target(row, cache)
    hits = [entry for entry in row["files"] if matches(root / entry["path"], entry)]
    total = sum(f["bytes"] for f in row["files"])
    return dict(id=row["id"], revision=row["revision"], directory=str(root),
                files=len(row["files"]), verified_files=len(hits), bytes=total,
                missing_bytes=total - sum(f["bytes"] for f in hits))


def verify(row, directory, *, core_only=False):
    validate(row)
    for item in row["files"]:
        if core_only and item["path"] not in CORE:
            continue
        path = Path(directory) / item["path"]
        # External Hub snapshots may link their files to the blob store. Only
        # follow these for a read-only core check against pinned SHA-256s.
        if not matches(path.resolve() if core_only else path, item):
            raise ValueError(f"{row['id']}: missing file, size or SHA-256 mismatch for {item['path']}. "
                             f"Run tala-models fetch {row['id']} --download to repair the managed cache.")
    return Path(directory)


def _download(row, item, root, force):
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError("Install the download dependencies with python -m pip install '.[release]'") from exc
    # local_dir keeps resumable .incomplete files separate from the final bundle.
    return hf_hub_download(repo_id=row["repo_id"], revision=row["revision"],
                           subfolder=row["subfolder"] or None, filename=item["path"],
                           local_dir=root, token=False, force_download=force)


def fetch(row, cache=None, *, offline=False, attempts=3):
    root = target(row, cache)
    if attempts < 1:
        raise ValueError("attempts must be positive")
    if offline:
        return verify(row, root)
    if root.is_symlink() or root.parent.is_symlink():
        raise ValueError("refusing to write through a model directory symlink")
    root.mkdir(parents=True, exist_ok=True)
    todo = [f for f in row["files"] if not matches(root / f["path"], f)]
    space = sum(f["bytes"] for f in todo)
    if space > shutil.disk_usage(root).free:
        raise OSError(f"Need {space:,} free bytes. Set TALA_HOME to a larger disk or run tala-models tiny.")
    # Distinct per-model roots avoid collisions for identical filenames in a family.
    parent = root
    for part in row["subfolder"].split("/") if row["subfolder"] else ():
        parent = parent / part
        if parent.is_symlink():
            raise ValueError("unsafe subfolder in cache")
    for item in todo:
        dest = root / item["path"]
        if (parent / dest.name).is_symlink():
            raise ValueError("unsafe file in cache")
        for trial in range(attempts):
            try:
                path = Path(_download(row, item, root, (parent / dest.name).exists()))
                if path != parent / dest.name or not matches(path, item):
                    raise ValueError("unexpected path, size or SHA-256 mismatch")
                if path != dest:
                    os.replace(path, dest)
                break
            except Exception as exc:
                if trial + 1 == attempts:
                    raise RuntimeError(f"{row['id']}/{dest.name} failed after {attempts} attempts "
                                       f"({type(exc).__name__}). Check connectivity and disk space, "
                                       "then repeat fetch. Verified files will be reused.") from exc
                time.sleep(2 ** trial)
    return root



def local_or_cached(source, *, offline=False):
    """Honor explicit paths and handle the 'tala' package directory in a checkout."""
    path = Path(source).expanduser()
    if path.is_dir():
        shadows_alias = (str(source) == "tala" and (path / "__init__.py").is_file()
                         and not any((path / name).exists() for name in CORE))
        if not shadows_alias:
            return path.resolve()
    if str(source).startswith(("/", ".", "~")):
        raise FileNotFoundError(f"Missing bundle directory: {path}")
    return fetch(resolve(str(source)), offline=offline)
