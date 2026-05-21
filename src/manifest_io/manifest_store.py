from __future__ import annotations

import json
from pathlib import Path

from domain import ConversationManifest, Split, load_manifest_dict


def dump_manifest(manifest: ConversationManifest, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest.to_dict(), handle, indent=2, sort_keys=True)


def load_manifest(path: str | Path) -> ConversationManifest:
    manifest_path = Path(path)
    with manifest_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    manifest = load_manifest_dict(data)
    if manifest.dataset_name == "unknown":
        metadata = dict(manifest.metadata)
        metadata["dataset_name"] = manifest_path.parent.name.lower()
        manifest.metadata = metadata
    return manifest


def load_manifests(paths: list[str | Path], split: str | None = None) -> list[ConversationManifest]:
    manifests: list[ConversationManifest] = []
    for item in paths:
        path = Path(item)
        if path.is_dir():
            for manifest_path in sorted(path.glob("*.json")):
                manifest = load_manifest(manifest_path)
                if split is None or manifest.split is Split(split):
                    manifests.append(manifest)
        else:
            manifest = load_manifest(path)
            if split is None or manifest.split is Split(split):
                manifests.append(manifest)
    return manifests
