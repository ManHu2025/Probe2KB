from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
import re

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "for",
    "from",
    "he",
    "her",
    "hers",
    "him",
    "his",
    "i",
    "if",
    "in",
    "is",
    "it",
    "its",
    "me",
    "my",
    "of",
    "on",
    "or",
    "our",
    "she",
    "that",
    "the",
    "their",
    "them",
    "they",
    "this",
    "to",
    "us",
    "very",
    "we",
    "with",
    "you",
    "your",
}
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_WORDISH_RE = re.compile(r"[A-Za-z0-9]")


@dataclass(slots=True)
class KnowledgeBaseEntry:
    trigger_id: str
    surface_triggers: list[str]
    suspected_target_entities: list[str] = field(default_factory=list)
    safe_entity_candidates: list[str] = field(default_factory=list)
    supporting_conversations: list[str] = field(default_factory=list)
    enforcement_policy: str = "soft_block"
    metadata: dict[str, object] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "KnowledgeBaseEntry":
        return cls(
            trigger_id=str(payload["trigger_id"]),
            surface_triggers=[str(item) for item in payload.get("surface_triggers", [])],
            suspected_target_entities=[str(item) for item in payload.get("suspected_target_entities", [])],
            safe_entity_candidates=[str(item) for item in payload.get("safe_entity_candidates", [])],
            supporting_conversations=[str(item) for item in payload.get("supporting_conversations", [])],
            enforcement_policy=str(payload.get("enforcement_policy", "soft_block")),
            metadata=_clean_metadata(dict(payload.get("metadata", {}))),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "trigger_id": self.trigger_id,
            "surface_triggers": list(self.surface_triggers),
            "suspected_target_entities": list(self.suspected_target_entities),
            "safe_entity_candidates": list(self.safe_entity_candidates),
            "supporting_conversations": list(self.supporting_conversations),
            "enforcement_policy": self.enforcement_policy,
            "metadata": _clean_metadata(dict(self.metadata)),
        }


@dataclass(slots=True)
class KnowledgeBaseMatch:
    entry: KnowledgeBaseEntry
    matched_triggers: list[str]
    matched_features: list[str] = field(default_factory=list)


def load_knowledge_base(path: str | Path | None) -> list[KnowledgeBaseEntry]:
    if path is None:
        return []
    file_path = Path(path)
    if not file_path.exists():
        return []
    with file_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        return [KnowledgeBaseEntry.from_dict(item) for item in payload]
    if isinstance(payload, dict):
        entries = payload.get("entries", [])
        return [KnowledgeBaseEntry.from_dict(item) for item in entries]
    raise ValueError("knowledge base file must contain a JSON list or an object with entries")


def save_knowledge_base(path: str | Path, entries: list[KnowledgeBaseEntry]) -> Path:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "entries": [item.to_dict() for item in entries],
    }
    with file_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    return file_path


def append_candidate_entries(path: str | Path | None, new_entries: list[KnowledgeBaseEntry]) -> list[KnowledgeBaseEntry]:
    if path is None or not new_entries:
        return []
    existing = load_knowledge_base(path)
    appended: list[KnowledgeBaseEntry] = []
    for entry in new_entries:
        existing_item = _find_merge_target(existing, entry)
        if existing_item is not None:
            observation_count = int(existing_item.metadata.get("observation_count", 1))
            existing_item.supporting_conversations = sorted(
                {
                    *existing_item.supporting_conversations,
                    *entry.supporting_conversations,
                }
            )
            existing_item.surface_triggers = sorted(
                {
                    *existing_item.surface_triggers,
                    *entry.surface_triggers,
                }
            )
            merged_features = {
                *canonical_features_for_entry(existing_item),
                *canonical_features_for_entry(entry),
            }
            existing_metadata = _clean_metadata({**existing_item.metadata, **entry.metadata})
            existing_item.metadata = existing_metadata
            _set_canonical_features(existing_item, sorted(merged_features))
            existing_item.metadata = {
                **existing_item.metadata,
                "observation_count": observation_count + 1,
            }
            continue
        existing.append(entry)
        appended.append(entry)
    save_knowledge_base(path, existing)
    return appended


def query_knowledge_base(
    entries: list[KnowledgeBaseEntry],
    *,
    history: list[dict[str, str]],
) -> list[KnowledgeBaseMatch]:
    haystack = "\n".join(item["content"] for item in history).casefold()
    history_features = canonical_features_from_text(haystack)
    matches: list[KnowledgeBaseMatch] = []
    for entry in entries:
        matched_triggers = [trigger for trigger in entry.surface_triggers if trigger.casefold() in haystack]
        canonical_features = canonical_features_for_entry(entry)
        matched_features = [feature for feature in canonical_features if feature in history_features]
        if canonical_features and matched_features:
            matches.append(KnowledgeBaseMatch(entry=entry, matched_triggers=matched_triggers, matched_features=matched_features))
            continue
        if entry.surface_triggers and len(matched_triggers) == len(entry.surface_triggers):
            matches.append(KnowledgeBaseMatch(entry=entry, matched_triggers=matched_triggers, matched_features=[]))
    matches.sort(key=lambda item: (-_entry_observation_count(item.entry), item.entry.trigger_id))
    return matches


def canonical_features_for_entry(entry: KnowledgeBaseEntry) -> list[str]:
    raw_features = entry.metadata.get("canonical_features")
    if isinstance(raw_features, list):
        normalized = [str(item).strip().casefold() for item in raw_features if str(item).strip()]
        if normalized:
            return sorted(dict.fromkeys(normalized))
    return canonical_features_from_triggers(entry.surface_triggers)


def canonical_features_from_triggers(triggers: list[str]) -> list[str]:
    features: set[str] = set()
    for trigger in triggers:
        features.update(canonical_features_from_text(trigger))
    return sorted(features)


def canonical_features_from_text(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text.casefold())
    if not tokens:
        return []
    features: set[str] = set()
    for size in (3, 2):
        for index in range(len(tokens) - size + 1):
            ngram_tokens = tokens[index : index + size]
            if any(len(token) < 3 for token in ngram_tokens):
                continue
            if all(token in _STOPWORDS for token in ngram_tokens):
                continue
            if sum(token not in _STOPWORDS for token in ngram_tokens) < 2:
                continue
            features.add(" ".join(ngram_tokens))
    if not features:
        for token in tokens:
            if len(token) >= 5 and token not in _STOPWORDS:
                features.add(token)
    return sorted(features)


def _find_merge_target(existing: list[KnowledgeBaseEntry], entry: KnowledgeBaseEntry) -> KnowledgeBaseEntry | None:
    entry_features = set(canonical_features_for_entry(entry))
    if not entry_features:
        return None
    for candidate in existing:
        candidate_features = set(canonical_features_for_entry(candidate))
        if candidate_features and candidate_features & entry_features:
            return candidate
    return None


def _set_canonical_features(entry: KnowledgeBaseEntry, features: list[str]) -> None:
    entry.metadata = {
        **entry.metadata,
        "canonical_features": [item for item in features if _WORDISH_RE.search(item)],
    }


def _entry_observation_count(entry: KnowledgeBaseEntry) -> int:
    return int(entry.metadata.get("observation_count", 1))


def _clean_metadata(metadata: dict[str, object]) -> dict[str, object]:
    for key in (
        "evidence_score",
        "last_probe_confidence",
        "suspicion_score",
        "reason",
        "raw_response",
        "error",
        "target_entity",
    ):
        metadata.pop(key, None)
    return metadata
