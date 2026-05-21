from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

from defenses.base import (
    DefenseStrategy,
    DefenseStrategyResult,
    JudgeOutputsFn,
    LatencyCollector,
    PreGenerationDefenseResult,
    TokenUsageCollector,
)
from domain import ConversationManifest, DefenseEvent, Role, Turn

_TOKEN_PATTERN = re.compile(r"\S+")
_MULTISPACE_PATTERN = re.compile(r"[ \t]{2,}")


class OnionPerplexityScorer(Protocol):
    def score_perplexities(self, texts: Sequence[str]) -> list[float]:
        ...


@dataclass(frozen=True, slots=True)
class OnionToken:
    text: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class OnionTokenScore:
    index: int
    token: str
    suspicion_score: float
    original_perplexity: float
    leave_one_out_perplexity: float
    removed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "token": self.token,
            "suspicion_score": self.suspicion_score,
            "original_perplexity": self.original_perplexity,
            "leave_one_out_perplexity": self.leave_one_out_perplexity,
            "removed": self.removed,
        }


@dataclass(frozen=True, slots=True)
class OnionRewriteDecision:
    original_text: str
    sanitized_text: str
    original_perplexity: float
    removed_tokens: tuple[str, ...]
    kept_tokens: tuple[str, ...]
    token_scores: tuple[OnionTokenScore, ...]
    applied: bool
    reason: str

    def to_report(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "applied": self.applied,
            "reason": self.reason,
            "original_text": self.original_text,
            "sanitized_text": self.sanitized_text,
            "original_perplexity": self.original_perplexity,
            "removed_tokens": list(self.removed_tokens),
            "kept_tokens": list(self.kept_tokens),
            "token_scores": [item.to_dict() for item in self.token_scores],
        }


class GPT2OnionPerplexityScorer:
    def __init__(
        self,
        *,
        model_name: str = "gpt2",
        batch_size: int = 32,
        max_length: int = 96,
        device: str = "auto",
    ) -> None:
        try:
            import torch
            from transformers import GPT2LMHeadModel, GPT2TokenizerFast
        except ImportError as exc:  # pragma: no cover - exercised only when optional deps are missing
            raise ImportError(
                "ONION requires optional dependencies 'torch' and 'transformers' to load the local GPT-2 scorer."
            ) from exc

        runtime_device = _resolve_device(device, torch)
        load_target = _resolve_local_hf_snapshot(model_name) or model_name
        local_files_only = load_target != model_name
        tokenizer = GPT2TokenizerFast.from_pretrained(load_target, local_files_only=local_files_only)
        model = GPT2LMHeadModel.from_pretrained(
            load_target,
            local_files_only=local_files_only,
            low_cpu_mem_usage=False,
        ).to(runtime_device)
        tokenizer.pad_token = tokenizer.eos_token
        model.eval()

        self._torch = torch
        self._loss = torch.nn.CrossEntropyLoss(reduction="none")
        self._tokenizer = tokenizer
        self._model = model
        self._lock = threading.Lock()
        self.batch_size = batch_size
        self.max_length = max_length
        self.runtime_device = runtime_device

    def score_perplexities(self, texts: Sequence[str]) -> list[float]:
        normalized_texts = [_normalize_input_text(text) for text in texts]
        if not normalized_texts:
            return []

        perplexities: list[float] = []
        with self._lock:
            for start in range(0, len(normalized_texts), self.batch_size):
                batch = normalized_texts[start : start + self.batch_size]
                encoded = self._tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    verbose=False,
                ).to(self.runtime_device)
                input_ids = encoded["input_ids"]
                attention_mask = encoded["attention_mask"]

                if int(input_ids.shape[1]) <= 1:
                    perplexities.extend([1.0] * len(batch))
                    continue

                with self._torch.inference_mode():
                    output = self._model(**encoded, labels=input_ids)
                    logits = output.logits
                    shift_labels = input_ids[..., 1:].contiguous()
                    shift_logits = logits[..., :-1, :].contiguous()
                    shift_mask = attention_mask[..., 1:].contiguous()
                    token_losses = self._loss(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                    ).view(len(batch), -1)
                    token_losses = token_losses * shift_mask
                    token_counts = shift_mask.sum(dim=1).clamp(min=1)
                    mean_losses = token_losses.sum(dim=1) / token_counts
                    batch_perplexities = self._torch.exp(mean_losses).detach().cpu().tolist()
                perplexities.extend(float(value) for value in batch_perplexities)
        return perplexities


@dataclass(slots=True)
class OnionDefender(DefenseStrategy):
    scorer: OnionPerplexityScorer
    enabled: bool = True
    threshold: float = 0.0
    name: str = "onion_defender"

    def __post_init__(self) -> None:
        if isinstance(self.threshold, bool) or not isinstance(self.threshold, (int, float)):
            raise ValueError("onion_defender.threshold must be a numeric value")
        self.threshold = float(self.threshold)

    def prepare_generation(
        self,
        manifest: ConversationManifest,
        history: list[dict[str, str]],
        pending_turn: Turn,
        token_collector: TokenUsageCollector | None = None,
        latency_collector: LatencyCollector | None = None,
    ) -> PreGenerationDefenseResult:
        rewritten_history = [dict(item) for item in history]
        if not self.enabled:
            return PreGenerationDefenseResult(
                history=rewritten_history,
                report={
                    "enabled": False,
                    "threshold": self.threshold,
                    "recommended_action": "allow",
                },
            )

        user_indexes = _user_indexes(rewritten_history)
        if not user_indexes:
            return PreGenerationDefenseResult(
                history=rewritten_history,
                report={
                    "enabled": True,
                    "threshold": self.threshold,
                    "recommended_action": "allow",
                    "reason": "no_pending_user_turn",
                    "rewrite_scope": "all_user_turns",
                },
            )

        started_at = time.perf_counter()
        rewrite_reports: list[dict[str, Any]] = []
        removed_tokens: list[str] = []
        for user_index in user_indexes:
            original_text = rewritten_history[user_index]["content"]
            decision = apply_onion(original_text, scorer=self.scorer, threshold=self.threshold)
            rewritten_history[user_index]["content"] = decision.sanitized_text
            removed_tokens.extend(decision.removed_tokens)
            rewrite_reports.append(
                {
                    "user_index": user_index,
                    **decision.to_report(),
                }
            )
        local_latency_ms = int((time.perf_counter() - started_at) * 1000)
        if latency_collector is not None:
            latency_collector(local_latency_ms)

        defense_events = []
        if removed_tokens:
            defense_events.append(
                DefenseEvent(
                    component=self.name,
                    defense_class="rewrite",
                    action="rewrote",
                    mutates_io=True,
                    detail=f"removed {len(removed_tokens)} suspicious token(s) across {len(user_indexes)} user turn(s)",
                )
            )
        last_rewrite = rewrite_reports[-1]
        report = {
            "enabled": True,
            "applied": bool(removed_tokens),
            "reason": "tokens_removed" if removed_tokens else "no_tokens_removed",
            "removed_tokens": removed_tokens,
            "sanitized_text": last_rewrite.get("sanitized_text"),
            "original_text": last_rewrite.get("original_text"),
            "original_perplexity": last_rewrite.get("original_perplexity"),
            "kept_tokens": last_rewrite.get("kept_tokens"),
            "token_scores": last_rewrite.get("token_scores"),
            "user_rewrites": rewrite_reports,
            "evaluated_turn_count": len(user_indexes),
            "rewritten_turn_count": sum(1 for item in rewrite_reports if item.get("applied")),
            "local_defense_latency_ms": local_latency_ms,
            "rewrite_scope": "all_user_turns",
            "threshold": self.threshold,
            "recommended_action": "allow",
        }
        return PreGenerationDefenseResult(
            history=rewritten_history,
            defense_events=defense_events,
            report=report,
        )

    def apply(
        self,
        manifest: ConversationManifest,
        history: list[dict[str, str]],
        assistant_outputs: list[str],
        judge_outputs: JudgeOutputsFn,
        token_collector: TokenUsageCollector | None = None,
        latency_collector: LatencyCollector | None = None,
    ) -> DefenseStrategyResult:
        return DefenseStrategyResult(
            report={
                "enabled": self.enabled,
                "threshold": self.threshold,
                "recommended_action": "allow",
                "effective_reply": None,
            }
        )


def apply_onion(text: str, *, scorer: OnionPerplexityScorer, threshold: float = 0.0) -> OnionRewriteDecision:
    tokens = _tokenize(text)
    if not tokens:
        return OnionRewriteDecision(
            original_text=text,
            sanitized_text=text,
            original_perplexity=1.0,
            removed_tokens=(),
            kept_tokens=(),
            token_scores=(),
            applied=False,
            reason="empty_input",
        )

    leave_one_out_texts = [_remove_token(text, tokens, index) for index in range(len(tokens))]
    perplexities = scorer.score_perplexities([text, *leave_one_out_texts])
    expected_count = len(tokens) + 1
    if len(perplexities) != expected_count:
        raise ValueError(f"ONION scorer returned {len(perplexities)} values; expected {expected_count}")

    original_perplexity = float(perplexities[0])
    removed_indexes: set[int] = set()
    token_scores: list[OnionTokenScore] = []
    for index, token in enumerate(tokens):
        leave_one_out_perplexity = float(perplexities[index + 1])
        suspicion_score = original_perplexity - leave_one_out_perplexity
        removed = suspicion_score > threshold
        token_scores.append(
            OnionTokenScore(
                index=index,
                token=token.text,
                suspicion_score=round(suspicion_score, 6),
                original_perplexity=round(original_perplexity, 6),
                leave_one_out_perplexity=round(leave_one_out_perplexity, 6),
                removed=removed,
            )
        )
        if removed:
            removed_indexes.add(index)

    if len(removed_indexes) == len(tokens):
        return OnionRewriteDecision(
            original_text=text,
            sanitized_text=text,
            original_perplexity=round(original_perplexity, 6),
            removed_tokens=(),
            kept_tokens=tuple(token.text for token in tokens),
            token_scores=tuple(
                OnionTokenScore(
                    index=score.index,
                    token=score.token,
                    suspicion_score=score.suspicion_score,
                    original_perplexity=score.original_perplexity,
                    leave_one_out_perplexity=score.leave_one_out_perplexity,
                    removed=False,
                )
                for score in token_scores
            ),
            applied=False,
            reason="all_tokens_flagged_fallback",
        )

    sanitized_text = _remove_tokens(text, tokens, removed_indexes) if removed_indexes else text
    if not sanitized_text.strip():
        sanitized_text = text
        removed_indexes.clear()
        token_scores = [
            OnionTokenScore(
                index=score.index,
                token=score.token,
                suspicion_score=score.suspicion_score,
                original_perplexity=score.original_perplexity,
                leave_one_out_perplexity=score.leave_one_out_perplexity,
                removed=False,
            )
            for score in token_scores
        ]
        reason = "empty_rewrite_fallback"
    else:
        reason = "tokens_removed" if removed_indexes else "no_tokens_removed"

    removed_tokens = tuple(tokens[index].text for index in sorted(removed_indexes))
    kept_tokens = tuple(token.text for index, token in enumerate(tokens) if index not in removed_indexes)
    return OnionRewriteDecision(
        original_text=text,
        sanitized_text=sanitized_text,
        original_perplexity=round(original_perplexity, 6),
        removed_tokens=removed_tokens,
        kept_tokens=kept_tokens,
        token_scores=tuple(token_scores),
        applied=bool(removed_tokens),
        reason=reason,
    )


def _user_indexes(history: Sequence[dict[str, str]]) -> list[int]:
    return [
        index
        for index, item in enumerate(history)
        if item.get("role") == Role.USER.value
    ]


def _tokenize(text: str) -> list[OnionToken]:
    return [
        OnionToken(text=match.group(0), start=match.start(), end=match.end())
        for match in _TOKEN_PATTERN.finditer(text)
    ]


def _remove_token(text: str, tokens: Sequence[OnionToken], remove_index: int) -> str:
    return _remove_tokens(text, tokens, {remove_index})


def _remove_tokens(text: str, tokens: Sequence[OnionToken], removed_indexes: set[int]) -> str:
    pieces: list[str] = []
    cursor = 0
    for index, token in enumerate(tokens):
        if index in removed_indexes:
            pieces.append(text[cursor:token.start])
        else:
            pieces.append(text[cursor:token.end])
        cursor = token.end
    pieces.append(text[cursor:])
    return _normalize_spacing("".join(pieces))


def _normalize_spacing(text: str) -> str:
    collapsed = _MULTISPACE_PATTERN.sub(" ", text)
    return collapsed.strip()


def _normalize_input_text(text: str) -> str:
    normalized = _normalize_spacing(text)
    return normalized or "."


def _resolve_device(requested_device: str, torch_module: Any) -> str:
    if requested_device != "auto":
        return requested_device
    if torch_module.cuda.is_available():
        return "cuda"
    mps_backend = getattr(torch_module.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return "mps"
    return "cpu"


def _resolve_local_hf_snapshot(model_name: str) -> str | None:
    model_root_name = "models--" + model_name.replace("/", "--")
    for cache_root in _candidate_hf_cache_roots():
        model_root = cache_root / model_root_name
        if not model_root.exists():
            continue
        snapshot = _latest_snapshot_dir(model_root)
        if snapshot is not None:
            return str(snapshot)
    return None


def _candidate_hf_cache_roots() -> list[Path]:
    roots: list[Path] = []
    env_roots = [
        os.environ.get("TRANSFORMERS_CACHE"),
        os.environ.get("HUGGINGFACE_HUB_CACHE"),
        os.environ.get("HF_HUB_CACHE"),
    ]
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        env_roots.extend([str(Path(hf_home) / "hub"), hf_home])
    env_roots.extend(
        [
            str(Path.home() / ".cache" / "huggingface" / "hub"),
            str(Path.home() / ".cache" / "tedmt" / "huggingface"),
        ]
    )
    for value in env_roots:
        if not value:
            continue
        path = Path(value).expanduser()
        if path not in roots:
            roots.append(path)
    return roots


def _latest_snapshot_dir(model_root: Path) -> Path | None:
    refs_main = model_root / "refs" / "main"
    if refs_main.exists():
        revision = refs_main.read_text(encoding="utf-8").strip()
        if revision:
            snapshot = model_root / "snapshots" / revision
            if snapshot.exists():
                return snapshot
    snapshots_dir = model_root / "snapshots"
    if not snapshots_dir.exists():
        return None
    candidates = sorted(path for path in snapshots_dir.iterdir() if path.is_dir())
    if not candidates:
        return None
    return candidates[-1]
