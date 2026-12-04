"""Dependency-light evaluation contracts and frozen split validation."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

MatcherProfile = Literal["loose", "strict"]
MatchGate = Literal["matcher_only", "struct_valid", "full_valid"]

MATCHER_PROFILES: dict[str, dict[str, float]] = {
    "loose": {"ltol": 0.3, "stol": 0.5, "angle_tol": 10.0},
    "strict": {"ltol": 0.2, "stol": 0.3, "angle_tol": 5.0},
}
MATCH_GATES = ("matcher_only", "struct_valid", "full_valid")
CANONICAL_CANDIDATE_BUDGET = 20
CANONICAL_MATCHER_PROFILE = "strict"
CANONICAL_MATCH_GATE = "matcher_only"

RRUFF_SPLITS = {
    "validation": (
        48,
        "686927855e98534f56770a33a8ef5169608d88c1b11504b50a28c6f2e1a276b3",
    ),
    "test": (
        100,
        "cc47d1fbc157c3a745a9294aab3c86eaa1ae3fe4b95d11584352a05e80556726",
    ),
}
RRUFF_SOURCE_MANIFEST_SHA256 = (
    "0c5135cf7085d31a129506ee72fae3f7520333da360107137569ad9ef4aa9100"
)
OPXRD_ARCHIVE_SHA256 = {
    ("val", 20): "2b1fd7db6cafe78e4d143796c4189b5e2775a3faca1426b367f70d6eb3daff3b",
    ("test", 20): "a302bf08eeb9689760449335bc24cf3926702da9d2c92cfff005698cba45300e",
    ("val", 52): "2a63e018374eb1157a224772ef98936dab6cc732115477af696f4c4f5db235bd",
    ("test", 52): "b044cdb2213c105ea3d566e59f8e61217fdc1e392cae8e06ef0a4f30d329ea1c",
}


def validate_canonical_evaluation_contract(
    *,
    mode: str,
    topk: Sequence[int],
    matcher_profile: str,
    match_gate: str,
    num_candidates: int | None = None,
    allow_noncanonical_candidate_budget: bool = False,
    allow_noncanonical_evaluation_contract: bool = False,
) -> None:
    if mode == "score":
        return
    if (
        not allow_noncanonical_evaluation_contract
        and matcher_profile != CANONICAL_MATCHER_PROFILE
    ):
        raise ValueError("new evaluations require scoring.matcher_profile=strict")
    if (
        not allow_noncanonical_evaluation_contract
        and match_gate != CANONICAL_MATCH_GATE
    ):
        raise ValueError("new evaluations require scoring.match_gate=matcher_only")
    allow_noncanonical_candidate_budget = (
        allow_noncanonical_candidate_budget
        or allow_noncanonical_evaluation_contract
    )
    values = sorted({int(value) for value in topk})
    if not values or values[0] != 1 or (
        not allow_noncanonical_candidate_budget
        and values[-1] != CANONICAL_CANDIDATE_BUDGET
    ):
        raise ValueError(
            "new evaluations require scoring.topk to include 1 and 20 with max=20"
        )
    if (
        not allow_noncanonical_candidate_budget
        and num_candidates is not None
        and int(num_candidates) != CANONICAL_CANDIDATE_BUDGET
    ):
        raise ValueError("new evaluations require sampling.num_candidates=20")


def validate_rruff_split_manifest(payload: dict[str, Any]) -> None:
    logical_split = str(payload.get("logical_split", ""))
    expected = RRUFF_SPLITS.get(logical_split)
    actual = (payload.get("num_targets"), payload.get("target_indices_sha256"))
    if (
        payload.get("dataset") != "rruff_148_author_exact"
        or payload.get("split") != "test"
        or payload.get("source_manifest_sha256") != RRUFF_SOURCE_MANIFEST_SHA256
        or expected != actual
    ):
        raise ValueError(
            "RRUFF evaluation requires the frozen validation-48 or test-100 manifest"
        )


def validate_rruff_split_path(path: str | Path) -> None:
    payload = json.loads(Path(path).expanduser().resolve().read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("RRUFF target manifest must be a JSON object")
    validate_rruff_split_manifest(payload)


def is_frozen_opxrd_archive(payload: dict[str, Any], *, split: str, nmax: int) -> bool:
    expected = OPXRD_ARCHIVE_SHA256.get((split, nmax))
    return expected is not None and payload.get("archive_sha256") == expected


def validate_opxrd_split_path(path: str | Path, *, split: str, nmax: int) -> None:
    archive = Path(path).expanduser().resolve()
    payload = json.loads(
        archive.with_suffix(".manifest.json").read_text(encoding="utf-8")
    )
    evaluation = payload.get("evaluation") or {}
    if (
        not is_frozen_opxrd_archive(payload, split=split, nmax=int(nmax))
        or payload.get("archive") != archive.name
        or evaluation.get("dataset_class") != "experimental_pxrd"
        or (evaluation.get("split"), evaluation.get("nmax"))
        != (split, int(nmax))
    ):
        raise ValueError(
            "opXRD evaluation requires the frozen archive for this split and nmax"
        )
