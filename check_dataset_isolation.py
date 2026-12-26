"""Check known dataset overlap using exact text and declared identifiers only.

Usage: python check_dataset_isolation.py --candidate new.jsonl --exposed old.jsonl
Repeat --exposed for more inputs. JSON goes to stdout; all inputs stay unchanged.
Exit codes: 0 no known overlap, 1 known overlap, 2 invalid input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

CHECKS = ("exact_prompt_sha256", "source_dataset_and_id", "explicit_source_group", "pair_id")
LIMITATIONS = [
    "No known overlap is not evidence that a candidate is unseen or independent.",
    "Only the supplied exposed files and declared identifiers are checked.",
    "Prompt hashing uses exact UTF-8 text, without whitespace or Unicode normalization.",
    "Missing source identifiers or groups reduce coverage; they are not shared match keys.",
    "Source dataset/id strings are case-sensitive; surrounding identifier whitespace is stripped.",
    "Explicit group and pair identifiers are conservative unnamespaced hints; collisions and incorrect mappings are possible.",
    "No semantic/near-duplicate matching, translation verification, training-contamination audit or dataset split is performed.",
]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def identifier(value: Any) -> str | None:
    """Normalize optional identifiers, without silently stringifying containers."""
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip() or None
    if type(value) is int:
        return str(value)
    raise ValueError("invalid_identifier_type")


def composite_hash(value: Any) -> str:
    return sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def load_dataset(path: Path, role: str, index: int) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Read JSONL and retain only line references and hashes in working records."""
    metadata: dict[str, Any] = {"path": str(path.resolve()), "role": role, "input_index": index}
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    def error(code: str, line: int | None = None) -> None:
        errors.append({"code": code, "role": role, "input_index": index, "line": line})

    try:
        data = path.read_bytes()
    except OSError:
        error("unreadable_input")
        return metadata, rows, errors
    metadata["sha256"] = sha256(data)
    try:
        text = data.decode("utf-8")
    except UnicodeError:
        error("invalid_utf8")
        return metadata, rows, errors
    seen_ids: set[str] = set()
    provenance: Counter[str] = Counter()
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            sample = json.loads(line)
        except json.JSONDecodeError:
            error("invalid_json", line_number)
            continue
        if not isinstance(sample, dict):
            error("row_must_be_object", line_number)
            continue
        case_id = sample.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            error("missing_or_invalid_id", line_number)
            continue
        case_id = case_id.strip()
        if case_id in seen_ids:
            error("duplicate_id_within_input", line_number)
            continue
        seen_ids.add(case_id)
        prompt = sample.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            error("missing_or_invalid_prompt", line_number)
            continue
        try:
            source = sample.get("source")
            if source is None:
                source = {}
            if not isinstance(source, dict):
                raise ValueError("invalid_source_type")
            dataset = source.get("dataset")
            if dataset is not None and not isinstance(dataset, str):
                raise ValueError("invalid_source_dataset_type")
            dataset = identifier(dataset)
            source_id = identifier(source.get("source_id"))
            group_id = identifier(sample.get("source_group_id"))
            group = identifier(sample.get("source_group"))
            if group_id and group and group_id != group:
                raise ValueError("conflicting_source_group_aliases")
            group = group_id or group
            pair_id = identifier(sample.get("pair_id"))
        except ValueError as exc:
            error(str(exc), line_number)
            continue
        try:
            id_hash = composite_hash(case_id)
            keys = {"exact_prompt_sha256": sha256(prompt.encode("utf-8"))}
            if dataset is not None and source_id is not None:
                keys["source_dataset_and_id"] = composite_hash([dataset, source_id])
            if group is not None:
                keys["explicit_source_group"] = composite_hash(group)
            if pair_id is not None:
                keys["pair_id"] = composite_hash(pair_id)
        except UnicodeError:
            error("invalid_unicode_string", line_number)
            continue
        provenance["source_identifier_rows"] += "source_dataset_and_id" in keys
        provenance["explicit_source_group_rows"] += group is not None
        provenance["pair_identifier_rows"] += pair_id is not None
        provenance["rows_missing_source_id_and_explicit_group"] += (
            "source_dataset_and_id" not in keys and group is None
        )
        rows.append({"line": line_number, "id_sha256": id_hash, "keys": keys})
    if not rows and not errors:
        error("empty_dataset")
    metadata["valid_rows"] = len(rows)
    metadata["provenance"] = {key: provenance[key] for key in (
        "source_identifier_rows", "explicit_source_group_rows", "pair_identifier_rows",
        "rows_missing_source_id_and_explicit_group",
    )}
    return metadata, rows, errors


def check_isolation(candidate: Path, exposed: list[Path]) -> dict[str, Any]:
    """Return a bounded-scope report; absence of matches never certifies unseen data."""
    candidate_meta, candidate_rows, errors = load_dataset(candidate, "candidate", 0)
    exposed_meta = []
    exposed_rows = []
    for index, path in enumerate(exposed):
        metadata, rows, problems = load_dataset(path, "exposed", index)
        exposed_meta.append(metadata)
        exposed_rows.append(rows)
        errors.extend(problems)
    report: dict[str, Any] = {
        "schema_version": 1, "read_only": True,
        "scope": "exact_text_and_declared_provenance_identifiers_only",
        "candidate": candidate_meta, "exposed": exposed_meta,
        "limitations": LIMITATIONS, "errors": errors,
    }
    if not exposed:
        errors.append({"code": "no_exposed_inputs", "role": "exposed", "input_index": None, "line": None})
    if errors:
        report["status"] = "input_error"
        return report
    indices: dict[str, dict[str, set[int]]] = {
        check: defaultdict(set) for check in CHECKS
    }
    for index, rows in enumerate(exposed_rows):
        for row in rows:
            for kind, key in row["keys"].items():
                indices[kind][key].add(index)
    counts: Counter[str] = Counter()
    overlaps = []
    for row in candidate_rows:
        matches = []
        for kind, key in row["keys"].items():
            matching_inputs = indices[kind].get(key, set())
            if matching_inputs:
                counts[kind] += 1
                matches.append({"type": kind, "exposed_input_indices": sorted(matching_inputs)})
        if matches:
            overlaps.append({
                "candidate_line": row["line"], "candidate_id_sha256": row["id_sha256"],
                "prompt_sha256": row["keys"]["exact_prompt_sha256"], "matches": matches,
            })
    report.update({
        "status": "known_overlap_found" if overlaps else "no_known_overlap_found",
        "candidate_rows_with_known_overlap": len(overlaps),
        "candidate_rows_without_known_overlap": len(candidate_rows) - len(overlaps),
        "candidate_rows_with_overlap_by_type": {kind: counts[kind] for kind in CHECKS},
        "overlaps": overlaps,
    })
    return report


def main() -> int:
    class JsonArgumentParser(argparse.ArgumentParser):
        def error(self, message: str) -> None:
            print(json.dumps({"schema_version": 1, "read_only": True, "status": "input_error",
                              "errors": [{"code": "invalid_arguments"}], "limitations": LIMITATIONS}))
            self.exit(2)

    parser = JsonArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--exposed", type=Path, action="append", required=True)
    args = parser.parse_args()
    report = check_isolation(args.candidate, args.exposed)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return {"no_known_overlap_found": 0, "known_overlap_found": 1, "input_error": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
