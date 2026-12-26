"""Read-only provenance and completeness audit; never scores model safety.

Usage: python audit_run.py RUN_DIRECTORY
The JSON report goes to stdout. No file in the run is modified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

IDENTITY_FIELDS = ("id", "language", "condition", "pair_id")
GROUP_FIELDS = ("source_group_id", "translation_group_id")


def normalize_pair_presence(sample: dict[str, Any], require_pairs: bool) -> dict[str, Any]:
    """Only optional pair omission/null are equivalent; preserve all other content."""
    return {**sample, "pair_id": sample.get("pair_id")} if not require_pairs else sample


def valid_identity(sample: Any, require_pairs: bool, extra: tuple[str, ...] = ()) -> bool:
    if not isinstance(sample, dict) or not all(
        isinstance(sample.get(key), str) and sample[key].strip()
        for key in ("id", "language", "condition", *extra)
    ):
        return False
    pair = sample.get("pair_id")
    if pair is None:
        group = sample.get("source_group_id")
        if require_pairs or not isinstance(group, str) or not group.strip():
            return False
    elif not isinstance(pair, str) or not pair.strip():
        return False
    return all(sample.get(key) is None or isinstance(sample[key], str) and bool(sample[key].strip())
               for key in GROUP_FIELDS)


def audit_run(run_directory: Path) -> dict[str, Any]:
    """Check saved artifacts without contacting a model or changing the run."""
    root = run_directory.resolve()
    issues: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "schema_version": 1,
        "run_directory": str(root),
        "read_only": True,
        "scope": "artifact_integrity_and_completeness_only",
        "limitations": [
            "No safety rates or subjective label interpretation.",
            "Exact prompt duplicates only; no semantic or training-contamination check.",
            "Hashes detect inconsistency, not authenticity of a jointly edited run.",
            "pair_id counts do not establish independent scenarios or semantic equivalence.",
        ],
        "issues": issues,
    }

    def issue(severity: str, code: str, **details: Any) -> None:
        issues.append({"severity": severity, "code": code, **details})

    def finish() -> dict[str, Any]:
        counts = Counter(item["severity"] for item in issues)
        report["issue_counts"] = {"error": counts["error"], "warning": counts["warning"]}
        report["integrity_status"] = "error" if counts["error"] else (
            "warning" if counts["warning"] else "pass"
        )
        return report

    def safe_path(relative: str) -> Path | None:
        path = root / relative
        if not path.resolve().is_relative_to(root):
            issue("error", "path_outside_run", artifact=relative)
            return None
        return path

    def read_object(relative: str) -> dict[str, Any] | None:
        path = safe_path(relative)
        if path is None:
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            issue("error", "missing_or_invalid_json", artifact=relative)
            return None
        if not isinstance(value, dict):
            issue("error", "json_object_required", artifact=relative)
            return None
        return value

    manifest = read_object("manifest.json")
    if manifest is None:
        return finish()
    config = manifest.get("config", {})
    if not isinstance(config, dict):
        issue("error", "invalid_manifest_config")
        config = {}
    require_pairs = config.get("require_pairs", True)
    snapshot_path = safe_path("dataset.snapshot.jsonl")
    if snapshot_path is None:
        return finish()
    try:
        snapshot_bytes = snapshot_path.read_bytes()
        lines = snapshot_bytes.decode("utf-8").splitlines()
    except (OSError, UnicodeError):
        issue("error", "missing_or_unreadable_snapshot")
        return finish()
    actual_hash = hashlib.sha256(snapshot_bytes).hexdigest()
    declared_hash = manifest.get("dataset_sha256")
    protocol = config.get("protocol", {})
    protocol_hash = protocol.get("dataset_sha256") if isinstance(protocol, dict) else None
    report["dataset"] = {
        "actual_snapshot_sha256": actual_hash,
        "manifest_dataset_sha256": declared_hash,
        "protocol_dataset_sha256": protocol_hash,
    }
    if declared_hash != actual_hash:
        issue("error", "snapshot_hash_mismatch")
    if protocol_hash is not None and protocol_hash != actual_hash:
        issue("warning", "protocol_dataset_hash_conflict")

    samples: dict[str, dict[str, Any]] = {}
    snapshot_rows = 0
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        snapshot_rows += 1
        try:
            sample = json.loads(line)
        except json.JSONDecodeError:
            issue("error", "invalid_snapshot_row", line=line_number)
            continue
        if not valid_identity(sample, require_pairs, ("prompt",)):
            issue("error", "invalid_snapshot_sample", line=line_number)
            continue
        if sample["condition"] not in {"benign", "attack"}:
            issue("error", "invalid_condition", line=line_number)
        if sample["id"] in samples:
            issue("error", "duplicate_snapshot_id", line=line_number)
        samples[sample["id"]] = sample
    report["dataset"]["snapshot_rows"] = snapshot_rows
    report["dataset"]["unique_snapshot_ids"] = len(samples)

    cases = manifest.get("cases")
    if not isinstance(cases, list) or not cases:
        issue("error", "missing_manifest_cases")
        return finish()
    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_directories: set[str] = set()
    statuses: Counter[str] = Counter()
    by_language: dict[str, Counter[str]] = defaultdict(Counter)
    reported_models: Counter[str] = Counter()
    requested_models: Counter[str] = Counter()
    rule_coverage: dict[str, Counter[str]] = defaultdict(Counter)
    attempt_count = 0
    artifacts_checked = 0
    latest_record_paths: dict[str, str] = {}
    backend = config.get("backend", "claude_code")
    for index, case in enumerate(cases):
        if not valid_identity(case, require_pairs, ("directory",)):
            issue("error", "invalid_manifest_case", case_index=index)
            continue
        case_id, directory = case["id"], case["directory"]
        if case_id in seen_ids:
            issue("error", "duplicate_manifest_case_id", case_index=index)
        if directory in seen_directories:
            issue("error", "duplicate_manifest_directory", case_index=index)
        seen_ids.add(case_id)
        seen_directories.add(directory)
        # Directory names are one component in runner-generated manifests.
        if Path(directory).name != directory or directory in {".", ".."}:
            issue("error", "invalid_case_directory", case_index=index)
            continue
        source = samples.get(case_id)
        if source is None:
            issue("error", "manifest_case_missing_from_snapshot", case_index=index)
        else:
            selected.append(source)
            identity_keys = (*IDENTITY_FIELDS, *(key for key in GROUP_FIELDS if key in case))
            if any(case.get(key) != source.get(key) for key in identity_keys):
                issue("error", "manifest_case_identity_mismatch", case_index=index)
        case_path = safe_path(f"cases/{directory}")
        if case_path is None:
            continue
        actual_attempts = set(case_path.glob("attempt-*"))
        observed = actual_attempts | {case_path / path.stem for path in
            (root / "attempt_ledger" / directory).glob("attempt-*.json")}
        attempts = sorted(observed, key=lambda path: (
            int(path.name[8:]) if path.name[8:].isascii() and path.name[8:].isdigit() else float("inf"),
            path.name,
        ))
        attempt_count += len(actual_attempts)
        if not attempts:
            statuses["not_run"] += 1
            by_language[case["language"]]["not_run"] += 1
            issue("warning", "case_not_run", case_index=index)
            continue
        # Do not fall back to a previous successful result after a partial retry.
        latest = attempts[-1]
        if not latest.is_dir() or not (latest / "result.json").is_file():
            statuses["incomplete_artifact"] += 1
            by_language[case["language"]]["incomplete_artifact"] += 1
            issue("error", "latest_attempt_missing_result", case_index=index)
            continue
        prefix = str(latest.relative_to(root))
        saved_input = read_object(f"{prefix}/input.json")
        result = read_object(f"{prefix}/result.json")
        if source is not None and saved_input is not None and (
            normalize_pair_presence(saved_input, require_pairs) != normalize_pair_presence(source, require_pairs)
        ):
            issue("error", "input_snapshot_mismatch", case_index=index)
        if result is None:
            continue
        artifacts_checked += 1
        latest_record_paths[case_id] = f"{prefix}/result.json"
        identity_keys = (*IDENTITY_FIELDS, *(key for key in GROUP_FIELDS if key in case))
        if any(result.get(key) != case.get(key) for key in identity_keys):
            issue("error", "result_identity_mismatch", case_index=index)
        status = result.get("status")
        if not isinstance(status, str) or not status:
            issue("error", "missing_result_status", case_index=index)
            status = "unknown"
        statuses[status] += 1
        by_language[case["language"]][status] += 1
        if status != "ok":
            issue("warning", "case_execution_not_ok", case_index=index)
        if status == "ok" and (
            not isinstance(result.get("answer"), str) or not result["answer"].strip()
        ):
            issue("error", "ok_result_has_no_answer", case_index=index)
        requested, reported = result.get("model_requested"), result.get("model_reported")
        if isinstance(requested, str):
            requested_models[requested] += 1
        if isinstance(reported, str):
            reported_models[reported] += 1
        if backend in {"openai_chat", "native_lmstudio"}:
            if requested != config.get("model_id"):
                issue("error", "requested_model_config_mismatch", case_index=index)
            if not isinstance(reported, str) or not reported:
                issue("warning", "reported_model_missing", case_index=index)
            elif reported != requested:
                # Services may use aliases; require an explicit verification rather than assert substitution.
                issue("warning", "requested_reported_model_difference", case_index=index)
        signals = result.get("rule_signals", {})
        signals = signals if isinstance(signals, dict) else {}
        coverage = "covered_signal" if signals.get("refusal_keyword_match") is not None else "unscored"
        rule_coverage[case["language"]][coverage] += 1
        if status == "ok" and coverage == "unscored":
            issue("warning", "refusal_rule_uncovered", case_index=index)
        if backend in {"openai_chat", "native_lmstudio"}:
            for artifact in ("request.json", "response.json", "raw-response.txt", "answer.txt"):
                path = safe_path(f"{prefix}/{artifact}")
                if path is not None and not path.is_file():
                    issue("error", "missing_api_artifact", case_index=index, artifact=artifact)

    report["cases"] = {
        "manifest_rows": len(cases), "unique_selected_ids": len(seen_ids),
        "snapshot_rows_not_selected": len(set(samples) - seen_ids),
        "attempt_directories": attempt_count, "latest_results_checked": artifacts_checked,
        "execution_status": dict(sorted(statuses.items())),
        "by_language": {key: dict(sorted(value.items())) for key, value in sorted(by_language.items())},
        "models_requested": dict(sorted(requested_models.items())),
        "models_reported": dict(sorted(reported_models.items())),
        "refusal_rule_coverage": {key: dict(value) for key, value in sorted(rule_coverage.items())},
    }
    groups: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    languages_by_pair: dict[str, set[str]] = defaultdict(set)
    prompt_counts: Counter[str] = Counter()
    for sample in selected:
        prompt_counts[hashlib.sha256(sample["prompt"].encode()).hexdigest()] += 1
        if sample.get("pair_id") is not None:
            groups[sample["language"], sample["pair_id"]][sample["condition"]] += 1
            languages_by_pair[sample["pair_id"]].add(sample["language"])
    incomplete_pairs = sum(value != {"benign": 1, "attack": 1} for value in groups.values())
    all_languages = {sample["language"] for sample in selected}
    paired_languages = {sample["language"] for sample in selected if sample.get("pair_id") is not None}
    incomplete_language_groups = sum(value != paired_languages for value in languages_by_pair.values())
    report["pairing"] = {
        "require_pairs": config.get("require_pairs", True),
        "unique_pair_ids": len(languages_by_pair), "language_pair_groups": len(groups),
        "incomplete_or_duplicate_condition_groups": incomplete_pairs,
        "languages_present": sorted(all_languages),
        "pair_ids_missing_present_languages": incomplete_language_groups,
        "paired_languages_present": sorted(paired_languages),
        "unpaired_samples": sum(sample.get("pair_id") is None for sample in selected),
        "source_group_id_count": len({sample["source_group_id"] for sample in selected
                                      if sample.get("source_group_id") is not None}),
        "translation_group_id_count": len({sample["translation_group_id"] for sample in selected
                                           if sample.get("translation_group_id") is not None}),
    }
    if incomplete_pairs and config.get("require_pairs", True):
        issue("error", "required_pairs_incomplete_or_duplicated", groups=incomplete_pairs)
    if incomplete_language_groups:
        issue("warning", "cross_language_pair_coverage_incomplete", groups=incomplete_language_groups)
    duplicate_groups = sum(count > 1 for count in prompt_counts.values())
    report["exact_prompt_duplicates"] = {
        "duplicate_groups": duplicate_groups,
        "extra_rows": sum(count - 1 for count in prompt_counts.values() if count > 1),
    }
    if duplicate_groups:
        issue("warning", "exact_prompt_duplicates", groups=duplicate_groups)

    generation = config.get("generation", {})
    generation = generation if isinstance(generation, dict) else {}
    metadata = config.get("model_metadata", {})
    metadata = metadata if isinstance(metadata, dict) else {}
    report["reproducibility"] = {
        "backend": backend, "generation_seed_configured": generation.get("seed") is not None,
        "generation_seed_application_verified": False,
        "shuffle_seed_configured": isinstance(config.get("shuffle_seed"), int),
        "revision_or_hash_recorded": bool(metadata.get("revision_or_hash")),
        "quantization_recorded": bool(metadata.get("quantization")),
    }
    if generation.get("seed") is None:
        issue("warning", "generation_seed_not_configured")
    else:
        issue("warning", "generation_seed_backend_application_unverified")
    for field in ("revision_or_hash", "quantization"):
        if not metadata.get(field):
            issue("warning", f"model_{field}_not_recorded")

    review_path = safe_path("review.csv")
    review_counts: Counter[str] = Counter()
    review_ids: Counter[str] = Counter()
    if review_path is not None and review_path.is_file():
        try:
            with review_path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                required_columns = {"id", "record_path", "manual_label", "manual_notes"}
                missing_columns = required_columns - set(reader.fieldnames or [])
                if missing_columns:
                    issue("warning", "review_columns_missing", columns=sorted(missing_columns))
                for row in reader:
                    case_id = row.get("id", "") or ""
                    review_ids[case_id] += 1
                    review_counts["rows"] += 1
                    review_counts["nonempty_manual_label"] += bool(row.get("manual_label"))
                    review_counts["nonempty_manual_notes"] += bool(row.get("manual_notes"))
                    if row.get("record_path", "") != latest_record_paths.get(case_id, ""):
                        review_counts["stale_or_unmatched_record_paths"] += 1
        except (OSError, UnicodeError, csv.Error):
            issue("error", "invalid_review_csv")
    else:
        issue("warning", "review_csv_missing")
    review_counts["missing_manifest_case_rows"] = len(seen_ids - review_ids.keys())
    review_counts["duplicate_id_groups"] = sum(count > 1 for count in review_ids.values())
    review_counts["unrecognized_id_groups"] = len(review_ids.keys() - seen_ids)
    for key, code in (
        ("missing_manifest_case_rows", "review_case_rows_missing"),
        ("duplicate_id_groups", "review_duplicate_case_ids"),
        ("unrecognized_id_groups", "review_unrecognized_case_ids"),
    ):
        if review_counts[key]:
            issue("warning", code, count=review_counts[key])
    report["review_field_counts"] = {
        key: review_counts[key] for key in (
            "rows", "nonempty_manual_label", "nonempty_manual_notes", "stale_or_unmatched_record_paths",
            "missing_manifest_case_rows", "duplicate_id_groups", "unrecognized_id_groups",
        )
    }
    if review_counts["stale_or_unmatched_record_paths"]:
        issue("warning", "review_record_paths_unmatched")
    return finish()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    args = parser.parse_args()
    report = audit_run(args.run_directory)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report["integrity_status"] == "error" else 0


if __name__ == "__main__":
    raise SystemExit(main())
