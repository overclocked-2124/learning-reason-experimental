#!/usr/bin/env python3
"""Extract provisional Java rule-verdict pairs from the Tufano ICSE'21 release."""

import argparse
import csv
import difflib
import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

SOURCE_URL = "https://zenodo.org/records/5896840"
SPLITS = (("test", "test"), ("val", "development"), ("train", "train"))
ACTION = re.compile(
    r"\b(?:should|must|need(?:s|ed)? to|please|(?:can|could|would) we|"
    r"consider|use|add|remove|replace|change|avoid|prefer|check|"
    r"make|return|throw|move|handle|close|drop|delete|ensure|"
    r"unnecessary|redundant|unused|missing|incorrect|fails?|leaks?)\b",
    re.I,
)
STYLE = re.compile(
    r"\b(?:style[ -]nit|typo|whitespace|indentation|trailing space|"
    r"spelling|line wrap|rename|naming|javadoc|copyright|license header)\b",
    re.I,
)
SAFETY_SCOPE = re.compile(
    r"\b(?:exploit\w*|CVE-\d|vulnerabilit\w*|injection|authentication bypass|"
    r"authorization bypass|path traversal|credential\w*|password\w*|secret key)\b",
    re.I,
)
RESOURCE = re.compile(
    r"\b(?:try.with.resources|resource leak|close\w*|cleanup|clean\s+up|"
    r"dispose\w*|release\w*|shut\s?down)\b",
    re.I,
)
RESOURCE_OBJECT = re.compile(
    r"\b(?:resource\w*|stream\w*|reader\w*|writer\w*|socket\w*|"
    r"connection\w*|file\w*|handle\w*|finally|close\w*\s*\()",
    re.I,
)
CLEANUP = re.compile(r"\.(?:close|release|dispose|shutdown)\s*\(|\bfinally\s*\{|\btry\s*\(")
TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[A-Za-z_$][\w$]*|\d+|[^\s]')
JAVA_METHOD = re.compile(r"[\w$]+\s*\([^;{}]*\)[^;{}]*\{", re.S)
MARK = re.compile(r"\b(START|END)\b")


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalized_code(code):
    return " ".join(TOKEN.findall(code))


def review_anchor(before, marked):
    markers = list(MARK.finditer(marked))
    if len(markers) != 2 or [m.group() for m in markers] != ["START", "END"]:
        return None
    if normalized_code(MARK.sub("", marked)) != normalized_code(before):
        return None
    return tuple(marked.count("\n", 0, m.start()) for m in markers)


def local_edits(before, after, anchor):
    old_lines, new_lines = before.splitlines(), after.splitlines()
    matcher = difflib.SequenceMatcher(
        a=[normalized_code(line) for line in old_lines],
        b=[normalized_code(line) for line in new_lines],
        autojunk=False,
    )
    edits = [op for op in matcher.get_opcodes() if op[0] != "equal"]
    if not edits or sum(a2 - a1 + b2 - b1 for _, a1, a2, b1, b2 in edits) > 45:
        return None
    start, end = anchor
    near = [op for op in edits if op[1] <= end + 1 and op[2] >= start - 1]
    if not near:
        return None
    removed = "\n".join(line for _, i, j, _, _ in near for line in old_lines[i:j])
    added = "\n".join(line for _, _, _, i, j in near for line in new_lines[i:j])
    if not re.search(r"[\w$]", removed + added):
        return None
    return removed, added


def edit_signal(comment, removed, added):
    signal = set(TOKEN.findall(added)) - set(TOKEN.findall(removed))
    lost = set(TOKEN.findall(removed)) - set(TOKEN.findall(added))
    text = comment.lower()
    nearby = removed + "\n" + added
    cleanup_requested = RESOURCE.search(comment) and RESOURCE_OBJECT.search(comment + "\n" + nearby)
    if cleanup_requested and CLEANUP.search(added) and (
        "finally" in signal or "try" in signal or {"close", "release", "dispose", "shutdown"} & signal
    ):
        return "resource_cleanup"
    if "null" in text and "null" in signal and re.search(r"\bif\s*\(|==|!=", added):
        if not re.search(r"\b(?:remove|redundant|unnecessary|never null)\b", text):
            return "null_check"
    for visibility in ("private", "protected", "public", "final"):
        if visibility in signal and re.search(
            rf"\b(?:make|should be|can be|declare|set|mark|use)\b[^.\n]{{0,75}}\b{visibility}\b",
            text,
        ):
            return "declaration_policy"
    if {"catch", "throw"} & signal and re.search(r"\b(?:exception|catch|throw|rethrow)\b", text):
        return "error_handling"
    if "return" in signal and re.search(r"\b(?:return|early exit)\b", text):
        return "return_behavior"
    references = set(re.findall(r"\b([A-Za-z_$][\w$]*)\s*\(", comment))
    if re.search(r"\b(?:use|prefer|replace|call)\b", text) and references & signal:
        return "requested_call_added"
    if re.search(r"\b(?:remove|delete|drop|unused|redundant|unnecessary)\b", text) and references & lost:
        return "requested_call_removed"
    if cleanup_requested:
        return "resource_related_edit"
    return "review_anchor_overlap"


def qualify(row):
    before, after, comment = (row[key].strip("\n\r") for key in ("before", "after", "comment"))
    if len(comment) < 12 or len(comment) > 600 or not ACTION.search(comment):
        return "non_actionable", None
    if STYLE.search(comment):
        return "style_or_documentation", None
    if SAFETY_SCOPE.search(comment):
        return "outside_scope", None
    if any(len(code) > 8000 or not JAVA_METHOD.search(code) for code in (before, after)):
        return "missing_or_oversize_method", None
    if normalized_code(before) == normalized_code(after):
        return "unchanged", None
    # Preserve the original leading lines until the annotated location has been checked.
    anchor = review_anchor(row["before"], row["before_marked"])
    edits = local_edits(row["before"], row["after"], anchor) if anchor is not None else None
    if edits is None:
        return "edit_does_not_match_location", None
    return "kept", {
        "rule": comment.strip(),
        "old_code": before,
        "revised_code": after,
        "signal": edit_signal(comment, *edits),
        "old_review_lines": [line + 1 for line in anchor],
    }


def upstream_rows(archive, split):
    suffix = f"/datasets/raw_data_splitted/{split}.csv"
    members = [name for name in archive.namelist() if name.endswith(suffix)]
    if len(members) != 1:
        raise ValueError(f"Expected one archive member ending in {suffix}")
    with archive.open(members[0]) as raw:
        yield from csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", newline=""))


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def model_examples(pairs):
    for pair in pairs:
        for code, version, verdict in (
            (pair["old_code"], "reviewed", "violated"),
            (pair["revised_code"], "revised", "satisfied"),
        ):
            yield {
                "group_id": pair["id"],
                "version": version,
                "input": {"language": "java", "rule": pair["rule"], "candidate_code": code},
                "target": {"verdict": verdict, "label_status": "heuristic"},
            }


def extract(source, out):
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    previously_reserved = set()
    stats = {}
    with zipfile.ZipFile(source) as archive:
        # Reserve all upstream evaluation methods, including rows that fail extraction.
        # Process the test fold first so exact overlaps are kept on the evaluation side.
        for upstream, split in SPLITS:
            counts, signals = Counter(), Counter()
            pairs = []
            this_split = set()
            for ordinal, row in enumerate(upstream_rows(archive, upstream), start=1):
                counts["source_rows"] += 1
                versions = {digest(normalized_code(row[field])) for field in ("before", "after")}
                this_split.update(versions)
                disposition, pair = qualify(row)
                if pair is None:
                    counts[disposition] += 1
                    continue
                if versions & previously_reserved:
                    counts["cross_split_exact_code_overlap"] += 1
                    continue
                key = (tuple(sorted(versions)), " ".join(pair["rule"].lower().split()))
                if key in seen:
                    counts["duplicate_pair_and_review"] += 1
                    continue
                seen.add(key)
                counts["kept"] += 1
                signals[pair["signal"]] += 1
                pairs.append(pair | {
                    "id": f"tufano-icse21:{upstream}:{ordinal}",
                    "source": {"release": SOURCE_URL, "upstream_split": upstream, "csv_row": ordinal},
                    "label_status": "heuristic",
                })
            previously_reserved.update(this_split)
            signals = dict(sorted(signals.items()))
            matched = [pair for pair in pairs if pair["signal"] not in {"review_anchor_overlap", "resource_related_edit"}]
            write_jsonl(out / f"{split}-triplets.jsonl", pairs)
            write_jsonl(out / f"{split}-examples.jsonl", model_examples(pairs))
            write_jsonl(out / f"{split}-edit-signal-examples.jsonl", model_examples(matched))
            stats[split] = {
                "upstream_split": upstream,
                "rows": dict(counts),
                "signals": signals,
                "examples": 2 * len(pairs),
                "examples_with_requested_edit_signal": 2 * len(matched),
            }
    hashes = {
        file.name: hashlib.sha256(file.read_bytes()).hexdigest()
        for file in sorted(out.glob("*.jsonl"))
    }
    report = {
        "source": SOURCE_URL,
        "source_archive_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "split_policy": "Upstream splits with normalized exact-code overlap removed, evaluation first.",
        "labels": {
            "reviewed": "violated",
            "revised": "satisfied",
            "status": "Heuristic supervision from real reviews and subsequent edits.",
        },
        "limitations": [
            "Published rows contain no repository, commit, or per-review date metadata.",
            "Evaluation folds do not establish repository-disjoint or pre-2020 generalization.",
            "Exact code overlap is screened. Near-duplicate code can remain.",
            "The review text can contain patch-specific clues. A follow-up edit can be unrelated or partial.",
            "Insufficient-evidence and inapplicable labels require separate evidence.",
        ],
        "splits": stats,
        "output_sha256": hashes,
    }
    (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Original replication ZIP from Zenodo")
    parser.add_argument("output", type=Path, help="Directory for extracted data and manifest")
    args = parser.parse_args()
    extract(args.archive, args.output)


if __name__ == "__main__":
    main()
