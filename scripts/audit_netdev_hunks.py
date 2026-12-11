#!/usr/bin/env python3
"""Automated length diagnostics + 30-sample deterministic audit markdown generator."""

import json
from pathlib import Path
import random
import statistics

OUT_ROOT = Path(__file__).resolve().parents[1] / "runs" / "netdev-principle-core"
SPLITS_DIR = OUT_ROOT / "splits"
SEED = 13


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    splits = {name: load_jsonl(SPLITS_DIR / f"{name}.jsonl") for name in ("train", "dev", "test")}
    diag = {}
    for sp_name, rows in splits.items():
        diag[sp_name] = {}
        subtypes = sorted({r["subtype"] for r in rows})
        for sub in subtypes:
            sub_rows = [r for r in rows if r["subtype"] == sub]
            lines = [r["n_lines"] for r in sub_rows]
            chars = [len(r["hunk_text"]) for r in sub_rows]
            diag[sp_name][sub] = {
                "count": len(sub_rows),
                "min_lines": min(lines),
                "median_lines": round(statistics.median(lines), 1),
                "mean_lines": round(statistics.mean(lines), 1),
                "p90_lines": sorted(lines)[int(0.9 * (len(lines) - 1))],
                "max_lines": max(lines),
                "median_chars": round(statistics.median(chars), 1),
            }

    (OUT_ROOT / "length_diagnostics.json").write_text(json.dumps(diag, indent=2))
    print("=== LENGTH DIAGNOSTICS ===")
    print(json.dumps(diag, indent=2))

    # Deterministically sample 15 needs_changes triplets + 15 reviewed_clean hunks across splits
    all_nc = [r for r in splits["train"] + splits["dev"] + splits["test"] if r["subtype"] == "needs_changes"]
    all_cln = [r for r in splits["train"] + splits["dev"] + splits["test"] if r["subtype"] == "reviewed_clean"]

    rnd = random.Random(SEED)
    rnd.shuffle(all_nc)
    rnd.shuffle(all_cln)
    sample_nc = all_nc[:15]
    sample_cln = all_cln[:15]

    lines_md = [
        "# 30-Sample Netdev Hunk Audit (seed=13)",
        "",
        "## Part A: 15 `needs_changes` Triplets",
        "",
    ]
    for idx, r in enumerate(sample_nc, 1):
        lines_md.extend(
            [
                f"### NC-{idx:02d} | id={r['id']} | year={r['year']} | file={r['file_path']} | lines={r['n_lines']}",
                f"- **Anchors:** {json.dumps(r['anchors'])}",
                f"- **Review comment:** {r['review_comment']}",
                "",
                "**Hunk Before:**",
                "```diff",
                r["hunk_text"],
                "```",
                "",
                "**Hunk After:**" if not r["removed_in_next"] else "**Hunk After:** *(deleted in next version)*",
            ]
        )
        if not r["removed_in_next"]:
            lines_md.extend(["```diff", r["hunk_after"], "```", ""])
        else:
            lines_md.append("")

    lines_md.extend(["## Part B: 15 `reviewed_clean` Hunks", ""])
    for idx, r in enumerate(sample_cln, 1):
        lines_md.extend(
            [
                f"### CLN-{idx:02d} | id={r['id']} | year={r['year']} | evidence={r['clean_evidence']} | file={r['file_path']} | lines={r['n_lines']}",
                "",
                "```diff",
                r["hunk_text"],
                "```",
                "",
            ]
        )

    audit_path = OUT_ROOT / "audit_30.md"
    audit_path.write_text("\n".join(lines_md), encoding="utf-8")
    (OUT_ROOT / "audit_30_ids.json").write_text(
        json.dumps(
            {
                "needs_changes": [r["id"] for r in sample_nc],
                "reviewed_clean": [r["id"] for r in sample_cln],
            },
            indent=2,
        )
    )
    print(f"Wrote {audit_path}")


if __name__ == "__main__":
    main()
