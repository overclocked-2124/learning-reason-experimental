#!/usr/bin/env python3
"""Evidence-first collection of pre-2020 netdev review examples (no training).

Instead of sampling patches by Patchwork status and hoping a review exists, this
screens a random pool and keeps only patches where a script can prove the evidence:

  lgtm           accepted patch + a third-party `Reviewed-by:` tag written by the
                 tagger themself in a reply to that exact patch version.
  needs_changes  patch version N + a third-party inline reply that asks for a code
                 change under quoted `+` lines of N, + a later version N+1 by the
                 same author in which the quoted line is gone or rewritten.

Everything is deterministic (seeded) and cached under runs/netdev-evidence-first-50/raw.
"""
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1] / "runs" / "netdev-evidence-first-50"
RAW = ROOT / "raw"
API = "https://patchwork.ozlabs.org/api/1.2"
PROJECT = 7
WINDOW = ("2019-11-01T00:00:00", "2019-11-15T00:00:00")  # patches under review
LATER_END = "2019-12-20T00:00:00"                         # where later versions may appear
SEED = 13
QUOTA = 25
MAX_SCREEN = 400
BATCH = 24

NETWORK_PATH = re.compile(
    r"^(?:net/|drivers/net/|include/(?:net|linux|uapi)/|kernel/bpf/|"
    r"tools/(?:lib/bpf/|testing/selftests/(?:net|bpf)/)|Documentation/networking/)")
SOURCE_FILE = re.compile(r"\.(?:c|h|S|rs|py|sh)$")
BOT = re.compile(r"bot|robot|syzbot|patchwork|kbuild|0-day|intel\.com.*lkp|lkp@", re.I)
REVIEWED_BY = re.compile(r"^Reviewed-by:\s*(.+?)\s*<([^<>\s]+)>\s*$", re.I | re.M)
CHANGE_REQUEST = re.compile(
    r"\b(?:please|must|should|need(?:s)? to|have to|could you|can you|can we|"
    r"you(?:'ll| will) need to|instead|rather than|don't|do not|shouldn't|why not)\b"
    r"|\b(?:wrong|incorrect|missing|broken|regression|leak(?:s|ed)?|bug|race|"
    r"unnecessary|redundant|not needed|needless|overflow|null|uninitiali[sz]ed)\b", re.I)
PROCESS_OR_STYLE = re.compile(
    r"\b(?:resend|resubmit|rebase|cover letter|subject|signed.off.by|numbering|"
    r"checkpatch|typo|whitespace|indentation|changelog|commit (?:message|log)|"
    r"description|formatting|reverse christmas tree|coding style|line wrap|"
    r"spelling|grammar|capitali[sz]|net-next is closed|tree is closed|fixes tag)\b", re.I)
SKIP_TITLE = re.compile(r"\b(?:revert|merge|pull request|iproute2|RFC)\b", re.I)
PREFIX = re.compile(r"^\s*(?:\[[^\]]*\]\s*)+")


def fetch(url, as_json=True):
    req = Request(url, headers={"Accept": "application/json", "User-Agent": "LearningReason-Evidence/1"})
    for i in range(5):
        try:
            with urlopen(req, timeout=30) as r:
                body = r.read().decode("utf-8", "replace")
                return (json.loads(body), r.headers) if as_json else body
        except HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or i == 4:
                raise
        except (TimeoutError, URLError):
            if i == 4:
                raise
        sleep(2 ** i)


def cached(name, url):
    path = RAW / name
    if path.exists():
        return json.loads(path.read_text())
    data, _ = fetch(url)
    path.write_text(json.dumps(data))
    return data


def list_patches():
    path = RAW / "list.json"
    if path.exists():
        return json.loads(path.read_text())
    rows, url = [], (f"{API}/patches/?project={PROJECT}&since={WINDOW[0]}&before={LATER_END}"
                     f"&per_page=100&order=date")
    while url:
        page, headers = fetch(url)
        for r in page:
            rows.append({"id": r["id"], "name": r["name"], "state": r["state"], "date": r["date"],
                         "msgid": r["msgid"], "submitter": r["submitter"]["id"],
                         "email": r["submitter"]["email"], "name_sub": r["submitter"]["name"],
                         "version": (r["series"][0]["version"] if r["series"] else None),
                         "series": (r["series"][0]["id"] if r["series"] else None),
                         "url": r["url"], "web_url": r["web_url"]})
        m = re.search(r'<([^>]+)>;\s*rel="next"', headers.get("Link", ""))
        url = m.group(1) if m else None
    path.write_text(json.dumps(rows))
    return rows


def norm_title(name):
    return re.sub(r"\s+", " ", PREFIX.sub("", name)).strip().lower()


def comments(pid):
    return cached(f"c-{pid}.json", f"{API}/patches/{pid}/comments/")


def detail(pid):
    return cached(f"d-{pid}.json", f"{API}/patches/{pid}/")


def added_lines(diff):
    """{file: [stripped added lines]} for a unified diff."""
    out, cur = {}, None
    for line in diff.splitlines():
        if line.startswith("+++ b/"):
            cur = line[6:]
            out.setdefault(cur, [])
        elif cur and line.startswith("+") and not line.startswith("+++"):
            out[cur].append(re.sub(r"\s+", " ", line[1:]).strip())
    return out


def is_third_party(c, patch):
    sub = c["submitter"]
    return ((sub.get("email") or "").lower() != (patch["email"] or "").lower()
            and not BOT.search((sub.get("name") or "") + " " + (sub.get("email") or "")))


def reviewed_by(patch, cmts):
    """Reviewed-by tags the reviewer wrote themself, outside quoted text."""
    found = []
    for c in cmts:
        if not is_third_party(c, patch):
            continue
        body = "\n".join(l for l in c["content"].splitlines() if not l.lstrip().startswith(">"))
        for name, email in REVIEWED_BY.findall(body):
            if email.lower() == (c["submitter"].get("email") or "").lower():
                found.append({"reviewer": name, "email": email, "comment": c["id"], "date": c["date"]})
    return found


def inline_requests(patch, cmts):
    """Third-party replies sitting directly under quoted `+` lines of the patch."""
    out = []
    for c in cmts:
        if not is_third_party(c, patch):
            continue
        quote, reply = [], []
        blocks = []
        for line in c["content"].splitlines():
            if re.match(r">\s?[^>]", line) or line.strip() == ">":
                if reply:
                    blocks.append((quote, reply))
                    quote, reply = [], []
                quote.append(re.sub(r"^>\s?", "", line))
            elif line.startswith(">>"):
                continue
            elif line.strip():
                if line.startswith("-- ") or line.startswith("Thanks") or line.startswith("On "):
                    continue
                reply.append(line.strip())
        if reply:
            blocks.append((quote, reply))
        for q, r in blocks:
            anchors = [re.sub(r"\s+", " ", l[1:]).strip() for l in q
                       if l.startswith("+") and not l.startswith("+++")]
            anchors = [a for a in anchors if len(a) >= 12]
            text = " ".join(r)
            if anchors and len(text) >= 20:
                out.append({"comment": c["id"], "reviewer": c["submitter"].get("name"),
                            "anchors": anchors[-4:], "reply": text[:1500]})
    return out


def judge_lgtm(row):
    cm = comments(row["id"])
    tags = reviewed_by(row, cm)
    if not tags:
        return None, "no_third_party_reviewed_by"
    d = detail(row["id"])
    files = added_lines(d["diff"])
    net_src = [f for f in files if NETWORK_PATH.match(f) and SOURCE_FILE.search(f)]
    if not net_src:
        return None, "no_network_source_diff"
    if sum(len(files[f]) for f in net_src) < 3:
        return None, "trivial_diff"
    return {"label": "lgtm", "patch": row["id"], "title": row["name"], "web_url": row["web_url"],
            "state": row["state"], "version": row["version"], "evidence": tags,
            "files": net_src, "diff": d["diff"]}, "ok"


def later_version(row, by_sub):
    key = norm_title(row["name"])
    best = None
    for o in by_sub.get(row["submitter"], []):
        if o["id"] == row["id"] or o["date"] <= row["date"]:
            continue
        if (o["version"] or 1) <= (row["version"] or 1):
            continue
        t = norm_title(o["name"])
        if t == key or SequenceMatcher(None, t, key).ratio() >= 0.9:
            if best is None or o["date"] < best["date"]:
                best = o
    return best


def judge_needs_changes(row, by_sub):
    if SKIP_TITLE.search(row["name"]):
        return None, "excluded_title"
    nxt = later_version(row, by_sub)
    if not nxt:
        return None, "no_later_version"
    cm = comments(row["id"])
    reqs = inline_requests(row, cm)
    if not reqs:
        return None, "no_inline_reply_under_patch_code"
    reqs = [r for r in reqs if CHANGE_REQUEST.search(r["reply"])]
    if not reqs:
        return None, "no_change_request_wording"
    reqs = [r for r in reqs if not PROCESS_OR_STYLE.search(r["reply"])]
    if not reqs:
        return None, "process_or_style_only"
    old, new = detail(row["id"]), detail(nxt["id"])
    old_add = {l for ls in added_lines(old["diff"]).values() for l in ls}
    new_add = {l for ls in added_lines(new["diff"]).values() for l in ls}
    if not any(NETWORK_PATH.match(f) and SOURCE_FILE.search(f) for f in added_lines(old["diff"])):
        return None, "no_network_source_diff"
    linked = []
    for r in reqs:
        genuine = [a for a in r["anchors"] if a in old_add]
        if not genuine:
            continue
        changed = [a for a in genuine if a not in new_add]
        if changed:
            linked.append({**r, "anchors": changed})
    if not linked:
        return None, "quoted_code_not_found_or_not_changed_in_next_version"
    return {"label": "needs_changes", "patch": row["id"], "title": row["name"],
            "web_url": row["web_url"], "state": row["state"], "version": row["version"],
            "next_patch": nxt["id"], "next_title": nxt["name"], "next_state": nxt["state"],
            "evidence": linked, "diff": old["diff"], "next_diff": new["diff"]}, "ok"


def screen(pool, judge, quota):
    kept, funnel, screened = [], Counter(), 0
    for i in range(0, min(len(pool), MAX_SCREEN), BATCH):
        if len(kept) >= quota:
            break
        batch = pool[i:i + BATCH]
        with ThreadPoolExecutor(6) as ex:
            results = list(ex.map(judge, batch))
        for ex_, why in results:
            screened += 1
            funnel[why] += 1
            if ex_ and len(kept) < quota:
                kept.append(ex_)
        print(f"  screened {screened}, kept {len(kept)}", file=sys.stderr, flush=True)
    return kept, funnel, screened


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    rows = list_patches()
    by_sub = {}
    for r in rows:
        by_sub.setdefault(r["submitter"], []).append(r)
    in_window = [r for r in rows if r["date"][:19] < WINDOW[1]]
    rnd = random.Random(SEED)
    accepted = [r for r in in_window if r["state"] == "accepted" and not SKIP_TITLE.search(r["name"])]
    revised = [r for r in in_window if r["state"] in ("changes-requested", "superseded")]
    rnd.shuffle(accepted)
    rnd.shuffle(revised)
    print(f"listed {len(rows)}; window {len(in_window)}; accepted {len(accepted)}; "
          f"changes-requested/superseded {len(revised)}", file=sys.stderr)

    print("LGTM path", file=sys.stderr)
    lgtm, f1, s1 = screen(accepted, judge_lgtm, QUOTA)
    print("Needs-changes path", file=sys.stderr)
    nc, f2, s2 = screen(revised, lambda r: judge_needs_changes(r, by_sub), QUOTA)

    examples = lgtm + nc
    with (ROOT / "examples.jsonl").open("w") as f:
        for e in examples:
            f.write(json.dumps(e) + "\n")
    summary = {
        "collected": len(examples), "lgtm": len(lgtm), "needs_changes": len(nc),
        "lgtm_screened": s1, "lgtm_funnel": dict(f1),
        "needs_changes_screened": s2, "needs_changes_funnel": dict(f2),
        "window": WINDOW, "later_versions_until": LATER_END, "seed": SEED,
        "listed_patches": len(rows),
        "note": "Yield is per patch screened from a random pool of the stated status; "
                "labels are script-derived evidence, not human-verified.",
    }
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
