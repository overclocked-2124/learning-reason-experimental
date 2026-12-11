#!/usr/bin/env python3
"""Two-pass extraction of netdev hunk triplets and clean hunks from lore git mirrors.

Pass 1: Stream commit logs + batched `git cat-file --batch` across epochs 0..4 in parallel
        into per-epoch SQLite DBs, then merge into runs/netdev-principle-core/pass1.sqlite.
Pass 2: Reconstruct exact hunk triplets (hunk_before, review_comment, hunk_after),
        untouched sibling hunks, and reviewed_clean hunks, deduplicate, and write strict
        temporal + group-disjoint Train (<2020), Dev (2020-2021), Test (>=2022) splits.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from difflib import SequenceMatcher
import email
from email import policy
from email.header import decode_header
from email.parser import BytesHeaderParser
from email.utils import parseaddr, parsedate_to_datetime
import hashlib
import json
from pathlib import Path
import random
import re
import sqlite3
import subprocess
import sys
import threading
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
LORE_ROOT = REPO_ROOT / "data" / "generated" / "lore-netdev"
OUT_ROOT = REPO_ROOT / "runs" / "netdev-principle-core"
SPLITS_DIR = OUT_ROOT / "splits"
EPOCHS = (0, 1, 2, 3, 4)
SEED = 13

NETWORK_C_H = re.compile(
    r"^(?:net/|drivers/net/|include/(?:net|linux|uapi)/|kernel/bpf/|"
    r"tools/(?:lib/bpf/|testing/selftests/(?:net|bpf)/)).*\.(?:c|h)$"
)
DIFF_FILE_B_RE = re.compile(r"(?m)^\+\+\+ b/([^\r\n]+)")
BOT_RE = re.compile(
    r"(?:bot\b|robot|syzbot|patchwork|kbuild|0-day|lkp@|netdev-bot|bpf-bot|test-robot|"
    r"noreply|no-reply|kernelci|lkft)",
    re.I,
)
SKIP_SUBJECT_RE = re.compile(
    r"(?:\b(?:revert|pull request|iproute2|RFC)\b|\[(?:[^\]]*\b(?:GIT|PULL|RFC)\b[^\]]*)\])",
    re.I,
)
COVER_SUBJECT_RE = re.compile(r"\[[^\]]*\b0+/\d+\b[^\]]*\]")
VERSION_IN_BRACKET_RE = re.compile(r"\bv(\d+)\b", re.I)
LEADING_BRACKETS_RE = re.compile(r"^\s*(?:\[[^\]]*\]\s*)+")
MSGID_BRACKET_RE = re.compile(r"<([^<>\s]+)>")

REVIEWED_BY_LINE_RE = re.compile(r"(?im)^Reviewed-by:\s*[^<\r\n]*<([^<>\s]+)>\s*$")
APPLIED_LINE_RE = re.compile(r"(?im)^(?:thanks[.,! ]+|thank you[.,! ]+)?(?:applied|queued)\b")
INLINE_PLUS_QUOTE_RE = re.compile(r"(?m)^>\s?\+(?!\+\+)")

CHANGE_REQUEST_RE = re.compile(
    r"\b(?:please|must|should|need(?:s)? to|have to|could you|can you|can we|"
    r"you(?:'ll| will) need to|instead|rather than|don't|do not|shouldn't|why not|"
    r"better to|prefer|avoid|missing|wrong|incorrect|broken|regression|leak(?:s|ed|ing)?|"
    r"bug|race|racy|deadlock|unnecessary|redundant|not needed|needless|overflow|underflow|"
    r"null|deref\w*|uninitiali[sz]ed|out of bounds|use after free|double free|fail(?:s|ed|ure)?)\b",
    re.I,
)
SOFT_APPROVAL_RE = re.compile(
    r"\b(?:should be ok|looks good|lgtm|fine by me|seems fine|no objection|makes sense to me)\b",
    re.I,
)
CONTRAST_AFTER_APPROVAL_RE = re.compile(r"\b(?:but|however|though|except)\b", re.I)
STYLE_OR_PROCESS_RE = re.compile(
    r"\b(?:resend|resubmit|rebase|cover letter|subject line|signed[- ]off[- ]by|"
    r"patch numbering|checkpatch|typo|typos|whitespace|indentation|changelog|"
    r"commit (?:message|log)|description|formatting|reverse christmas[- ]tree|"
    r"coding style|line wrap|spelling|grammar|capitali[sz]|net-next is closed|"
    r"tree is closed|fixes tag|curly braces?|single[- ]line statement|80 char|column limit)\b",
    re.I,
)
HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")


def decode_mime_header(val: str | None) -> str:
    if not val:
        return ""
    s = str(val)
    try:
        chunks = decode_header(s)
    except Exception:
        return s.strip()
    parts = []
    for chunk, enc in chunks:
        if isinstance(chunk, bytes):
            try:
                parts.append(chunk.decode(enc or "utf-8", errors="replace"))
            except LookupError:
                parts.append(chunk.decode("utf-8", errors="replace"))
        else:
            parts.append(str(chunk))
    return "".join(parts).strip()


def extract_msgids(val: str | None) -> list[str]:
    if not val:
        return []
    s = str(val)
    found = [m.lower() for m in MSGID_BRACKET_RE.findall(s)]
    if found:
        return found
    cleaned = s.strip().strip("<>").lower()
    return [cleaned] if cleaned and "@" in cleaned else []


def parse_version_and_norm_title(subject: str) -> tuple[int, str]:
    m = LEADING_BRACKETS_RE.match(subject)
    version = 1
    if m:
        vm = VERSION_IN_BRACKET_RE.search(m.group(0))
        if vm:
            version = int(vm.group(1))
    norm = re.sub(r"\s+", " ", LEADING_BRACKETS_RE.sub("", subject)).strip().lower()
    return version, norm


def parse_date_ts(date_hdr: str | None, commit_ts: int) -> int:
    if not date_hdr:
        return commit_ts
    try:
        dt = parsedate_to_datetime(str(date_hdr))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        ts = int(dt.timestamp())
        if abs(ts - commit_ts) <= 30 * 86400:
            return ts
    except Exception:
        pass
    return commit_ts


def decode_email_text_fast(raw_bytes: bytes) -> tuple[dict, str]:
    """Parse headers quickly; decode full MIME only if encoded/multipart."""
    sep_idx = raw_bytes.find(b"\r\n\r\n")
    sep_len = 4
    n_idx = raw_bytes.find(b"\n\n")
    if n_idx != -1 and (sep_idx == -1 or n_idx < sep_idx):
        sep_idx = n_idx
        sep_len = 2

    hdr_bytes = raw_bytes if sep_idx == -1 else raw_bytes[:sep_idx]
    body_bytes = b"" if sep_idx == -1 else raw_bytes[sep_idx + sep_len :]
    hdrs = BytesHeaderParser(policy=policy.compat32).parsebytes(hdr_bytes)

    cte = str(hdrs.get("Content-Transfer-Encoding") or "").strip().lower()
    ctype = str(hdrs.get("Content-Type") or "").strip().lower()
    need_mime = ("multipart" in ctype) or (cte in ("base64", "quoted-printable"))

    if not need_mime:
        charset = "utf-8"
        cm = re.search(r'charset="?([A-Za-z0-9._-]+)"?', ctype)
        if cm:
            charset = cm.group(1)
        try:
            body_text = body_bytes.decode(charset, errors="replace")
        except LookupError:
            body_text = body_bytes.decode("utf-8", errors="replace")
        return hdrs, body_text

    msg = email.message_from_bytes(raw_bytes, policy=policy.default)
    parts = []
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_maintype() != "text":
                continue
            if part.get_content_subtype() not in ("plain", "x-diff", "x-patch"):
                continue
            try:
                parts.append(part.get_content())
            except Exception:
                payload = part.get_payload(decode=True)
                if payload:
                    parts.append(payload.decode("utf-8", errors="replace"))
    else:
        try:
            c = msg.get_content()
            if isinstance(c, str):
                parts.append(c)
        except Exception:
            payload = msg.get_payload(decode=True)
            if payload:
                parts.append(payload.decode("utf-8", errors="replace"))
    return hdrs, "\n".join(parts)


def stream_cat_file_batch(git_dir: Path, items: list[tuple]):
    """Yield (item, raw_bytes) by streaming blob SHAs through one git cat-file --batch."""
    if not items:
        return
    proc = subprocess.Popen(
        ["git", "--git-dir", str(git_dir), "cat-file", "--batch"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    def feeder():
        assert proc.stdin is not None
        try:
            buf = []
            for it in items:
                buf.append(it[0].encode("ascii") + b"\n")
                if len(buf) >= 1000:
                    proc.stdin.write(b"".join(buf))
                    buf.clear()
            if buf:
                proc.stdin.write(b"".join(buf))
            proc.stdin.flush()
        except BrokenPipeError:
            pass
        finally:
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass

    t = threading.Thread(target=feeder, daemon=True)
    t.start()
    assert proc.stdout is not None
    try:
        for it in items:
            hdr = proc.stdout.readline()
            if not hdr:
                break
            hdr_str = hdr.decode("ascii", errors="replace").strip()
            parts = hdr_str.split()
            if len(parts) < 3 or parts[1] == "missing":
                yield it, None
                continue
            size = int(parts[2])
            data = proc.stdout.read(size)
            proc.stdout.read(1)  # trailing LF
            yield it, data
    finally:
        t.join(timeout=5)
        proc.stdout.close()
        proc.wait()


def process_epoch_pass1(epoch: int, force: bool = False) -> dict:
    """Stream commits and index patches + flagged replies into an epoch SQLite DB."""
    t0 = time.perf_counter()
    git_dir = LORE_ROOT / f"{epoch}.git"
    db_path = OUT_ROOT / f"pass1_epoch_{epoch}.sqlite"
    done_flag = OUT_ROOT / f"pass1_epoch_{epoch}.done.json"

    if done_flag.exists() and db_path.exists() and not force:
        return json.loads(done_flag.read_text())

    if db_path.exists():
        db_path.unlink()

    # Step A: stream commit log to gather (blob_sha, commit_ts) for path 'm'
    log_proc = subprocess.Popen(
        [
            "git",
            "--git-dir",
            str(git_dir),
            "log",
            "--all",
            "--raw",
            "--no-abbrev",
            "--no-renames",
            "--format=COMMIT %H %ct",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        bufsize=1 << 20,
    )
    items = []
    seen_blobs = set()
    cur_ts = 0
    total_commits = 0
    assert log_proc.stdout is not None
    for line in log_proc.stdout:
        if line.startswith("COMMIT "):
            total_commits += 1
            cur_ts = int(line.rsplit(" ", 1)[1])
        elif line.startswith(":"):
            tab_idx = line.find("\t")
            if tab_idx == -1:
                continue
            path = line[tab_idx + 1 :].strip()
            if path != "m":
                continue
            meta = line[:tab_idx].split()
            if len(meta) < 5:
                continue
            status = meta[4]
            blob_sha = meta[3]
            if status.startswith("D") or blob_sha == "0000000000000000000000000000000000000000":
                continue
            if blob_sha not in seen_blobs:
                seen_blobs.add(blob_sha)
                items.append((blob_sha, cur_ts))
    log_proc.wait()
    if log_proc.returncode != 0:
        err = log_proc.stderr.read() if log_proc.stderr else ""
        raise RuntimeError(f"git log failed on epoch {epoch}: {err}")

    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute(
        """
        CREATE TABLE messages (
            epoch INTEGER NOT NULL,
            blob_sha TEXT NOT NULL,
            msg_id TEXT NOT NULL,
            in_reply_to TEXT NOT NULL,
            ref_ids TEXT NOT NULL,
            from_email TEXT NOT NULL,
            from_name TEXT NOT NULL,
            subject TEXT NOT NULL,
            norm_title TEXT NOT NULL,
            version INTEGER NOT NULL,
            date_ts INTEGER NOT NULL,
            year INTEGER NOT NULL,
            is_patch INTEGER NOT NULL,
            has_reviewed_by INTEGER NOT NULL,
            has_applied INTEGER NOT NULL,
            has_inline_quote INTEGER NOT NULL
        )
        """
    )

    stats = Counter()
    batch = []
    for (blob_sha, commit_ts), raw_bytes in stream_cat_file_batch(git_dir, items):
        if raw_bytes is None:
            stats["missing_blob"] += 1
            continue
        stats["emails_read"] += 1
        try:
            hdrs, body = decode_email_text_fast(raw_bytes)
            msg_ids = extract_msgids(hdrs.get("Message-ID") or hdrs.get("Message-Id"))
            if not msg_ids:
                stats["no_msgid"] += 1
                continue
            msg_id = msg_ids[0]

            from_name_raw, from_email_raw = parseaddr(decode_mime_header(hdrs.get("From")))
            from_email = (from_email_raw or "").strip().lower()
            from_name = (from_name_raw or "").strip()
            if not from_email:
                stats["no_from"] += 1
                continue
            if BOT_RE.search(from_name + " " + from_email):
                stats["bots_skipped"] += 1
                continue

            subject = decode_mime_header(hdrs.get("Subject"))
            if not subject:
                stats["no_subject"] += 1
                continue

            irt_list = extract_msgids(hdrs.get("In-Reply-To"))
            in_reply_to = irt_list[0] if irt_list else ""
            refs = extract_msgids(hdrs.get("References"))[-3:]
            ref_ids = " ".join(refs)

            date_ts = parse_date_ts(hdrs.get("Date"), commit_ts)
            year = datetime.fromtimestamp(date_ts, tz=timezone.utc).year
        except Exception:
            stats["parse_error"] += 1
            continue

        is_re = subject.lstrip().lower().startswith("re:")
        is_patch = 0
        version = 1
        norm_title = ""

        if (
            not is_re
            and not COVER_SUBJECT_RE.search(subject)
            and not SKIP_SUBJECT_RE.search(subject)
            and "diff --git " in body
        ):
            files = DIFF_FILE_B_RE.findall(body)
            if any(NETWORK_C_H.match(f.strip()) for f in files):
                is_patch = 1
                version, norm_title = parse_version_and_norm_title(subject)

        has_reviewed_by = 0
        has_applied = 0
        has_inline_quote = 0

        if not is_patch and (in_reply_to or refs):
            # Extract unquoted lines for Reviewed-by and Applied checks
            unquoted_lines = [
                ln for ln in body.splitlines() if not ln.lstrip().startswith(">")
            ]
            unquoted_text = "\n".join(unquoted_lines)

            for rb_email in REVIEWED_BY_LINE_RE.findall(unquoted_text):
                if rb_email.strip().lower() == from_email:
                    has_reviewed_by = 1
                    break

            non_empty_unquoted = [
                ln.strip()
                for ln in unquoted_lines
                if ln.strip()
                and not ln.strip().startswith("On ")
                and not ln.strip().startswith("--")
            ]
            short_unquoted = "\n".join(non_empty_unquoted)
            if len(non_empty_unquoted) <= 6 and len(short_unquoted) <= 400:
                if APPLIED_LINE_RE.search(short_unquoted):
                    has_applied = 1

            # Check for quoted '+' line followed by unquoted non-trivial reply text
            if INLINE_PLUS_QUOTE_RE.search(body):
                saw_plus = False
                for ln in body.splitlines():
                    if re.match(r"^>\s?\+(?!\+\+)", ln):
                        saw_plus = True
                    elif saw_plus and ln.strip() and not ln.lstrip().startswith(">"):
                        st = ln.strip()
                        if not st.startswith("-- ") and not re.match(r"^On .+ wrote:$", st):
                            has_inline_quote = 1
                            break

        if is_patch or has_reviewed_by or has_applied or has_inline_quote:
            if is_patch:
                stats["patches_kept"] += 1
            else:
                stats["replies_kept"] += 1
            batch.append(
                (
                    epoch,
                    blob_sha,
                    msg_id,
                    in_reply_to,
                    ref_ids,
                    from_email,
                    from_name,
                    subject,
                    norm_title,
                    version,
                    date_ts,
                    year,
                    is_patch,
                    has_reviewed_by,
                    has_applied,
                    has_inline_quote,
                )
            )
            if len(batch) >= 5000:
                conn.executemany(
                    "INSERT INTO messages VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    batch,
                )
                batch.clear()

    if batch:
        conn.executemany(
            "INSERT INTO messages VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", batch
        )
    conn.commit()
    conn.close()

    res = {
        "epoch": epoch,
        "commits": total_commits,
        "unique_m_blobs": len(items),
        "seconds": round(time.perf_counter() - t0, 2),
        "stats": dict(stats),
    }
    done_flag.write_text(json.dumps(res, indent=2))
    return res


def merge_pass1_dbs(force: bool = False) -> Path:
    merged_path = OUT_ROOT / "pass1.sqlite"
    merged_flag = OUT_ROOT / "pass1_merged.done.json"
    if merged_flag.exists() and merged_path.exists() and not force:
        return merged_path

    t0 = time.perf_counter()
    if merged_path.exists():
        merged_path.unlink()
    conn = sqlite3.connect(str(merged_path))
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute(
        """
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            epoch INTEGER NOT NULL,
            blob_sha TEXT NOT NULL,
            msg_id TEXT NOT NULL,
            in_reply_to TEXT NOT NULL,
            ref_ids TEXT NOT NULL,
            from_email TEXT NOT NULL,
            from_name TEXT NOT NULL,
            subject TEXT NOT NULL,
            norm_title TEXT NOT NULL,
            version INTEGER NOT NULL,
            date_ts INTEGER NOT NULL,
            year INTEGER NOT NULL,
            is_patch INTEGER NOT NULL,
            has_reviewed_by INTEGER NOT NULL,
            has_applied INTEGER NOT NULL,
            has_inline_quote INTEGER NOT NULL
        )
        """
    )

    for ep in EPOCHS:
        ep_db = OUT_ROOT / f"pass1_epoch_{ep}.sqlite"
        conn.execute(f"ATTACH DATABASE '{ep_db}' AS epdb")
        conn.execute(
            """
            INSERT INTO messages (
                epoch, blob_sha, msg_id, in_reply_to, ref_ids, from_email, from_name,
                subject, norm_title, version, date_ts, year, is_patch,
                has_reviewed_by, has_applied, has_inline_quote
            )
            SELECT
                epoch, blob_sha, msg_id, in_reply_to, ref_ids, from_email, from_name,
                subject, norm_title, version, date_ts, year, is_patch,
                has_reviewed_by, has_applied, has_inline_quote
            FROM epdb.messages
            """
        )
        conn.commit()
        conn.execute("DETACH DATABASE epdb")

    conn.execute("CREATE INDEX idx_msg_id ON messages(msg_id)")
    conn.execute("CREATE INDEX idx_in_reply_to ON messages(in_reply_to)")
    conn.execute("CREATE INDEX idx_patch_series ON messages(is_patch, from_email, norm_title)")
    conn.commit()
    total_rows = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    total_patches = conn.execute("SELECT COUNT(*) FROM messages WHERE is_patch=1").fetchone()[0]
    total_replies = conn.execute("SELECT COUNT(*) FROM messages WHERE is_patch=0").fetchone()[0]
    conn.close()

    info = {
        "total_rows": total_rows,
        "total_patches": total_patches,
        "total_replies": total_replies,
        "merge_seconds": round(time.perf_counter() - t0, 2),
    }
    merged_flag.write_text(json.dumps(info, indent=2))
    print(f"[Pass 1 merge] {info}", flush=True)
    return merged_path


def decode_full_email_text(raw_bytes: bytes) -> str:
    msg = email.message_from_bytes(raw_bytes, policy=policy.default)
    parts = []
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_maintype() != "text":
                continue
            if part.get_content_subtype() not in ("plain", "x-diff", "x-patch"):
                continue
            try:
                parts.append(part.get_content())
            except Exception:
                payload = part.get_payload(decode=True)
                if payload:
                    parts.append(payload.decode("utf-8", errors="replace"))
    else:
        try:
            c = msg.get_content()
            if isinstance(c, str):
                parts.append(c)
        except Exception:
            payload = msg.get_payload(decode=True)
            if payload:
                parts.append(payload.decode("utf-8", errors="replace"))
    return "\n".join(parts)


def parse_unified_diff_hunks(body: str) -> list[dict]:
    """Extract structured per-file hunks using exact @@ line counts."""
    lines = body.splitlines()
    hunks = []
    cur_file = None
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        if ln.startswith("diff --git "):
            cur_file = None
            i += 1
            continue
        if ln.startswith("--- a/") or ln.startswith("--- /dev/null"):
            i += 1
            continue
        if ln.startswith("+++ b/"):
            cur_file = ln[6:].strip()
            i += 1
            continue
        if ln.startswith("+++ /dev/null"):
            cur_file = None
            i += 1
            continue

        if cur_file and NETWORK_C_H.match(cur_file):
            hm = HUNK_HEADER_RE.match(ln)
            if hm:
                old_rem = int(hm.group(2)) if hm.group(2) is not None else 1
                new_rem = int(hm.group(4)) if hm.group(4) is not None else 1
                func_ctx = hm.group(5).strip()
                header_line = ln
                body_lines = []
                added = []
                removed = []
                ctx = []
                i += 1
                while i < n and (old_rem > 0 or new_rem > 0):
                    hl = lines[i]
                    if hl.startswith("diff --git ") or hl.startswith("@@ "):
                        break
                    if hl.startswith("+"):
                        new_rem -= 1
                        body_lines.append(hl)
                        norm_l = re.sub(r"\s+", " ", hl[1:]).strip()
                        if norm_l:
                            added.append(norm_l)
                    elif hl.startswith("-"):
                        old_rem -= 1
                        body_lines.append(hl)
                        norm_l = re.sub(r"\s+", " ", hl[1:]).strip()
                        if norm_l:
                            removed.append(norm_l)
                    elif hl.startswith("\\"):
                        body_lines.append(hl)
                    else:
                        # Context line (or mail-stripped blank context line)
                        old_rem -= 1
                        new_rem -= 1
                        norm_hl = hl if hl.startswith(" ") else (" " + hl)
                        body_lines.append(norm_hl)
                        norm_l = re.sub(r"\s+", " ", hl[1:] if hl.startswith(" ") else hl).strip()
                        if norm_l:
                            ctx.append(norm_l)
                    i += 1

                if 3 <= len(body_lines) <= 120 and (added or removed):
                    hunk_text = header_line + "\n" + "\n".join(body_lines)
                    hunks.append(
                        {
                            "file_path": cur_file,
                            "hunk_header": header_line,
                            "func_ctx": func_ctx,
                            "hunk_text": hunk_text,
                            "norm_body_hash": hashlib.sha1(
                                re.sub(r"\s+", " ", "\n".join(body_lines)).strip().encode("utf-8")
                            ).hexdigest()[:16],
                            "added": added,
                            "removed": removed,
                            "context": ctx,
                            "n_lines": len(body_lines),
                        }
                    )
                continue
        i += 1
    return hunks


def parse_inline_blocks(body: str) -> list[dict]:
    """Extract (quoted_plus_anchors, all_quoted_code_lines, cleaned_reply_text) blocks."""
    blocks = []
    quote, reply = [], []
    in_sig = False
    for raw_ln in body.splitlines():
        if raw_ln.strip() == "--":
            in_sig = True
        if in_sig:
            continue
        if re.match(r"^>\s?[^>]", raw_ln) or raw_ln.strip() == ">":
            if reply:
                blocks.append((quote, reply))
                quote, reply = [], []
            quote.append(re.sub(r"^>\s?", "", raw_ln))
        elif raw_ln.lstrip().startswith(">"):
            continue
        else:
            st = raw_ln.strip()
            if not st:
                continue
            if re.match(r"^On .+ wrote:$", st):
                continue
            if re.match(r"^Reviewed-by:|^Acked-by:|^Tested-by:|^Signed-off-by:", st, re.I):
                continue
            reply.append(st)
    if reply:
        blocks.append((quote, reply))

    out = []
    for q, r in blocks:
        plus_anchors = []
        all_quoted = []
        for ql in q:
            if ql.startswith("+") and not ql.startswith("+++"):
                norm_l = re.sub(r"\s+", " ", ql[1:]).strip()
                if len(norm_l) >= 12:
                    plus_anchors.append(norm_l)
                    all_quoted.append(norm_l)
            elif ql.startswith("-") and not ql.startswith("---"):
                norm_l = re.sub(r"\s+", " ", ql[1:]).strip()
                if len(norm_l) >= 12:
                    all_quoted.append(norm_l)
            else:
                norm_l = re.sub(r"\s+", " ", ql).strip()
                if len(norm_l) >= 12:
                    all_quoted.append(norm_l)

        text = " ".join(r)
        text = re.sub(r"^(?:Hi|Hello|Hey)\s+[\w.-]+[,!:]?\s+", "", text, flags=re.I)
        text = re.sub(r"\s+(?:Thanks|Thank you|Regards|Best)[.! ]*$", "", text, flags=re.I).strip()
        if plus_anchors and len(text) >= 25:
            out.append(
                {
                    "plus_anchors": plus_anchors[-6:],
                    "all_quoted": all_quoted,
                    "reply": text[:1500],
                }
            )
    return out


def is_valid_change_request(text: str) -> tuple[bool, str]:
    if SOFT_APPROVAL_RE.search(text) and not CONTRAST_AFTER_APPROVAL_RE.search(text):
        return False, "soft_approval_false_positive"
    if not CHANGE_REQUEST_RE.search(text):
        return False, "no_change_request_wording"
    if STYLE_OR_PROCESS_RE.search(text):
        return False, "style_or_process_only"
    return True, "ok"


def get_subsystem(file_path: str) -> str:
    parts = file_path.split("/")
    if len(parts) >= 3:
        return "/".join(parts[:3]) if parts[0] == "drivers" else "/".join(parts[:2])
    return parts[0]


def fetch_texts_for_ids(conn: sqlite3.Connection, row_ids: set[int]) -> dict[int, str]:
    """Fetch and decode full email text for selected message row IDs via batched cat-file."""
    if not row_ids:
        return {}
    by_epoch = defaultdict(list)
    id_list = sorted(row_ids)
    for start in range(0, len(id_list), 5000):
        chunk = id_list[start : start + 5000]
        qmarks = ",".join("?" * len(chunk))
        for rid, ep, sha in conn.execute(
            f"SELECT id, epoch, blob_sha FROM messages WHERE id IN ({qmarks})", chunk
        ):
            by_epoch[ep].append((sha, rid))

    texts = {}
    for ep, items in sorted(by_epoch.items()):
        git_dir = LORE_ROOT / f"{ep}.git"
        for (sha, rid), raw_bytes in stream_cat_file_batch(git_dir, items):
            if raw_bytes is not None:
                try:
                    _, body = decode_email_text_fast(raw_bytes)
                    texts[rid] = body
                except Exception:
                    pass
    return texts


def find_matching_after_hunk(h_before: dict, next_hunks_for_file: list[dict]) -> dict | None:
    if not next_hunks_for_file:
        return None
    b_lines = set(h_before["context"] + h_before["added"] + h_before["removed"])
    best = None
    best_score = 0.0
    for h2 in next_hunks_for_file:
        score = 0.0
        if h_before["func_ctx"] and h2["func_ctx"] == h_before["func_ctx"]:
            score += 2.0
        h2_lines = set(h2["context"] + h2["added"] + h2["removed"])
        if b_lines and h2_lines:
            overlap = len(b_lines & h2_lines) / max(1, min(len(b_lines), len(h2_lines)))
            score += 3.0 * overlap
        else:
            score += SequenceMatcher(None, h_before["hunk_text"][:800], h2["hunk_text"][:800]).ratio()
        if score > best_score:
            best_score = score
            best = h2
    return best if best_score >= 1.0 else None


def run_pass2(merged_db: Path):
    t0 = time.perf_counter()
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(merged_db))
    conn.row_factory = sqlite3.Row

    # Load index metadata into memory (~few hundred thousand compact tuples)
    print("[Pass 2] Loading message index from SQLite...", flush=True)
    patches_by_id = {}
    patches_by_msgid = {}
    series_index = defaultdict(list)

    for row in conn.execute(
        """
        SELECT id, epoch, blob_sha, msg_id, from_email, norm_title, version, date_ts, year
        FROM messages WHERE is_patch=1
        """
    ):
        d = {
            "id": row["id"],
            "epoch": row["epoch"],
            "msg_id": row["msg_id"],
            "from_email": row["from_email"],
            "norm_title": row["norm_title"],
            "version": row["version"],
            "date_ts": row["date_ts"],
            "year": row["year"],
        }
        patches_by_id[row["id"]] = d
        patches_by_msgid.setdefault(row["msg_id"], d)
        if row["norm_title"]:
            series_index[(row["from_email"], row["norm_title"])].append(d)

    for key in series_index:
        series_index[key].sort(key=lambda x: (x["date_ts"], x["version"]))

    # Map replies to patches
    replies_inline = defaultdict(list)
    replies_clean_rb = defaultdict(list)
    replies_clean_app = defaultdict(list)
    all_reply_rows = {}

    for row in conn.execute(
        """
        SELECT id, in_reply_to, ref_ids, from_email, from_name, date_ts,
               has_reviewed_by, has_applied, has_inline_quote
        FROM messages WHERE is_patch=0
        """
    ):
        targets = []
        if row["in_reply_to"] in patches_by_msgid:
            targets.append(patches_by_msgid[row["in_reply_to"]])
        else:
            for ref in row["ref_ids"].split():
                if ref in patches_by_msgid:
                    targets.append(patches_by_msgid[ref])
                    break
        if not targets:
            continue
        p = targets[0]
        if row["from_email"] == p["from_email"]:
            continue
        if row["date_ts"] < p["date_ts"] - 3600:
            continue
        rd = {
            "id": row["id"],
            "from_email": row["from_email"],
            "from_name": row["from_name"],
            "date_ts": row["date_ts"],
            "has_reviewed_by": row["has_reviewed_by"],
            "has_applied": row["has_applied"],
            "has_inline_quote": row["has_inline_quote"],
        }
        all_reply_rows[row["id"]] = rd
        pid = p["id"]
        if row["has_inline_quote"]:
            replies_inline[pid].append(rd)
        if row["has_reviewed_by"]:
            replies_clean_rb[pid].append(rd)
        if row["has_applied"]:
            replies_clean_app[pid].append(rd)

    # Identify candidate (patch_k, reply, patch_next) triples for needs_changes
    nc_candidates = []
    funnel = Counter()
    for pid, reps in replies_inline.items():
        pk = patches_by_id[pid]
        series = series_index.get((pk["from_email"], pk["norm_title"]), [])
        # Find next versions after pk
        later_vers = [
            p2
            for p2 in series
            if p2["id"] != pid
            and p2["version"] > pk["version"]
            and pk["date_ts"] < p2["date_ts"] <= pk["date_ts"] + 45 * 86400
        ]
        if not later_vers:
            funnel["inline_reply_no_later_version"] += 1
            continue

        valid_pairs = []
        for rep in reps:
            nxt = next((p2 for p2 in later_vers if rep["date_ts"] < p2["date_ts"]), None)
            if nxt is not None:
                valid_pairs.append((rep, nxt))
        if not valid_pairs:
            funnel["inline_reply_after_next_version"] += 1
            continue
        nc_candidates.append((pk, valid_pairs))

    # Identify clean patch candidates (no later version within 45d, no inline replies, not a next_patch of nc)
    used_next_ids = {nxt["id"] for _, pairs in nc_candidates for _, nxt in pairs}
    clean_rb_patches = []
    clean_app_patches = []
    for pid, pk in patches_by_id.items():
        if pid in replies_inline or pid in used_next_ids:
            continue
        series = series_index.get((pk["from_email"], pk["norm_title"]), [])
        has_later = any(
            p2["id"] != pid
            and p2["version"] > pk["version"]
            and pk["date_ts"] < p2["date_ts"] <= pk["date_ts"] + 45 * 86400
            for p2 in series
        )
        if has_later:
            continue
        if pid in replies_clean_rb:
            clean_rb_patches.append((pk, "reviewed_by"))
        elif pid in replies_clean_app:
            clean_app_patches.append((pk, "applied_no_objection"))

    print(
        f"[Pass 2] nc_candidate_patches={len(nc_candidates)}, "
        f"clean_rb_patches={len(clean_rb_patches)}, clean_app_patches={len(clean_app_patches)}",
        flush=True,
    )

    # Fetch texts for all nc_candidates first so we know exact per-year counts for clean balancing
    nc_fetch_ids = set()
    for pk, pairs in nc_candidates:
        nc_fetch_ids.add(pk["id"])
        for rep, nxt in pairs:
            nc_fetch_ids.add(rep["id"])
            nc_fetch_ids.add(nxt["id"])

    print(f"[Pass 2] Fetching {len(nc_fetch_ids)} emails for needs_changes candidates...", flush=True)
    texts = fetch_texts_for_ids(conn, nc_fetch_ids)

    hunk_cache = {}

    def get_hunks(pid: int) -> list[dict]:
        if pid not in hunk_cache:
            txt = texts.get(pid, "")
            hunk_cache[pid] = parse_unified_diff_hunks(txt) if txt else []
        return hunk_cache[pid]

    raw_records = []
    nc_by_year = Counter()
    pair_seq = 0

    for pk, pairs in nc_candidates:
        hunks_k = get_hunks(pk["id"])
        if not hunks_k:
            funnel["nc_patch_no_valid_hunks"] += 1
            continue

        # Collect all quoted lines from ALL replies to pk to exclude commented sibling hunks
        all_quoted_to_pk = set()
        parsed_replies = []
        for rep, nxt in pairs:
            rtxt = texts.get(rep["id"], "")
            blocks = parse_inline_blocks(rtxt)
            for b in blocks:
                all_quoted_to_pk.update(b["all_quoted"])
            parsed_replies.append((rep, nxt, blocks))

        group_id = hashlib.sha1(
            f"{pk['from_email']}|{pk['norm_title']}".encode("utf-8")
        ).hexdigest()[:16]

        emitted_hunk_keys = set()
        patch_produced_nc = False
        chosen_nxt_for_siblings = None

        for rep, nxt, blocks in parsed_replies:
            if not blocks:
                funnel["reply_no_inline_plus_blocks"] += 1
                continue
            hunks_next = get_hunks(nxt["id"])
            next_added_by_file = defaultdict(set)
            next_hunks_by_file = defaultdict(list)
            for h2 in hunks_next:
                next_added_by_file[h2["file_path"]].update(h2["added"])
                next_hunks_by_file[h2["file_path"]].append(h2)

            for blk in blocks:
                ok, why = is_valid_change_request(blk["reply"])
                if not ok:
                    funnel[why] += 1
                    continue

                matched_hunk = None
                changed_anchors = []
                for hk in hunks_k:
                    hk_added = set(hk["added"])
                    hits = [a for a in blk["plus_anchors"] if a in hk_added]
                    if not hits:
                        continue
                    nxt_added = next_added_by_file.get(hk["file_path"], set())
                    changed = [a for a in hits if a not in nxt_added]
                    if changed:
                        matched_hunk = hk
                        changed_anchors = changed
                        break

                if matched_hunk is None:
                    funnel["anchor_not_found_or_unchanged"] += 1
                    continue

                hkey = (pk["id"], matched_hunk["file_path"], matched_hunk["norm_body_hash"])
                if hkey in emitted_hunk_keys:
                    funnel["duplicate_hunk_in_patch"] += 1
                    continue
                emitted_hunk_keys.add(hkey)

                h_after = find_matching_after_hunk(
                    matched_hunk, next_hunks_by_file.get(matched_hunk["file_path"], [])
                )
                removed_in_next = h_after is None
                hunk_after_text = "" if h_after is None else h_after["hunk_text"]
                pair_seq += 1
                pair_id = f"pair_{pair_seq:07d}"
                subsys = get_subsystem(matched_hunk["file_path"])

                funnel["needs_changes_emitted"] += 1
                patch_produced_nc = True
                chosen_nxt_for_siblings = nxt
                nc_by_year[pk["year"]] += 1

                raw_records.append(
                    {
                        "id": f"nc_{pair_seq:07d}",
                        "pair_id": pair_id,
                        "label": 1,
                        "subtype": "needs_changes",
                        "clean_evidence": None,
                        "hunk_text": matched_hunk["hunk_text"],
                        "hunk_after": hunk_after_text,
                        "removed_in_next": removed_in_next,
                        "norm_body_hash": matched_hunk["norm_body_hash"],
                        "review_comment": blk["reply"],
                        "anchors": changed_anchors,
                        "file_path": matched_hunk["file_path"],
                        "subsystem": subsys,
                        "n_lines": matched_hunk["n_lines"],
                        "date_ts": pk["date_ts"],
                        "year": pk["year"],
                        "group_id": group_id,
                        "patch_id": pk["id"],
                        "next_patch_id": nxt["id"],
                        "reply_id": rep["id"],
                        "epoch": pk["epoch"],
                    }
                )

                if h_after is not None and h_after["norm_body_hash"] != matched_hunk["norm_body_hash"]:
                    funnel["paired_fixed_emitted"] += 1
                    raw_records.append(
                        {
                            "id": f"pf_{pair_seq:07d}",
                            "pair_id": pair_id,
                            "label": 0,
                            "subtype": "paired_fixed",
                            "clean_evidence": "paired_fix",
                            "hunk_text": h_after["hunk_text"],
                            "hunk_after": "",
                            "removed_in_next": False,
                            "norm_body_hash": h_after["norm_body_hash"],
                            "review_comment": "",
                            "anchors": [],
                            "file_path": h_after["file_path"],
                            "subsystem": get_subsystem(h_after["file_path"]),
                            "n_lines": h_after["n_lines"],
                            "date_ts": pk["date_ts"],
                            "year": pk["year"],
                            "group_id": group_id,
                            "patch_id": nxt["id"],
                            "next_patch_id": None,
                            "reply_id": rep["id"],
                            "epoch": nxt["epoch"],
                        }
                    )

        # Untouched siblings for within-patch localization
        if patch_produced_nc and chosen_nxt_for_siblings is not None:
            nxt_hunks = get_hunks(chosen_nxt_for_siblings["id"])
            nxt_sigs = {(h2["file_path"], h2["norm_body_hash"]) for h2 in nxt_hunks}
            sib_count = 0
            for hk in hunks_k:
                if sib_count >= 2:
                    break
                if (pk["id"], hk["file_path"], hk["norm_body_hash"]) in emitted_hunk_keys:
                    continue
                if (hk["file_path"], hk["norm_body_hash"]) not in nxt_sigs:
                    continue
                hk_lines = set(hk["added"] + hk["removed"] + hk["context"])
                if hk_lines & all_quoted_to_pk:
                    continue
                sib_count += 1
                funnel["untouched_sibling_emitted"] += 1
                raw_records.append(
                    {
                        "id": f"sib_{pk['id']}_{sib_count}",
                        "pair_id": None,
                        "label": 0,
                        "subtype": "untouched_sibling",
                        "clean_evidence": "untouched_sibling",
                        "hunk_text": hk["hunk_text"],
                        "hunk_after": "",
                        "removed_in_next": False,
                        "norm_body_hash": hk["norm_body_hash"],
                        "review_comment": "",
                        "anchors": [],
                        "file_path": hk["file_path"],
                        "subsystem": get_subsystem(hk["file_path"]),
                        "n_lines": hk["n_lines"],
                        "date_ts": pk["date_ts"],
                        "year": pk["year"],
                        "group_id": group_id,
                        "patch_id": pk["id"],
                        "next_patch_id": chosen_nxt_for_siblings["id"],
                        "reply_id": None,
                        "epoch": pk["epoch"],
                    }
                )

    print(f"[Pass 2] needs_changes by year: {dict(sorted(nc_by_year.items()))}", flush=True)

    # Now select clean patches per year, preferring Reviewed-by first, capped ~2.5x patches/year
    rnd = random.Random(SEED)
    clean_by_year = defaultdict(lambda: {"rb": [], "app": []})
    for pk, ev in clean_rb_patches:
        clean_by_year[pk["year"]]["rb"].append((pk, ev))
    for pk, ev in clean_app_patches:
        clean_by_year[pk["year"]]["app"].append((pk, ev))

    selected_clean = []
    for yr in sorted(set(nc_by_year.keys()) | set(clean_by_year.keys())):
        target_hunks = max(20, int(nc_by_year[yr] * 1.5))
        # ~1.5 hunks per patch average, oversample candidates slightly to ensure target after hunk filtering
        target_patches = max(30, int(target_hunks * 1.2))
        rb_list = clean_by_year[yr]["rb"]
        app_list = clean_by_year[yr]["app"]
        rnd.shuffle(rb_list)
        rnd.shuffle(app_list)
        combined = rb_list + app_list
        selected_clean.append((yr, target_hunks, combined[:target_patches]))

    clean_fetch_ids = {pk["id"] for _, _, cands in selected_clean for pk, _ in cands}
    print(f"[Pass 2] Fetching {len(clean_fetch_ids)} clean candidate patches...", flush=True)
    clean_texts = fetch_texts_for_ids(conn, clean_fetch_ids)
    conn.close()

    for yr, target_hunks, cands in selected_clean:
        yr_count = 0
        for pk, ev in cands:
            if yr_count >= target_hunks:
                break
            txt = clean_texts.get(pk["id"], "")
            if not txt:
                continue
            hunks = parse_unified_diff_hunks(txt)
            if not hunks:
                continue
            group_id = hashlib.sha1(
                f"{pk['from_email']}|{pk['norm_title']}".encode("utf-8")
            ).hexdigest()[:16]
            rnd.shuffle(hunks)
            for idx, hk in enumerate(hunks[:2]):
                yr_count += 1
                funnel["reviewed_clean_emitted"] += 1
                raw_records.append(
                    {
                        "id": f"cln_{pk['id']}_{idx}",
                        "pair_id": None,
                        "label": 0,
                        "subtype": "reviewed_clean",
                        "clean_evidence": ev,
                        "hunk_text": hk["hunk_text"],
                        "hunk_after": "",
                        "removed_in_next": False,
                        "norm_body_hash": hk["norm_body_hash"],
                        "review_comment": "",
                        "anchors": [],
                        "file_path": hk["file_path"],
                        "subsystem": get_subsystem(hk["file_path"]),
                        "n_lines": hk["n_lines"],
                        "date_ts": pk["date_ts"],
                        "year": pk["year"],
                        "group_id": group_id,
                        "patch_id": pk["id"],
                        "next_patch_id": None,
                        "reply_id": None,
                        "epoch": pk["epoch"],
                    }
                )

    # Deduplicate by exact whitespace-normalized hunk_text (norm_body_hash), keeping earliest
    raw_records.sort(key=lambda r: (r["date_ts"], 0 if r["label"] == 1 else 1, r["id"]))
    seen_hashes = set()
    kept_nc_pair_ids = set()
    deduped = []
    for rec in raw_records:
        if rec["subtype"] == "paired_fixed" and rec["pair_id"] not in kept_nc_pair_ids:
            funnel["orphan_pf_dropped"] += 1
            continue
        key = (rec["norm_body_hash"], rec["file_path"])
        if key in seen_hashes:
            funnel["dedup_dropped"] += 1
            continue
        seen_hashes.add(key)
        if rec["subtype"] == "needs_changes":
            kept_nc_pair_ids.add(rec["pair_id"])
        deduped.append(rec)

    # Strict temporal split + drop cross-boundary group_ids
    def split_for_year(yr: int) -> str:
        if yr < 2020:
            return "train"
        elif yr <= 2021:
            return "dev"
        return "test"

    group_splits = defaultdict(set)
    for rec in deduped:
        group_splits[rec["group_id"]].add(split_for_year(rec["year"]))

    cross_groups = {g for g, sp in group_splits.items() if len(sp) > 1}
    funnel["cross_split_groups_dropped"] = len(cross_groups)

    splits = {"train": [], "dev": [], "test": []}
    for rec in deduped:
        if rec["group_id"] in cross_groups:
            continue
        splits[split_for_year(rec["year"])].append(rec)

    # Leak-free assertions
    g_train = {r["group_id"] for r in splits["train"]}
    g_dev = {r["group_id"] for r in splits["dev"]}
    g_test = {r["group_id"] for r in splits["test"]}
    assert g_train.isdisjoint(g_dev) and g_train.isdisjoint(g_test) and g_dev.isdisjoint(g_test)

    h_train = {(r["norm_body_hash"], r["file_path"]) for r in splits["train"]}
    h_dev = {(r["norm_body_hash"], r["file_path"]) for r in splits["dev"]}
    h_test = {(r["norm_body_hash"], r["file_path"]) for r in splits["test"]}
    assert h_train.isdisjoint(h_dev) and h_train.isdisjoint(h_test) and h_dev.isdisjoint(h_test)

    # Write JSONL splits & dataset summary
    with (OUT_ROOT / "dataset.jsonl").open("w", encoding="utf-8") as df:
        for sp_name in ("train", "dev", "test"):
            sp_path = SPLITS_DIR / f"{sp_name}.jsonl"
            with sp_path.open("w", encoding="utf-8") as sf:
                for rec in splits[sp_name]:
                    line = json.dumps(rec) + "\n"
                    sf.write(line)
                    df.write(line)

    import statistics
    summary = {
        "pass2_seconds": round(time.perf_counter() - t0, 2),
        "funnel": dict(funnel),
        "splits": {},
    }
    for sp_name, rows in splits.items():
        by_sub = Counter(r["subtype"] for r in rows)
        by_year = Counter(r["year"] for r in rows)
        len_stats = {}
        for sub in sorted(by_sub.keys()):
            ls = [r["n_lines"] for r in rows if r["subtype"] == sub]
            cs = [len(r["hunk_text"]) for r in rows if r["subtype"] == sub]
            len_stats[sub] = {
                "count": len(ls),
                "median_lines": round(statistics.median(ls), 1),
                "mean_lines": round(statistics.mean(ls), 1),
                "median_chars": round(statistics.median(cs), 1),
            }
        summary["splits"][sp_name] = {
            "total": len(rows),
            "unique_groups": len({r["group_id"] for r in rows}),
            "by_subtype": dict(by_sub),
            "by_year": dict(sorted(by_year.items())),
            "length_stats": len_stats,
        }
    (OUT_ROOT / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pass2-only", action="store_true")
    parser.add_argument("--force-pass1", action="store_true")
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    merged_db = OUT_ROOT / "pass1.sqlite"

    if not args.pass2_only:
        pass1_results = []
        with ProcessPoolExecutor(max_workers=len(EPOCHS)) as ex:
            futs = {ex.submit(process_epoch_pass1, ep, args.force_pass1): ep for ep in EPOCHS}
            for fut in as_completed(futs):
                ep = futs[fut]
                res = fut.result()
                pass1_results.append(res)
                print(f"[Pass 1 epoch {ep}] done: {res}", flush=True)
        pass1_results.sort(key=lambda x: x["epoch"])
        (OUT_ROOT / "pass1_summary.json").write_text(json.dumps(pass1_results, indent=2))
        merged_db = merge_pass1_dbs(force=args.force_pass1)

    run_pass2(merged_db)


if __name__ == "__main__":
    main()
