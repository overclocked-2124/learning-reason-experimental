#!/usr/bin/env python3
"""Clone and verify all 5 lore.kernel.org/netdev public-inbox git epochs."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
DEST_ROOT = REPO_ROOT / "data" / "generated" / "lore-netdev"
EPOCHS = (0, 1, 2, 3, 4)
USER_AGENT = "LearningReason-Netdev/1"
MAX_CONCURRENT = 4
MAX_RETRIES = 3


def run_cmd(cmd, check=True):
    return subprocess.run(cmd, capture_output=True, text=True, check=check)


def is_valid_mirror(git_dir: Path) -> bool:
    if not (git_dir / "HEAD").exists():
        return False
    res = subprocess.run(
        ["git", "--git-dir", str(git_dir), "rev-parse", "--verify", "HEAD"],
        capture_output=True,
        text=True,
    )
    return res.returncode == 0


def clone_epoch(epoch: int) -> dict:
    git_dir = DEST_ROOT / f"{epoch}.git"
    urls = [
        f"https://erol.kernel.org/netdev/git/{epoch}.git",
        f"https://lore.kernel.org/netdev/{epoch}",
    ]

    if is_valid_mirror(git_dir):
        print(f"[epoch {epoch}] already cloned at {git_dir}", flush=True)
    else:
        if git_dir.exists():
            print(f"[epoch {epoch}] removing incomplete dir {git_dir}", flush=True)
            shutil.rmtree(git_dir)
        last_err = ""
        for attempt in range(1, MAX_RETRIES + 1):
            url = urls[(attempt - 1) % len(urls)] if attempt > 2 else urls[0]
            t0 = time.perf_counter()
            print(f"[epoch {epoch}] cloning {url} (attempt {attempt}/{MAX_RETRIES})...", flush=True)
            res = subprocess.run(
                [
                    "git",
                    "-c",
                    f"http.userAgent={USER_AGENT}",
                    "-c",
                    "http.lowSpeedLimit=1000",
                    "-c",
                    "http.lowSpeedTime=60",
                    "clone",
                    "--mirror",
                    url,
                    str(git_dir),
                ],
                capture_output=True,
                text=True,
            )
            dt = time.perf_counter() - t0
            if res.returncode == 0 and is_valid_mirror(git_dir):
                print(f"[epoch {epoch}] cloned in {dt:.1f}s", flush=True)
                break
            last_err = (res.stderr or res.stdout or "").strip()
            print(f"[epoch {epoch}] attempt {attempt} failed ({dt:.1f}s): {last_err[:300]}", flush=True)
            if git_dir.exists():
                shutil.rmtree(git_dir)
            if attempt < MAX_RETRIES:
                time.sleep(3 * attempt)
        else:
            raise RuntimeError(f"Failed to clone epoch {epoch} after {MAX_RETRIES} attempts: {last_err}")

    count_res = run_cmd(["git", "--git-dir", str(git_dir), "rev-list", "--count", "HEAD"])
    commit_count = int(count_res.stdout.strip())
    if commit_count <= 0:
        raise RuntimeError(f"Epoch {epoch} has 0 commits")

    latest_res = run_cmd(["git", "--git-dir", str(git_dir), "log", "-1", "--format=%ct", "HEAD"])
    latest_ts = int(latest_res.stdout.strip())
    earliest_res = run_cmd(
        ["git", "--git-dir", str(git_dir), "rev-list", "--max-parents=0", "--format=%ct", "HEAD"]
    )
    earliest_lines = [l.strip() for l in earliest_res.stdout.splitlines() if l.strip().isdigit()]
    earliest_ts = min(int(x) for x in earliest_lines) if earliest_lines else None

    du_res = run_cmd(["du", "-sh", str(git_dir)])
    disk_size = du_res.stdout.split()[0]

    return {
        "epoch": epoch,
        "git_dir": str(git_dir),
        "commits": commit_count,
        "disk_size": disk_size,
        "earliest_utc": datetime.fromtimestamp(earliest_ts, tz=timezone.utc).isoformat() if earliest_ts else None,
        "latest_utc": datetime.fromtimestamp(latest_ts, tz=timezone.utc).isoformat(),
    }


def main():
    DEST_ROOT.mkdir(parents=True, exist_ok=True)
    results = []
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as ex:
        futs = {ex.submit(clone_epoch, ep): ep for ep in EPOCHS}
        for fut in as_completed(futs):
            ep = futs[fut]
            info = fut.result()
            results.append(info)
            print(f"[epoch {ep}] verified: {info}", flush=True)

    results.sort(key=lambda x: x["epoch"])
    print("\n=== LORE NETDEV MIRROR SUMMARY ===")
    for r in results:
        print(
            f"epoch {r['epoch']}: commits={r['commits']:,} size={r['disk_size']} "
            f"range=[{r['earliest_utc']} .. {r['latest_utc']}]"
        )


if __name__ == "__main__":
    main()
