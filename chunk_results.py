"""分块实验按运行分别保存，保留历史结果。"""
import json
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def git_info():
    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=Path(__file__).parent, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    try:
        commit = git("rev-parse", "HEAD").decode("ascii").strip()
        return commit, bool(git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.CalledProcessError):
        return None, None


def save_run(filename, result):
    root = Path("results/runs")
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = Path(tempfile.mkdtemp(prefix=f"{stamp}_", dir=root)) / filename
    commit, dirty = git_info()
    record = dict(result, commit=commit, dirty=dirty)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8", newline="\n")
    print(path)
