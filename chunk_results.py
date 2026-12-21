"""按运行分别保存实验结果和启动时的源码信息。"""
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def git_info(root=ROOT):
    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=root, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    try:
        commit = git("rev-parse", "HEAD").decode("ascii").strip()
        status = git("status", "--porcelain", "--untracked-files=all")
        files = git("ls-files", "--others", "--exclude-standard", "-z", "--", "*.py")
        return commit, bool(status), sorted(p.decode("utf-8") for p in files.split(b"\0") if p)
    except (OSError, subprocess.CalledProcessError):
        return None, None, None


def provenance(root=ROOT):
    commit, dirty, untracked = git_info(root)
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(root.glob("*.py"))}
    return dict(commit=commit, dirty=dirty, untracked_python=untracked,
                source_sha256=sources, started_utc=datetime.now(timezone.utc).isoformat(),
                command=["python", Path(sys.argv[0]).name, *sys.argv[1:]],
                python=platform.python_version(), system=platform.system(),
                processor=platform.processor())


def save_run(filename, evaluate):
    metadata = provenance()
    result = evaluate()
    root = Path("results/runs")
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = Path(tempfile.mkdtemp(prefix=f"{stamp}_", dir=root)) / filename
    record = dict(result, **metadata, finished_utc=datetime.now(timezone.utc).isoformat())
    path.write_text(json.dumps(record, indent=2), encoding="utf-8", newline="\n")
    print(path)
