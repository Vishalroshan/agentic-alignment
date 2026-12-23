"""Best-effort Git provenance for local source checkouts."""
import subprocess
from pathlib import Path


def git_revision(path):
    try:
        return subprocess.check_output(["git", "-C", str(Path(path)), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None
