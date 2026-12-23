"""Export a complete legacy cache into the model-independent trajectory schema."""
import argparse
import json
from pathlib import Path
from alignment_common.legacy_cache import verify_cache, load_full_scene
from alignment_common.trajectory import save_trajectory


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    meta_path = Path(a.cache) / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("limit") or meta.get("status", "complete") != "complete":
            p.error("Export requires a complete, non-limited cache")
    verify_cache(a.cache)
    save_trajectory(a.out, *load_full_scene(a.cache))
    print(a.out)

if __name__ == "__main__":
    main()
