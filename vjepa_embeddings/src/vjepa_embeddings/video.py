"""Window-local deduplication and sequential decoding for native video indices."""
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
from alignment_common.timeline import locate
from .constants import FPS, GRID
from .tokens import dilate, coverage_from_masks, fov_mask_from_frames

class VideoReader:
    def __init__(self, root, x0, side, seek_each=False, allow_fill=False):
        self.root, self.x0, self.side = Path(root), x0, side
        self.seek_each, self.allow_fill = seek_each, allow_fill
        self.cap = None
        self.stem = None
        self.pos = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if self.cap is not None:
            self.cap.release()
        self.cap, self.stem = None, None

    def open(self, stem):
        if self.stem == stem:
            return
        self.close()
        self.cap = cv2.VideoCapture(str(self.root / f"{stem}.mp4"))
        if not self.cap.isOpened():
            self.close()
            raise OSError(f"Cannot open {stem}.mp4")
        self.stem, self.pos = stem, 0
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        if not np.isclose(fps,FPS,atol=.01,rtol=0):
            raise ValueError(f"{stem}: expected 30 FPS legacy timeline, got {fps}")

    def read_clip(self, stem, indices):
        self.open(stem)
        got = {}
        for fi in sorted(set(indices)):
            # Avoid decoder flush/GOP re-decode on nearby forward frames.
            if self.seek_each or fi < self.pos or fi-self.pos > 128:
                if not self.cap.set(cv2.CAP_PROP_POS_FRAMES,fi):
                    raise OSError(f"Cannot seek {stem}:{fi}")
                self.pos = fi
            while self.pos < fi:
                if not self.cap.grab():
                    break
                self.pos += 1
            ok, f = self.cap.read() if self.pos == fi else (False,None)
            if not ok:
                if not self.allow_fill:
                    raise OSError(f"Cannot decode {stem}:{fi}")
                continue
            self.pos = fi+1
            crop = f[:self.side,self.x0:self.x0+self.side]
            if crop.shape[:2] != (self.side,self.side):
                raise ValueError(f"Invalid crop in {stem}")
            got[fi] = cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)
        if not got:
            return None
        fill = next(iter(got.values()))
        return [got.get(i,fill) for i in indices]

    def read_unit(self, unit, indices):
        groups = defaultdict(list)
        for j, i in enumerate(indices):
            stem, local = locate(unit,i)
            groups[stem].append((j,local))
        out = [None]*len(indices)
        for stem, pairs in groups.items():
            got = self.read_clip(stem,[i for _,i in pairs])
            if got is not None:
                for (j,_), f in zip(pairs,got):
                    out[j] = f
        fill = next((f for f in out if f is not None),None)
        if fill is None:
            raise OSError(f"No decodable frames in {unit['name']}")
        return np.stack([f if f is not None else fill for f in out])

def compute_fov(clips_dir, x0, side):
    clips = sorted(Path(clips_dir).glob("*.mp4"))
    grays = []
    # Use exactly the legacy FOV sampling rule.
    with VideoReader(clips_dir,x0,side,seek_each=True,allow_fill=True) as reader:
        for p in clips[::max(1,len(clips)//6)][:6]:
            reader.open(p.stem)
            n = int(reader.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            # Legacy FOV ignores failed individual reads, rather than filling them.
            for i in (n//4,n//2,3*n//4):
                frames = reader.read_clip(p.stem,[i])
                if frames is not None:
                    grays.append(cv2.cvtColor(frames[0],cv2.COLOR_RGB2GRAY))
    if not grays:
        raise ValueError("No FOV reference frames")
    return fov_mask_from_frames(grays)[0]

def tool_coverage(unit, indices, masks_root, side, batch_size=8):
    """Read each unique mask once per window. Pool small batches, then expand."""
    import torch
    keys = [locate(unit,i) for i in indices]
    unique = list(dict.fromkeys(keys))
    rows = []
    masks_root = Path(masks_root)
    for start in range(0,len(unique),batch_size):
        batch = []
        for stem, local in unique[start:start+batch_size]:
            p = masks_root / stem / f"{local:06d}.png"
            m = cv2.imread(str(p),cv2.IMREAD_GRAYSCALE) if p.exists() else None
            # Legacy treats missing/wrong-shaped masks as empty.
            batch.append(m>127 if m is not None and m.shape==(side,side)
                         else np.zeros((side,side),dtype=bool))
        batch = np.stack(batch)
        rows.append(coverage_from_masks(dilate(batch,side) if batch.any() else batch))
    cov = torch.cat(rows)
    lookup = {key:i for i,key in enumerate(unique)}
    return cov[[lookup[k] for k in keys]]
