import json
import numpy as np
import pytest
import torch
from alignment_common.legacy_cache import load_full_scene, verify_cache
from alignment_common.timeline import build_units
from boundary_proposals.propose import run_inference

def test_synthetic_pipeline(tmp_path,monkeypatch):
    import cv2
    from vjepa_embeddings import extract as mod
    clips = tmp_path/"clips"
    masks = tmp_path/"masks"
    out = tmp_path/"out"
    clips.mkdir(); masks.mkdir()
    # 32-second constant-FPS video, two units. Synthetic mock encoder tests plumbing only.
    names = ["000","001"]
    for k,name in enumerate(names):
        writer = cv2.VideoWriter(str(clips/f"{name}.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),30,(48,48))
        if not writer.isOpened():
            pytest.skip("OpenCV MP4 encoder unavailable")
        for i in range(480):
            writer.write(np.full((48,48,3),30+k*120+i%20,np.uint8))
        writer.release()
    (masks/"meta.json").write_text(json.dumps(dict(clips_dir=str(clips),crop_x0=0,crop_side=48)))
    (masks/"anchors.jsonl").write_text("".join(json.dumps(dict(clip=n+".mp4",n_frames=480))+"\n" for n in names))
    assert len(build_units(masks))==2
    class Fake:
        def __init__(self,*args): self.device=torch.device("cpu")
        def __call__(self,frames,keep):
            a = torch.tensor(frames.mean()/255,dtype=torch.float32)
            return torch.stack([torch.ones(len(keep)),a.expand(len(keep))],1)
    monkeypatch.setattr(mod,"Encoder",Fake)
    mod.extract(masks,out,"unused","unused",device="cpu",precision="fp32")
    assert verify_cache(out)=={"units":2,"dim":2}
    t,X=load_full_scene(out)
    assert len(t)==64
    np.testing.assert_allclose(t[0],4/30)
    assert np.all(np.diff(t)>0)
    res=run_inference("synthetic",out,tmp_path/"boundaries",masks_run=masks)
    assert res["manifest"]["n_scored"]>0
    from alignment_common.trajectory import save_trajectory, load_trajectory
    artifact = tmp_path / "trajectory.npz"
    save_trajectory(artifact, t, X)
    t2, X2 = load_trajectory(artifact)
    np.testing.assert_array_equal(t2, t)
    np.testing.assert_array_equal(X2, X)
    generic = run_inference("synthetic", None, tmp_path/"generic", masks_run=masks, trajectory=artifact)
    np.testing.assert_array_equal(generic["s"], res["s"])
    assert generic["peaks"] == res["peaks"]
    from vjepa_embeddings.video import VideoReader
    with VideoReader(clips,0,48) as a, VideoReader(clips,0,48,seek_each=True) as b:
        idx=[0,8,15,22,30,38,30,22]
        np.testing.assert_array_equal(a.read_clip("000",idx),b.read_clip("000",idx))



class FakeEncoder:
    """Two-feature stand-in for V-JEPA: tests plumbing, not the model."""
    def __init__(self, *args):
        self.device = torch.device("cpu")

    def __call__(self, frames, keep):
        a = torch.tensor(frames.mean() / 255, dtype=torch.float32)
        return torch.stack([torch.ones(len(keep)), a.expand(len(keep))], 1)


def test_video_input_registration_and_timeline(tmp_path, monkeypatch):
    import cv2
    from vjepa_embeddings import extract as mod
    from vjepa_embeddings.register import register
    monkeypatch.setattr(mod, "Encoder", FakeEncoder)
    src = tmp_path / "src"
    src.mkdir()
    video = src / "case.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (48, 48))
    if not w.isOpened():
        pytest.skip("OpenCV MP4 encoder unavailable")
    for i in range(1500):                     # 50 s, scene change at 25 s
        w.write(np.full((48, 48, 3), (40 if i < 750 else 160) + i % 7, np.uint8))
    w.release()
    run = tmp_path / "masks_run"
    run.mkdir()
    (run / "meta.json").write_text(json.dumps(dict(clips_dir=str(src), crop_x0=0, crop_side=48)))
    (run / "anchors.jsonl").write_text(json.dumps(dict(clip="case.mp4", n_frames=1500)) + "\n")

    kw = dict(device="cpu", precision="fp32")
    mod.extract(run, tmp_path / "m", "unused", "unused", **kw)
    mod.extract(None, tmp_path / "v", "unused", "unused", video=video, crop_x0=0, crop_side=48, **kw)
    mod.extract(None, tmp_path / "o", "unused", "unused", video=video, crop_x0=0, crop_side=48,
                source_offset_frames=10, **kw)
    for d in ("m", "v", "o"):
        assert verify_cache(tmp_path / d) == {"units": 1, "dim": 2}
        assert (tmp_path / d / "timeline.json").exists()
    assert json.loads((tmp_path / "m/units.json").read_text()) == json.loads((tmp_path / "v/units.json").read_text())
    with np.load(tmp_path / "m/emb/case.npz") as a, np.load(tmp_path / "v/emb/case.npz") as b:
        for k in ("traj_full", "frame_idx", "real", "valid"):
            np.testing.assert_array_equal(a[k], b[k])
        np.testing.assert_array_equal(b["traj_anat_toolaware"], b["traj_full"])
        assert not b["traj_tool"].any() and not b["tool_frac"].any()
    meta = json.loads((tmp_path / "v/meta.json").read_text())
    assert meta["masks_run"] is None and meta["tool_masks"].startswith("none")

    ref = run_inference("s", tmp_path / "m", tmp_path / "b_m", masks_run=run)
    vid = run_inference("s", tmp_path / "v", tmp_path / "b_v")             # <cache>/timeline.json
    np.testing.assert_array_equal(vid["s"], ref["s"])
    assert vid["peaks"] == ref["peaks"] and vid["manifest"]["masks_run"] is None
    off = run_inference("s", tmp_path / "o", tmp_path / "b_o")
    assert off["manifest"]["source_offset_frames"] == 10

    prov = register("s", tmp_path / "m", tmp_path / "reg", masks_run=run, video=video)
    assert (tmp_path / "reg/emb").is_symlink() and (tmp_path / "reg/provenance.json").exists()
    assert set(prov["linked_files"]) >= {"emb/case.npz", "units.json", "fov_mask.npy"}
    reg = run_inference("s", tmp_path / "reg", tmp_path / "b_r")
    np.testing.assert_array_equal(reg["s"], ref["s"])
    with pytest.raises(FileExistsError):
        register("s", tmp_path / "m", tmp_path / "reg")
    with pytest.raises(ValueError):
        mod.extract(run, tmp_path / "x", "u", "u", video=video, **kw)
