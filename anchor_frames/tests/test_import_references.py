import json
import numpy as np
import pytest
import cv2
from anchor_frames.import_references import import_case


def write_video(path, frames, fps):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (128, 72))
    if not w.isOpened():
        pytest.skip("OpenCV MP4 encoder unavailable")
    for f in frames:
        w.write(f)
    w.release()


def frame(i):
    """Distinct low-frequency pattern per native frame index (survives compression)."""
    blocks = np.random.default_rng(i).integers(30, 220, (6, 8, 3), dtype=np.uint8)
    return cv2.resize(blocks, (128, 72), interpolation=cv2.INTER_LINEAR)


def build(tmp_path, offset):
    legacy, data, outputs = tmp_path / "legacy", tmp_path / "data", tmp_path / "outputs"
    lens = {"clip_001": 20, "clip_002": 40}
    (data / "C" / "clips").mkdir(parents=True)
    (legacy / "clips_b/C/proxy").mkdir(parents=True)
    (legacy / "clips_b/C/tool_masks").mkdir(parents=True)
    g = 0
    for clip, n in lens.items():
        nat = [frame(g + i) for i in range(n)]
        g += n
        write_video(data / "C/clips" / f"{clip}.mp4", nat, 30)
        write_video(legacy / "clips_b/C/proxy" / f"{clip}.mp4", nat[::2], 15)
        d = legacy / "footprints_C_spread_clips_b/C" / clip
        d.mkdir(parents=True)
        refs = [] if clip == "clip_001" else [
            {"i": 0, "f": 3, "names": ["f3_tissue1"], "seg": 0, "base": 3, "base_err": 0.0, "link": None,
             "reason": "reference, own segment"},
            {"i": 1, "f": 15, "names": ["f15_tissue2"], "seg": 1, "base": 15, "base_err": 0.0, "link": None,
             "reason": "reference, new segment"}]
        json.dump({"frames": n // 2, "refs": refs, "status": ["stabilized"] * (n // 2)}, open(d / "tracks.json", "w"))
        if refs:
            (d / "references.csv").write_text("reference,score,rank\n15,0.8,2\n3,0.9,1\n")
    np.savez(legacy / "clips_b/C/tool_masks/clip_002_masks_fused.npz", _settings="x",
             **{"3": np.ones((72, 128), bool)})
    json.dump({"groups": [{"id": 7, "members": [{"clip": "clip_002", "segment": 1}]}]},
              open(legacy / "footprints_C_spread_clips_b/C/case_segments.json", "w"))
    (outputs / "timeline_checks/v1").mkdir(parents=True)
    json.dump({"global_offset_frames": 10, "per_clip": [{"clip": f"{c}.mp4", "decoded_frames": n}
                                                         for c, n in lens.items()]},
              open(outputs / "timeline_checks/v1/C.json", "w"))
    (outputs / "C/vjepa/v1").mkdir(parents=True)
    n_proc = 10 + 60 - offset
    json.dump({"schema_version": 1, "timeline": "processed_video", "fps": 30.0,
               "sources": [{"name": "C", "n_frames": n_proc}], "n_frames": n_proc,
               "duration_s": n_proc / 30, "source_offset_frames": offset},
              open(outputs / "C/vjepa/v1/timeline.json", "w"))
    return legacy, data, outputs


@pytest.mark.parametrize("offset", [0, 10])
def test_import_case(tmp_path, offset):
    legacy, data, outputs = build(tmp_path, offset)
    res = import_case("C", legacy, data, outputs)
    assert res["status"] == "imported" and res["anchors"] == 2 and res["clips_without_anchors"] == 1
    out = outputs / "C/anchor_frames/v1"
    a = json.load(open(out / "anchors.json"))
    first, second = a["anchors"]
    assert [x["proxy_frame"] for x in a["anchors"]] == [3, 15]            # chronological
    # clip_002 starts at recording frame 10 + 20; proxy frame 3 = clip frame 6.
    assert first["recording_frame"] == 36 and first["surgery_frame"] == 36 - offset
    assert first["surgery_time_s"] == round((36 - offset) / 30, 4) and first["clip_time_s"] == 0.2
    assert first["tool_mask_status"] == "present" and second["tool_mask_status"] == "no_mask_at_frame"
    assert second["tool_mask"] is None and second["case_segment_group"] == 7
    assert first["run_c_reference"] == {"reference": 3, "score": 0.9, "rank": 1}
    v = a["validation"]
    assert v["counts_match"] and v["proxy_frames_matched"] == v["proxy_frames_checked"] == 2
    assert not v["issues"] and not v["anchors_with_problems"] and a["clips_without_anchors"] == ["clip_001"]
    img = cv2.imread(str(out / first["image"]))
    assert img.shape == (72, 128, 3) and cv2.imread(str(out / first["tool_mask"]), 0).min() == 255
    with pytest.raises(FileExistsError):
        import_case("C", legacy, data, outputs)


def test_unavailable_case(tmp_path):
    legacy, data, outputs = build(tmp_path, 0)
    assert import_case("Z", legacy, data, outputs)["status"] == "unavailable"
    assert not (outputs / "Z").exists()
