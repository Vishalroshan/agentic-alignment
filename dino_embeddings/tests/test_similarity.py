import csv
import json
import numpy as np
import torch
import cv2
from dino_embeddings.similarity import view_masks, pool, process_case, GRID
from dino_embeddings import local


def test_view_masks_and_pool():
    circle = {"cx": 64.0, "cy": 64.0, "radius": 60.0}
    tool = np.zeros((128, 160), np.uint8)
    tool[:, :64] = 255                                   # left half of the view
    box, valid, toolp = view_masks((128, 160), circle, tool)
    assert box == (4, 125, 4, 125) and valid.shape == (GRID, GRID)
    assert not valid[0, 0] and valid[GRID // 2, GRID // 2]
    assert toolp[GRID // 2, 2] and not toolp[GRID // 2, -3]
    assert view_masks((128, 160), circle, None)[2] is None
    tok = np.zeros((GRID * GRID, 4), np.float32)
    tok[:, 0] = 1
    tok.reshape(GRID, GRID, 4)[:, GRID // 2:, :] = [0, 1, 0, 0]
    np.testing.assert_allclose(pool(tok, valid & ~toolp), [0, 1, 0, 0], atol=1e-6)
    assert np.isnan(pool(tok, np.zeros_like(valid))).all()


class FakeDino:
    """Patch tokens = mean colour of the patch, so similarity follows image content."""
    def forward_features(self, x):
        p = torch.nn.functional.avg_pool2d(x, 14).flatten(2).transpose(1, 2)    # B, 2116, 3
        pad = torch.zeros(*p.shape[:2], 768 - 4)
        return {"x_norm_patchtokens": torch.cat([p, torch.ones_like(p[..., :1]), pad], -1)}


def _case(tmp_path):
    src = tmp_path / "C/anchor_frames/v1"
    (src / "frames").mkdir(parents=True)
    (src / "tool_masks").mkdir()
    run = tmp_path / "run_c"
    run.mkdir()
    json.dump({"cx": 64, "cy": 64, "radius": 60}, open(run / "view_circle.json", "w"))
    anchors = []
    for i, (colour, mask) in enumerate([((200, 50, 50), True), ((200, 50, 50), False), ((50, 50, 200), True)]):
        aid = f"C_clip_00{i}_f0001"
        cv2.imwrite(str(src / f"frames/{aid}.png"), np.full((128, 160, 3), colour, np.uint8))
        if mask:
            m = np.zeros((128, 160), np.uint8)
            m[:20] = 255
            cv2.imwrite(str(src / f"tool_masks/{aid}.png"), m)
        anchors.append({"anchor_id": aid, "clip": f"clip_00{i}", "surgery_time_s": 2.0 * i,
                        "recording_frame": 60 * i + 10, "image": f"frames/{aid}.png",
                        "tool_mask": f"tool_masks/{aid}.png" if mask else None,
                        "tool_mask_status": "present" if mask else "no_mask_at_frame",
                        "proxy_frame": i, "tracking": {"run_dir": str(run), "ref_index": 0}})
    json.dump({"anchors": anchors}, open(src / "anchors.json", "w"))
    return anchors


def test_process_case(tmp_path):
    anchors = _case(tmp_path)
    res = process_case("C", FakeDino(), tmp_path, device="cpu")
    assert res == {"case": "C", "anchors": 3, "full_valid": 3, "anatomy_valid": 2,
                   "consecutive_pairs": 2, "consecutive_anatomy_valid": 0}
    out = tmp_path / "C/dino_embeddings/v1"
    f = np.load(out / "features.npz")
    assert list(f["anchor_id"]) == [a["anchor_id"] for a in anchors]
    assert np.isnan(f["anatomy"][1]).all() and not f["anatomy_valid"][1]
    np.testing.assert_allclose(np.linalg.norm(f["full"], axis=1), 1, atol=1e-5)
    S = np.load(out / "similarities.npz")
    assert np.isnan(S["anatomy"][1]).all() and np.isfinite(S["anatomy"][0, 2])
    rows = list(csv.DictReader(open(out / "consecutive_similarity.csv")))
    assert float(rows[0]["full_distance"]) < 1e-5 < float(rows[1]["full_distance"])
    assert rows[0]["anatomy_distance"] == "" and rows[1]["dt_s"] == "2.0"
    assert (out / "similarity_matrix.png").exists()


def test_activity_points():
    shift = np.array([[1.0, 0, 5], [0, 1, 0]])
    z = {"ref_index": np.array([0, 1, 1, 2]), "r1_base_T": shift}
    row = lambda st, used, xy: {"tip_status": st, "used": used, "tip_x": xy[0], "tip_y": xy[1],
                                "tip_ref_x": xy[0], "tip_ref_y": xy[1]}
    run = {"z": z, "rows": [row("reliable", "False", (7, 8)), row("reliable", "True", (10, 10)),
                            row("uncertain", "True", (50, 50)), row("no_tip", "False", ("", ""))]}
    pts, src = local.activity_points(run, 1, 1)             # history, mapped by the link, uncertain dropped
    assert src == "history" and pts.tolist() == [[15.0, 10.0]]
    pts, src = local.activity_points(run, 0, 0)             # no accepted transform -> anchor's own tip
    assert src == "anchor_tip" and pts.tolist() == [[7.0, 8.0]]
    assert local.activity_points(run, 2, 3)[1] == "none"    # nothing invented


def test_local_case(tmp_path):
    anchors = _case(tmp_path)
    process_case("C", FakeDino(), tmp_path, device="cpu")
    run = tmp_path / "run_c"
    np.savez(run / "tracks.npz", ref_index=np.zeros(3, np.int32), r0_base_T=np.eye(2, 3))
    with open(run / "samples.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "tip_status", "used", "tip_x", "tip_y", "tip_ref_x", "tip_ref_y"])
        w.writerows([[0, "reliable", "True", 64, 64, 64, 64], [1, "no_tip", "False", "", "", "", ""],
                     [2, "no_tip", "False", "", "", "", ""]])
    res = local.process_case("C", FakeDino(), tmp_path, device="cpu")
    assert res["local_valid"] == 2 and res["missing_reason"] == {"no_tool_mask": 1}
    assert res["v1_full_max_abs_diff"] == 0.0
    out = tmp_path / "C/dino_embeddings/v2"
    f = np.load(out / "features.npz")
    assert list(f["anchor_id"]) == [a["anchor_id"] for a in anchors]
    assert f["local_valid"].tolist() == [True, False, True] and f["local_reason"][1] == "no_tool_mask"
    assert list(f["local_source"]) == ["history"] * 3 and f["n_roi_patches"][0] > 0
    rows = list(csv.DictReader(open(out / "consecutive_similarity.csv")))
    assert rows[0]["local_distance"] == "" and float(rows[1]["dt_s"]) == 2.0
    assert np.isnan(np.load(out / "similarities.npz")["local"][1]).all()
    assert (out / "activity_rois.jpg").exists() and not (tmp_path / "C/dino_embeddings/v1/activity_rois.jpg").exists()
