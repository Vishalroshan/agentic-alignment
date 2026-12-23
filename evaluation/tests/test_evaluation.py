import csv
import json
import numpy as np
from alignment_evaluation.metrics import match, recall, recall_at_k, k_for_recall, nearest, f1
from alignment_evaluation.ground_truth import step_boundaries, anatomy_boundaries, timeline_checks
from alignment_evaluation.evaluate import evaluate


def test_one_to_one_matching():
    # Two predictions near one GT boundary count once.
    assert len(match([10.0, 10.5], [10.2], 1.0)) == 1
    assert recall([10.0, 10.5, 30.0], [10.2, 29.0], 1.0) == 1.0
    assert recall([10.0, 10.5], [10.2, 11.4], 1.0) == 1.0     # 10.5 -> 11.4 within 1 s
    assert recall([10.0], [12.0], 1.0) == 0.0
    assert f1([10.0, 50.0], [10.2, 30.0], 1.0) == 0.5


def test_recall_at_k_and_nearest():
    ranked = [50.0, 10.0, 31.0, 90.0]
    curves = recall_at_k(ranked, [10.0, 30.0], tols=(1.0, 5.0))
    assert curves[1.0] == [0.0, 0.5, 1.0, 1.0]
    assert k_for_recall(curves[1.0]) == 3 and k_for_recall([0.0, 0.5]) is None
    n = nearest(ranked, [29.0])[0]
    assert n["nearest_candidate_s"] == 31.0 and n["signed_offset_s"] == 2.0 and n["nearest_candidate_rank"] == 3


def test_boundaries_and_checks():
    steps = [{"step": "Initial examination", "start_s": 0.0, "end_s": 10.0},
             {"step": "Local Anesthesia", "start_s": 10.0, "end_s": 20.0},
             {"step": "Cutting Uncinate", "start_s": 22.0, "end_s": 30.0}]
    b, issues = step_boundaries(steps)
    assert [x["time_s"] for x in b] == [10.0, 20.0, 22.0] and len(issues) == 1
    assert [x["time_s"] for x in anatomy_boundaries(steps)] == [22.0]
    assert timeline_checks(steps, 900)[0]
    assert not timeline_checks(steps, 600)[0]               # annotation past the recording


def _artifacts(tmp_path, offset):
    d = tmp_path / "prop"
    d.mkdir()
    times = np.arange(2.0, 60.0, 2.0)
    with open(d / "boundary_scores.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "time_s", "frame", "rbf_mmd"])
        for t in times:
            w.writerow(["x", t, int(t * 30), np.exp(-(t - 19.666) ** 2)])
    with open(d / "boundary_peaks.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "time_s"])
        w.writerows([[1, 20.0], [2, 40.0]])
    json.dump({"source_offset_frames": offset, "video_duration_s": 60.0 - offset / 30,
               "n_candidates": len(times), "n_scored": len(times), "n_nms_peaks": 2,
               "selection_mode": "all_nms_peaks"}, open(d / "inference_manifest.json", "w"))
    json.dump({"clips": [{"step": "Initial examination", "start_seconds": 0, "end_seconds": 20.333},
                         {"step": "Cutting Uncinate", "start_seconds": 20.333, "end_seconds": 60.0}]},
              open(tmp_path / "steps.json", "w"))
    return d


def test_evaluate_offset_and_withholding(tmp_path):
    d = _artifacts(tmp_path, offset=10)
    cfg = tmp_path / "align.json"
    json.dump({"cases": {"A": {"status": "verified"}, "B": {"status": "unverified", "reason": "r"}}},
              open(cfg, "w"))
    a = evaluate("A", d, tmp_path / "steps.json", cfg, tmp_path / "ea")
    assert a["metrics_reported"] and a["recording_frames"] == 1800
    # Candidate 20.0 s processed = 20.333 s recording: exact hit after the 10-frame offset.
    assert abs(a["gt_boundaries"][0]["signed_offset_s"]) < 1e-3
    assert a["candidate_recall"]["1s"] == 1.0
    assert (tmp_path / "ea/evaluation_plot.png").exists() and (tmp_path / "ea/recall_at_k.csv").exists()
    b = evaluate("B", d, tmp_path / "steps.json", cfg, tmp_path / "eb")
    assert not b["metrics_reported"] and "candidate_recall" not in b
    assert not (tmp_path / "eb/evaluation_plot.png").exists()


def test_anchor_pair_categories_and_auc():
    from alignment_evaluation.anchor_pairs import label_pairs, summarise, auc
    steps = [{"step": "a", "start_s": 0.0, "end_s": 10.0}, {"step": "b", "start_s": 10.0, "end_s": 20.0}]
    def row(i, fa, fb, ca, cb, d):
        return {"pair": i, "anchor_a": "x", "anchor_b": "y", "clip_a": ca, "clip_b": cb,
                "recording_frame_a": fa, "recording_frame_b": fb, "dt_s": (fb - fa) / 30,
                "full_distance": d, "anatomy_distance": ""}
    rows = [row(0, 30, 60, "c1", "c1", "0.1"), row(1, 60, 150, "c1", "c2", "0.2"),
            row(2, 150, 330, "c2", "c3", "0.5"), row(3, 330, 900, "c3", "c4", "0.3")]
    pairs = label_pairs(rows, steps)
    assert [p["category"] for p in pairs] == ["within_event", "across_event", "boundary", "unassigned"]
    s = summarise(pairs)
    assert s["full"]["auc_within_vs_between"] == 1.0 and s["anatomy"]["pairs_missing"] == 4
    assert s["full"]["distance"]["boundary"]["median"] == 0.5 and s["n_unassigned"] == 1
    assert auc([1, 2], [1, 2]) == 0.5 and auc([], [1]) is None


def test_loso_logistic():
    from alignment_evaluation.anchor_pairs import loso
    rng = np.random.default_rng(0)
    def pairs(n):
        y = np.arange(n) % 5 == 0
        return [{"category": "boundary" if b else "within_event", "x": float(b) + 0.1 * rng.normal(),
                 "noise": float(rng.normal())} for b in y]
    r = loso({"A": pairs(40), "B": pairs(40), "C": pairs(40)}, {"x": ("x",), "noise": ("noise",)})
    assert all(h["auc"] == 1.0 and h["n_between"] == 8 for h in r["x"]["heldout"].values())
    assert r["x"]["pooled_out_of_fold_auc"] == 1.0 and r["noise"]["pooled_out_of_fold_auc"] < 0.8
