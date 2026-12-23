import numpy as np

from alignment_evaluation.alignment import boundary_metrics, note_class, overlap, step_metrics


def test_note_class_mapping_is_name_based_and_partial():
    assert note_class("Middle Turbinate Disarticulation") == "middle_turbinate"
    assert note_class("Middle Turbinate Basal Lamella Resection") == "basal_lamella"
    assert note_class("Middle Turbinate Stump Cauterization") == "unmapped"
    assert note_class("Superior Turbinate Basal Lamella Resection") == "superior_turbinate"
    assert note_class("Superior Turbinate Horizontal Lamella Division") == "unmapped"
    assert note_class("Sphenoidotomy") == "unmapped" and note_class("Septoplasty") == "unmapped"


def test_boundary_and_step_metrics():
    m = boundary_metrics([10.0, 52.0], [11.0, 30.0, 50.0])
    assert m["1s"]["tp"] == 1 and m["3s"]["tp"] == 2 and m["3s"]["precision"] == 1.0
    gt = [{"step": "Cutting Uncinate", "start_s": 0, "end_s": 10}, {"step": "Removal of Bulla Lamella", "start_s": 10, "end_s": 20}]
    segs = [{"step_name": "Uncinate Process Resection", "start_s": 0, "end_s": 15},
            {"step_name": "Bulla Lamella Resection", "start_s": 15, "end_s": 20}]
    s = step_metrics(segs, gt, np.arange(0, 20, 0.1))
    assert s["iou_per_class"] == {"uncinate": round(10 / 15, 3), "bulla": 0.5} and s["frame_accuracy_all"] == 0.75
    assert overlap(segs[0], gt) == {"Cutting Uncinate": 10, "Removal of Bulla Lamella": 5}


def test_ranking_metrics():
    from alignment_evaluation.boundary_verify import auc, average_precision
    assert auc([3, 2, 1, 0], [1, 1, 0, 0]) == 1.0 and auc([1, 1], [1, 0]) == 0.5
    assert average_precision([1, 0, 1]) == round((1 + 2 / 3) / 2, 3) and average_precision([0, 0]) is None
