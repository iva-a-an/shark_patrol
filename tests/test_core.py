import numpy as np

from shark_patrol.alerts import should_alert
from shark_patrol.detector import Detection, decode, iou
from shark_patrol.tracker import IoUTracker


def test_iou_identical_and_disjoint():
    a = np.array([0, 0, 10, 10.0])
    b = np.array([[0, 0, 10, 10.0], [20, 20, 30, 30]])
    assert np.allclose(iou(a, b), [1.0, 0.0], atol=1e-6)


def test_decode_nms_merges_overlapping_boxes():
    # 3 candidates, 3 classes: two overlapping sharks, one boat
    out = np.zeros((1, 7, 3), dtype=np.float32)
    out[0, :4, 0] = [50, 50, 20, 20]
    out[0, :4, 1] = [51, 51, 20, 20]
    out[0, :4, 2] = [200, 200, 30, 30]
    out[0, 4, 0], out[0, 4, 1], out[0, 6, 2] = 0.9, 0.8, 0.7
    dets = decode(out, conf=0.5, iou_thr=0.5)
    assert sorted(d.cls for d in dets) == [0, 2]


def test_tracker_confirms_then_alerts_once():
    tr = IoUTracker()
    det = Detection(np.array([10, 10, 30, 30.0]), 0.9, 0)
    fired = 0
    for _ in range(8):
        for t in tr.update([det]):
            if should_alert(t, {0}, min_hits=5):
                t.alerted = True
                fired += 1
    assert fired == 1
    assert len(tr.tracks) == 1
