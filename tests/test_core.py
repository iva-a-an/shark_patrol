import numpy as np

from shark_patrol.alerts import should_alert
from shark_patrol.detector import Detection, decode, iou, merge, tile_windows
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


def test_tile_windows_cover_frame_with_edge_flush():
    wins = tile_windows(720, 1280, 640, overlap=0.2)
    assert all(x2 - x1 == 640 and y2 - y1 == 640 for x1, y1, x2, y2 in wins)
    assert max(w[2] for w in wins) == 1280 and max(w[3] for w in wins) == 720
    assert len(wins) == 3 * 2
    assert tile_windows(480, 640, 640) == [(0, 0, 640, 480)]


def test_merge_dedupes_same_shark_seen_in_two_tiles():
    a = Detection(np.array([600, 100, 660, 130.0]), 0.8, 0)
    b = Detection(np.array([602, 101, 661, 131.0]), 0.6, 0)
    c = Detection(np.array([600, 100, 660, 130.0]), 0.7, 1)  # other class kept
    kept = merge([a, b, c], iou_thr=0.5)
    assert sorted((d.cls, d.score) for d in kept) == [(0, 0.8), (1, 0.7)]
