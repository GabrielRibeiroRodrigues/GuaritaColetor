from types import SimpleNamespace

import numpy as np
import pytest

from guarita.plate_tracking import _grow, plate_iou_distance

matching = pytest.importorskip("ultralytics.tracker.utils.matching")  # só no ambiente completo


def box(x1, y1, x2, y2):
    return SimpleNamespace(tlbr=np.array([x1, y1, x2, y2], dtype=float))


def test_grow_keeps_center_and_scales_size():
    assert _grow([10, 20, 30, 40], 2.0) == [0.0, 10.0, 40.0, 50.0]
    assert _grow([10, 20, 30, 40], 1.0) == [10.0, 20.0, 30.0, 40.0]


def test_moving_plate_matches_with_expanded_boxes():
    # Placa real de um dos vídeos de teste, em dois quadros seguidos (~0,13 s): IoU puro ~0,3.
    a, b = box(1030, 346, 1148, 385), box(1039, 366, 1152, 406)
    pure = plate_iou_distance([a], [b], 1.0)[0, 0]
    grown = plate_iou_distance([a], [b], 2.0)[0, 0]
    assert pure > 0.65            # sem ampliar: não passaria do limiar 0,7 das trilhas novas
    assert grown < 0.5            # ampliada: casa com folga
    assert grown < pure


def test_far_apart_plates_do_not_match():
    a, b = box(0, 0, 100, 40), box(600, 400, 700, 440)
    assert plate_iou_distance([a], [b], 2.0)[0, 0] == pytest.approx(1.0)


def test_empty_inputs_keep_shape():
    assert plate_iou_distance([], [box(0, 0, 1, 1)], 2.0).shape == (0, 1)
    assert plate_iou_distance([box(0, 0, 1, 1)], [], 2.0).shape == (1, 0)
