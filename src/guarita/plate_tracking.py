"""Ajuste do ByteTrack (ultralytics 8.0.114) para placas.

O ByteTrack original casa cada caixa com a trilha do quadro anterior por `1 - IoU * confiança`
(`fuse_score`). Isso foi pensado para detectores de pessoas, com confiança ~0.9. O detector de placas
dá 0.25-0.7: com confiança 0.4 a placa precisaria de IoU >= 0.75 entre quadros seguidos para uma trilha
nova ser confirmada — quase impossível com o carro andando. Resultado medido nos vídeos de teste: o YOLO
via a placa em 19 quadros e só 2 saíam do ByteTrack, cada um com um id diferente (carro perdido ou lido
duas vezes).

Com `fuse_score: false` no YAML do rastreador, a distância passa a ser só `1 - IoU`, calculada com as
caixas ampliadas `box_expand` vezes em volta do centro (placas são pequenas: um deslocamento curto já
zerava a sobreposição). Sem essas chaves no YAML, o ByteTrack continua exatamente como era.
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)
_patched = False


def _grow(tlbr, factor: float):
    x1, y1, x2, y2 = tlbr
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    hw, hh = (x2 - x1) * factor / 2.0, (y2 - y1) * factor / 2.0
    return [cx - hw, cy - hh, cx + hw, cy + hh]


def plate_iou_distance(tracks, detections, factor: float) -> np.ndarray:
    """1 - IoU das caixas ampliadas `factor` vezes (sem misturar a confiança do detector)."""
    from ultralytics.tracker.utils import matching

    a = [_grow(t.tlbr, factor) for t in tracks]
    b = [_grow(d.tlbr, factor) for d in detections]
    return 1.0 - matching.ious(a, b)


def patch_bytetrack() -> None:
    """Liga o ajuste no BYTETracker (uma vez por processo); só age quando o YAML pede `fuse_score: false`."""
    global _patched
    if _patched:
        return
    try:
        from ultralytics.tracker.trackers.byte_tracker import BYTETracker
    except Exception as exc:  # noqa: BLE001 - versão do ultralytics sem este módulo: segue sem ajuste
        log.warning("Ajuste do ByteTrack para placas não aplicado: %s", exc)
        return
    original = BYTETracker.get_dists

    def get_dists(self, tracks, detections):
        if getattr(self.args, "fuse_score", True) is False:
            return plate_iou_distance(tracks, detections, float(getattr(self.args, "box_expand", 1.0)))
        return original(self, tracks, detections)

    BYTETracker.get_dists = get_dists
    _patched = True
