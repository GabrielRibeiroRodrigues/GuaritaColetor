import itertools

import cv2
import numpy as np
import pytest

from guarita.capture import FileSource, FrameThrottle, RtspSource


class FakeCap:
    def __init__(self, grabs=(), opened=True, fps=25.0):
        self._grabs = list(grabs)
        self._opened = opened
        self._fps = fps
        self.retrieved = 0
        self.released = False

    def isOpened(self):
        return self._opened

    def grab(self):
        return self._grabs.pop(0) if self._grabs else False

    def retrieve(self):
        self.retrieved += 1
        return True, np.zeros((4, 4, 3), np.uint8)

    def release(self):
        self.released = True

    def get(self, prop):
        return self._fps if prop == cv2.CAP_PROP_FPS else 0.0


def test_throttle_limits_the_rate():
    throttle = FrameThrottle(8)  # intervalo de 0,125 s
    assert [throttle.should_process(t) for t in (0.0, 0.05, 0.13, 0.20, 0.26)] == [True, False, True, False, True]


def test_rtsp_source_skips_frames_with_grab_only():
    cap = FakeCap([True] * 10)
    ticks = itertools.count(0.0, 0.05)
    source = RtspSource("rtsp://x", 8, open_fn=lambda url: cap, clock=lambda: next(ticks))
    first = source.read()
    second = source.read()
    assert first.ts == 0.0
    assert second.ts == pytest.approx(0.15)
    assert cap.retrieved == 2  # os quadros descartados não foram decodificados por completo


def test_rtsp_source_reconnects_with_backoff():
    caps = [FakeCap([False]), FakeCap([True] * 3)]
    opened = []
    mono = [0.0]

    def open_fn(url):
        opened.append(url)
        return caps[len(opened) - 1]

    source = RtspSource("rtsp://x", 8, open_fn=open_fn, monotonic=lambda: mono[0])
    assert source.read() is None                 # 1º grab falha: conexão descartada
    assert caps[0].released
    mono[0] = 0.5
    assert source.read() is None and len(opened) == 1   # ainda em espera (1 s)
    mono[0] = 1.5
    frame = source.read()
    assert frame is not None and len(opened) == 2


def test_rtsp_open_failure_backs_off_exponentially():
    opened = []
    mono = [0.0]

    def open_fn(url):
        opened.append(url)
        return FakeCap(opened=False)

    source = RtspSource("rtsp://x", 8, open_fn=open_fn, monotonic=lambda: mono[0])
    source.read()                                # falha 1 -> próxima tentativa em 1 s
    mono[0] = 1.0
    source.read()                                # falha 2 -> próxima tentativa em 1 + 2 = 3 s
    mono[0] = 2.9
    source.read()
    assert len(opened) == 2
    mono[0] = 3.0
    source.read()
    assert len(opened) == 3


class LiveCap:
    """Câmera 'ao vivo' falsa: grab() espera o próximo quadro (como o RTSP real) e retrieve() devolve o nº dele."""

    def __init__(self, fps=50.0, fail_after=None):
        import threading
        import time
        self._time = time
        self._t0 = time.monotonic()
        self._fps = fps
        self._fail_after = fail_after
        self.idx = -1
        self.retrieved = 0
        self.released = False
        self._lock = threading.Lock()

    def isOpened(self):
        return True

    def grab(self):
        self.idx += 1
        if self._fail_after is not None and self.idx >= self._fail_after:
            return False
        wait = self._t0 + self.idx / self._fps - self._time.monotonic()
        if wait > 0:
            self._time.sleep(wait)
        return True

    def retrieve(self):
        self.retrieved += 1
        return True, np.full((2, 2, 3), self.idx % 256, np.uint8)

    def release(self):
        self.released = True


def test_latest_mode_always_returns_the_newest_frame_even_when_processing_is_slow():
    import time
    cap = LiveCap(fps=50.0)
    stop = [False]
    source = RtspSource("rtsp://x", 8, open_fn=lambda url: cap, latest=True, should_stop=lambda: stop[0])
    try:
        seen = []
        for _ in range(4):
            frame = source.read()
            assert frame is not None
            seen.append(int(frame.image[0, 0, 0]))
            time.sleep(0.3)                        # "detector" lento: 0,3 s por quadro (< 8 fps)
        # Entre um read e outro passam ~15 quadros da câmera: o modo antigo devolveria quadros seguidos
        # (atraso crescente); este pula direto para o mais recente.
        gaps = [b - a for a, b in zip(seen, seen[1:])]
        assert all(g >= 10 for g in gaps), gaps
        assert cap.retrieved == 4                  # só decodifica (retrieve) o que vai ser usado
    finally:
        stop[0] = True


def test_latest_mode_respects_target_fps():
    import time
    cap = LiveCap(fps=50.0)
    stop = [False]
    source = RtspSource("rtsp://x", 5, open_fn=lambda url: cap, latest=True, should_stop=lambda: stop[0])
    try:
        start = time.monotonic()
        stamps = [source.read().ts for _ in range(4)]
        assert all(b - a >= 0.2 - 1e-6 for a, b in zip(stamps, stamps[1:]))   # 5 fps = 0,2 s
        assert time.monotonic() - start < 1.5
    finally:
        stop[0] = True


def test_latest_mode_reconnects_when_the_stream_breaks():
    caps = [LiveCap(fail_after=3), LiveCap()]
    opened = []
    mono = [0.0]
    stop = [False]

    def open_fn(url):
        opened.append(url)
        return caps[len(opened) - 1]

    source = RtspSource("rtsp://x", 50, open_fn=open_fn, latest=True, should_stop=lambda: stop[0],
                        monotonic=lambda: mono[0], wait_s=0.0)
    try:
        import time
        for _ in range(200):                       # até a 1ª conexão falhar e ser descartada
            source.read()
            if caps[0].released:
                break
            time.sleep(0.01)
        assert caps[0].released
        assert source.read() is None and len(opened) == 1    # esperando o backoff (1 s)
        mono[0] = 5.0
        source.read()                                         # reabre
        assert len(opened) == 2
    finally:
        stop[0] = True


def test_file_source_steps_and_reports_video_time():
    cap = FakeCap([True] * 10, fps=25.0)
    source = FileSource("clip.mp4", target_fps=5, open_fn=lambda path: cap)  # 1 a cada 5 quadros
    assert source.fps == 25.0
    assert source.read().ts == 0.0
    assert source.read().ts == pytest.approx(0.2)
    assert source.read() is None
    assert source.exhausted is True
    assert cap.retrieved == 2


def test_file_source_missing_video():
    with pytest.raises(FileNotFoundError):
        FileSource("nada.mp4", 5, open_fn=lambda path: FakeCap(opened=False))


def test_open_rtsp_passes_explicit_timeouts(monkeypatch):
    import cv2
    from guarita import capture
    seen = {}
    monkeypatch.setattr(cv2, "VideoCapture", lambda *args: seen.setdefault("args", args))
    capture.open_rtsp("rtsp://x")
    url, backend, params = seen["args"]
    assert url == "rtsp://x" and backend == cv2.CAP_FFMPEG
    assert params == [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000]
