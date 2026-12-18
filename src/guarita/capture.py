from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Frame:
    image: np.ndarray
    ts: float


class FrameThrottle:
    def __init__(self, target_fps: float):
        self._interval = 1.0 / target_fps
        self._last: float | None = None

    def should_process(self, ts: float) -> bool:
        if self._last is None or ts - self._last >= self._interval - 1e-9:
            self._last = ts
            return True
        return False


RTSP_TIMEOUT_MS = 5000


def open_rtsp(url: str):
    """Abre o RTSP com timeouts explícitos de abertura e de leitura (o `stimeout` do FFmpeg foi removido)."""
    return cv2.VideoCapture(url, cv2.CAP_FFMPEG, [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, RTSP_TIMEOUT_MS, cv2.CAP_PROP_READ_TIMEOUT_MSEC, RTSP_TIMEOUT_MS])


class RtspSource:
    """Lê a câmera RTSP.

    `latest=True` (o que o coletor usa): uma thread puxa (`grab`) todos os quadros que a câmera manda e o
    `read()` devolve sempre o MAIS RECENTE. Sem isso, quando o processamento é mais lento que o
    `target_fps` (ex.: i5-2400 processando ~6,8 quadros/s de uma câmera a 25 fps), o laço só puxava um
    quadro da câmera para cada quadro processado: o resto acumulava no buffer da conexão e o coletor ia
    ficando cada vez mais atrasado (~0,7 s a cada segundo, medido em simulação) até o buffer estourar e
    trechos de vídeo — e os carros neles — serem descartados.

    `latest=False`: o modo síncrono original (grab -> retrieve no mesmo laço).
    """
    exhausted = False

    def __init__(self, url: str, target_fps: float, open_fn=open_rtsp, clock=time.time,
                 monotonic=time.monotonic, max_backoff_s: float = 30.0, should_stop=lambda: False,
                 latest: bool = False, wait_s: float = 0.5):
        self._url = url
        self._open_fn = open_fn
        self._clock = clock
        self._monotonic = monotonic
        self._max_backoff = max_backoff_s
        self._should_stop = should_stop
        self._throttle = FrameThrottle(target_fps)
        self._interval = 1.0 / target_fps
        self._cap = None
        self._failures = 0
        self._next_open = 0.0
        # modo "quadro mais recente": só a thread de grab mexe no VideoCapture (que não é thread-safe)
        self._latest = latest
        self._wait_s = wait_s                 # quanto o read() espera um quadro novo antes de devolver None
        self._cond = threading.Condition()
        self._want = False                    # o read() pediu um quadro: a thread decodifica o próximo
        self._ready: Frame | None = None      # quadro entregue pela thread
        self._last_return_ts: float | None = None
        self._grab_failed = False
        self._grabber: threading.Thread | None = None

    def _schedule_retry(self) -> None:
        self._failures += 1
        delay = min(self._max_backoff, 2 ** (self._failures - 1))
        self._next_open = self._monotonic() + delay
        log.warning("Câmera indisponível; nova tentativa em %.0f s", delay)

    def _drop(self) -> None:
        if self._latest:
            with self._cond:
                self._cap = None          # a thread de grab percebe, sai e libera o VideoCapture ela mesma
                self._want = False
                self._cond.notify_all()
        else:
            if self._cap is not None:
                self._cap.release()
            self._cap = None
        self._schedule_retry()

    def _grab_loop(self, cap) -> None:
        """Thread: puxa (grab) todos os quadros da câmera; só decodifica (retrieve) quando o read() pede um,
        e então entrega o quadro que acabou de chegar — o mais recente."""
        try:
            while not self._should_stop() and self._cap is cap:
                ok = cap.grab()
                ts = self._clock()
                with self._cond:
                    if not ok:
                        self._grab_failed = True
                        self._cond.notify_all()
                        return
                    if self._want and self._cap is cap:
                        ok, image = cap.retrieve()
                        if not ok or image is None:
                            self._grab_failed = True
                            self._cond.notify_all()
                            return
                        self._ready = Frame(image, ts)
                        self._want = False
                        self._cond.notify_all()
        finally:
            cap.release()

    def _read_latest(self) -> Frame | None:
        with self._cond:
            # respeita o target_fps: não pede quadro antes do intervalo
            if self._last_return_ts is not None:
                due = self._last_return_ts + self._interval
                while not self._should_stop() and not self._grab_failed:
                    wait = due - self._clock()
                    if wait <= 1e-9:
                        break
                    self._cond.wait(min(wait, 0.05))
            deadline = self._monotonic() + self._wait_s
            self._ready = None
            self._want = True
            while not self._should_stop():
                if self._grab_failed:
                    break
                if self._ready is not None:
                    frame, self._ready = self._ready, None
                    self._last_return_ts = frame.ts
                    return frame
                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    self._want = False
                    return None  # sem quadro novo agora; o CameraRunner tenta de novo
                self._cond.wait(min(remaining, 0.05))
            else:
                self._want = False
                return None
        self._drop()  # grab/retrieve falhou: reconecta com espera crescente
        return None

    def read(self) -> Frame | None:
        if self._cap is None:
            if self._monotonic() < self._next_open:
                return None
            cap = self._open_fn(self._url)
            if not cap.isOpened():
                cap.release()
                self._schedule_retry()
                return None
            self._cap = cap
            self._failures = 0
            log.info("Conectado ao stream da câmera")
            if self._latest:
                self._grab_failed = False
                self._want = False
                self._ready = None
                self._grabber = threading.Thread(target=self._grab_loop, args=(cap,), name="camera-grab",
                                                 daemon=True)
                self._grabber.start()
        if self._latest:
            return self._read_latest()
        while not self._should_stop():
            if not self._cap.grab():
                self._drop()
                return None
            ts = self._clock()
            if self._throttle.should_process(ts):
                ok, image = self._cap.retrieve()
                if ok and image is not None:
                    return Frame(image, ts)
                self._drop()
                return None
        return None


class FileSource:
    def __init__(self, path: str, target_fps: float, open_fn=cv2.VideoCapture):
        self._cap = open_fn(path)
        if not self._cap.isOpened():
            raise FileNotFoundError(f"Não foi possível abrir o vídeo: {path}")
        self.fps = float(self._cap.get(cv2.CAP_PROP_FPS)) or 25.0
        self._step = max(1, round(self.fps / target_fps))
        self._index = -1
        self.exhausted = False

    def read(self) -> Frame | None:
        while True:
            self._index += 1
            if not self._cap.grab():
                self.exhausted = True
                return None
            if self._index % self._step == 0:
                ok, image = self._cap.retrieve()
                if ok:
                    return Frame(image, self._index / self.fps)
