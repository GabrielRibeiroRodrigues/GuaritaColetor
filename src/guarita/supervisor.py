from __future__ import annotations

import threading
import time
from collections import defaultdict


class Health:
    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._last: float | None = None
        self._counters: dict[str, int] = defaultdict(int)
        self._lock = threading.Lock()

    def touch(self) -> None:
        with self._lock:
            self._last = self._clock()

    def count(self, name: str, n: int = 1) -> None:
        with self._lock:
            self._counters[name] += n

    def is_healthy(self, stale_after_s: float) -> bool:
        with self._lock:
            return self._last is not None and self._clock() - self._last < stale_after_s

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counters)


_MB = 1024 * 1024


def process_tree_rss_mb() -> float:
    """Memória física (RSS) do coletor somada à dos filhos (processos do pool de OCR), em MB."""
    import psutil

    me = psutil.Process()
    total = 0
    for proc in (me, *me.children(recursive=True)):
        try:
            total += proc.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass  # filho que acabou de sair (ex.: worker reciclado) não conta
    return total / _MB


def system_memory() -> tuple[float, float]:
    """(RAM total em MB, % da RAM em uso no sistema inteiro)."""
    import psutil

    vm = psutil.virtual_memory()
    return vm.total / _MB, vm.percent


class MemoryGuard:
    """Decide quando o coletor deve se reiniciar para devolver a memória.

    Duas regras (cada uma desliga com 0):
      - o coletor (processo + pool de OCR) passou de `max_process_percent` % da RAM;
      - a RAM do sistema passou de `max_system_percent` % E o coletor é parte relevante disso
        (>= `SYSTEM_RULE_MIN_SHARE` % da RAM) — sem essa condição, outro programa comendo memória
        faria o coletor reiniciar em loop sem resolver nada.
    """

    SYSTEM_RULE_MIN_SHARE = 20.0

    def __init__(self, max_process_percent: float, max_system_percent: float, *,
                 process_mb=process_tree_rss_mb, system=system_memory):
        self.max_process_percent = max_process_percent
        self.max_system_percent = max_system_percent
        self._process_mb = process_mb
        self._system = system
        self.last_process_mb = 0.0

    def check(self) -> str | None:
        """Mede agora; devolve o motivo do reinício, ou None se está tudo bem."""
        total_mb, system_percent = self._system()
        used_mb = self._process_mb()
        self.last_process_mb = used_mb
        share = 100.0 * used_mb / total_mb if total_mb else 0.0
        if self.max_process_percent and share >= self.max_process_percent:
            return (f"coletor usando {used_mb:.0f} MB ({share:.0f}% da RAM; limite "
                    f"{self.max_process_percent:.0f}%)")
        if self.max_system_percent and system_percent >= self.max_system_percent and share >= self.SYSTEM_RULE_MIN_SHARE:
            return (f"RAM do sistema em {system_percent:.0f}% (limite {self.max_system_percent:.0f}%), "
                    f"coletor usando {used_mb:.0f} MB ({share:.0f}%)")
        return None


def metrics_line(camera_id: str, health: Health, ocr_pending: int, outbox_counts: dict[str, int]) -> str:
    snap = health.snapshot()
    return (
        f"[{camera_id}] frames={snap.get('frames', 0)} deteccoes={snap.get('detections', 0)} "
        f"rastreios={snap.get('tracks', 0)} readings={snap.get('readings', 0)} "
        f"ocr_pendentes={ocr_pending} fila_pendente={outbox_counts.get('pending', 0)} "
        f"entregues={outbox_counts.get('delivered', 0)} falhas={outbox_counts.get('failed', 0)}"
    )
