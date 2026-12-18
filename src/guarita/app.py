from __future__ import annotations

import logging
import threading
import time

from .config import Config
from .dispatch import OcrDispatcher
from .outbox import Outbox
from .pipeline import Aggregator, CameraRunner, FailureStore, drain_results
from .sender import ApiClient, run_sender
from .supervisor import Health, MemoryGuard, metrics_line

log = logging.getLogger(__name__)


class App:
    def __init__(self, cfg: Config, *, source_factory, detector_factory, executor_factory,
                 client: ApiClient, outbox: Outbox, stop_event: threading.Event | None = None, on_frame=None,
                 on_reading=None, memory_guard: MemoryGuard | None = None):
        self.cfg = cfg
        self._client = client
        self._outbox = outbox
        self._on_reading = on_reading
        self._memory_guard = memory_guard
        # Motivo do reinício pedido pelo guarda de memória (None = parada normal).
        self.restart_reason: str | None = None
        self.stop_event = threading.Event() if stop_event is None else stop_event
        self._camera_threads: list[threading.Thread] = []
        self._results_thread: threading.Thread | None = None
        self._other_threads: list[threading.Thread] = []
        # Detectores e fontes ANTES do pool de OCR: se os pesos faltarem (ou o RTSP não abrir), o erro
        # sobe sem deixar processos de trabalho órfãos, porque o pool ainda não existe.
        detectors = {c.id: detector_factory(c) for c in cfg.cameras}
        sources = {c.id: source_factory(c) for c in cfg.cameras}
        self.dispatcher = OcrDispatcher(executor_factory, cfg.pipeline.ocr_timeout_s, workers=cfg.pipeline.ocr_workers)
        try:
            self._failures = FailureStore(cfg.pipeline.failures_dir, cfg.pipeline.failures_ttl_h)
            self.health = {c.id: Health() for c in cfg.cameras}
            self._aggregators = {c.id: Aggregator(c, cfg.pipeline, self._failures, outbox.add) for c in cfg.cameras}
            self._runners = {
                c.id: CameraRunner(c, cfg.pipeline, sources[c.id], detectors[c.id], self.dispatcher,
                                   self.health[c.id], on_frame=on_frame)
                for c in cfg.cameras
            }
            self._api_keys = {c.id: c.api_key for c in cfg.cameras}
        except BaseException:
            self.dispatcher.shutdown()      # nada de pool órfão se a montagem falhar no meio
            raise

    def start(self, warmup_timeout_s: float = 120.0) -> None:
        # Aquece o pool de OCR (spawn + carga do PaddleOCR) antes de abrir as câmeras.
        if not self.dispatcher.wait_ready(warmup_timeout_s, stop_event=self.stop_event):
            if self.stop_event.is_set():
                log.warning("Parada pedida durante o aquecimento do OCR; as câmeras não foram abertas")
                return
            reason = self.dispatcher.failure_reason or f"o pool não ficou pronto em {warmup_timeout_s:.0f} s"
            raise RuntimeError(
                f"O pool de OCR não aqueceu: {reason}. O coletor não abre as câmeras sem OCR "
                "(verifique a instalação do PaddleOCR e a memória disponível).")
        for camera in self.cfg.cameras:
            thread = threading.Thread(target=self._camera_loop, args=(camera.id,), name=f"camera-{camera.id}", daemon=True)
            thread.start()
            self._camera_threads.append(thread)
        self._results_thread = threading.Thread(target=self._results_loop, name="resultados", daemon=True)
        self._results_thread.start()
        loops = [("envio", self._sender_loop), ("supervisor", self._supervisor_loop)]
        if self._memory_guard is not None:
            loops.append(("memoria", self._memory_loop))
        for name, target in loops:
            thread = threading.Thread(target=target, name=name, daemon=True)
            thread.start()
            self._other_threads.append(thread)

    def stop(self) -> None:
        self.stop_event.set()
        try:
            for thread in self._camera_threads:
                thread.join(timeout=10)
                if thread.is_alive():
                    log.error("Thread %s não parou em 10 s; encerrando mesmo assim (TrackManager tem lock)", thread.name)
            for runner in self._runners.values():
                try:
                    runner.finish()
                except Exception:  # noqa: BLE001
                    log.exception("Erro ao fechar as trilhas na parada")
            if self._results_thread:
                self._results_thread.join(timeout=10)
            deadline = time.monotonic() + self.cfg.pipeline.ocr_timeout_s + 5
            while self.dispatcher.pending_count() and time.monotonic() < deadline:
                self._drain()
                time.sleep(0.1)
            self._drain()
        except Exception:  # noqa: BLE001
            log.exception("Erro durante o encerramento")
        finally:
            try:
                for thread in self._other_threads:
                    thread.join(timeout=10)
            finally:
                self.dispatcher.shutdown()

    def _drain(self) -> None:
        for reading in drain_results(self.dispatcher, self._aggregators, self._outbox):
            self.health[reading.camera_id].count("readings")
            if self._on_reading:
                self._on_reading(reading)

    def _camera_loop(self, camera_id: str) -> None:
        runner = self._runners[camera_id]
        while not self.stop_event.is_set():
            try:
                state = runner.step()
            except Exception:
                log.exception("Erro no processamento da câmera %s", camera_id)
                self.stop_event.wait(1.0)
                continue
            if state == "done":
                runner.finish()
                log.info("Fonte da câmera %s terminou", camera_id)
                return
            if state == "idle":
                self.stop_event.wait(0.05)

    def _results_loop(self) -> None:
        last_housekeeping = time.monotonic()
        while not self.stop_event.is_set():
            try:
                self._drain()
                if time.monotonic() - last_housekeeping > 3600:
                    last_housekeeping = time.monotonic()  # antes das purgas: uma falha não reexecuta a cada 0,2 s
                    self._outbox.purge_delivered(self.cfg.outbox.delivered_ttl_h * 3600)
                    self._failures.purge()
            except Exception:
                log.exception("Erro ao processar resultados do OCR")
            self.stop_event.wait(0.2)

    def _sender_loop(self) -> None:
        run_sender(self._outbox, self._client, self._api_keys, self.stop_event)

    def _supervisor_loop(self) -> None:
        while not self.stop_event.is_set():
            for camera in self.cfg.cameras:
                health = self.health[camera.id]
                if health.is_healthy(self.cfg.stale_after_s):
                    if self._client.heartbeat(camera.api_key):
                        health.count("heartbeats")
                else:
                    log.warning("Câmera %s sem quadros há mais de %.0f s; heartbeat suspenso",
                                camera.id, self.cfg.stale_after_s)
                log.info(metrics_line(camera.id, health, self.dispatcher.pending_count(), self._outbox.counts()))
            if self._memory_guard is not None:
                log.info("memoria_coletor_mb=%.0f", self._memory_guard.last_process_mb)
            self.stop_event.wait(self.cfg.heartbeat_interval_s)

    def _memory_loop(self) -> None:
        """Se a memória passar do limite, encerra tudo para o gerenciador (iniciar.ps1 -Sempre / NSSM)
        subir um processo limpo. Leituras em andamento se perdem; a fila de envio fica no SQLite."""
        guard = self._memory_guard
        while not self.stop_event.wait(self.cfg.memory.check_interval_s):
            try:
                reason = guard.check()
            except Exception:  # noqa: BLE001
                log.exception("Erro ao medir a memória")
                continue
            if reason:
                log.error("Memória no limite (%s): reiniciando o coletor para liberar tudo. Leituras em "
                          "andamento podem ser perdidas; a fila de envio é preservada.", reason)
                self.restart_reason = reason
                self.stop_event.set()
                return
