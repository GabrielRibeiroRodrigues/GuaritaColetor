"""Processo vigia: mantém o coletor sempre rodando.

`python -m guarita` roda este vigia, que é leve (não carrega YOLO, torch nem PaddleOCR) e sobe o coletor
de verdade (`guarita.collector`) como processo filho. Quando o filho sai porque a memória encheu
(código 4), o vigia sobe outro processo limpo na hora — a memória do anterior volta inteira para o
sistema operacional. Se o coletor cair por outro motivo, ele também é reiniciado.

Só para de vez quando: a parada é pedida (Ctrl+C / código 0) ou a configuração é inválida (código 2,
reiniciar não resolve).
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import time

EXIT_OK = 0
EXIT_CONFIG = 2
EXIT_MEMORY_RESTART = 4

MEMORY_RESTART_DELAY_S = 3.0     # só o tempo de o Windows devolver a memória do processo anterior
CRASH_RESTART_DELAY_S = 15.0     # queda inesperada: espera um pouco para não girar em falso
CHILD_STOP_TIMEOUT_S = 120.0     # Ctrl+C: tempo para o coletor encerrar sozinho antes de ser morto
PARENT_PID_ENV = "GUARITA_VIGIA_PID"

log = logging.getLogger("guarita.vigia")


def _setup_logging(log_dir: str = "logs") -> None:
    os.makedirs(log_dir, exist_ok=True)
    # Arquivo próprio: o guarita.log é do coletor (rotativo) e dois processos rotacionando o mesmo
    # arquivo no Windows dá erro de arquivo em uso. Aqui são poucas linhas (uma por reinício).
    handlers = [logging.FileHandler(os.path.join(log_dir, "vigia.log"), encoding="utf-8"), logging.StreamHandler()]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", handlers=handlers)


def _run_collector(argv: list[str]) -> int | None:
    """Roda o coletor até ele sair. Devolve o código de saída, ou None se a parada foi pedida (Ctrl+C)."""
    env = dict(os.environ, **{PARENT_PID_ENV: str(os.getpid())})
    proc = subprocess.Popen([sys.executable, "-m", "guarita.collector", *argv], env=env)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        # O Ctrl+C chega também ao coletor (mesmo console): dá tempo para ele encerrar direito.
        log.info("Parada pedida; aguardando o coletor encerrar…")
        try:
            proc.wait(timeout=CHILD_STOP_TIMEOUT_S)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            proc.kill()
            proc.wait()
        return None


def run(argv: list[str] | None = None, *, run_collector=_run_collector, sleep=time.sleep) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    memory_restarts = 0
    crash_restarts = 0
    log.info("Vigia iniciado (pid %d); o coletor será reiniciado automaticamente se a memória encher ou se cair",
             os.getpid())
    while True:
        try:
            code = run_collector(argv)
        except KeyboardInterrupt:
            code = None
        if code is None or code == EXIT_OK:
            log.info("Coletor parado a pedido; vigia encerrando")
            return EXIT_OK
        if code == EXIT_CONFIG:
            log.error("Configuração inválida (veja logs/guarita.log); corrija o config.toml/.env. Vigia encerrando")
            return EXIT_CONFIG
        try:
            if code == EXIT_MEMORY_RESTART:
                memory_restarts += 1
                log.warning("Memória cheia: reinício nº %d do coletor para limpar a memória; voltando em %.0f s",
                            memory_restarts, MEMORY_RESTART_DELAY_S)
                sleep(MEMORY_RESTART_DELAY_S)
            else:
                crash_restarts += 1
                log.error("Coletor saiu com código %s (queda nº %d); reiniciando em %.0f s",
                          code, crash_restarts, CRASH_RESTART_DELAY_S)
                sleep(CRASH_RESTART_DELAY_S)
        except KeyboardInterrupt:
            log.info("Parada pedida durante a espera; vigia encerrando")
            return EXIT_OK


def main() -> int:
    _setup_logging()
    return run()
