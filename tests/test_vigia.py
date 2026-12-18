from guarita import vigia


def scripted(codes):
    """run_collector falso: devolve os códigos em ordem e registra cada chamada."""
    calls = []

    def run_collector(argv):
        calls.append(list(argv))
        code = codes.pop(0)
        if isinstance(code, BaseException):
            raise code
        return code

    return run_collector, calls


def test_memory_restart_brings_the_collector_back_until_a_normal_stop():
    run_collector, calls = scripted([4, 4, 4, 0])
    sleeps = []
    assert vigia.run(["--config", "c.toml"], run_collector=run_collector, sleep=sleeps.append) == 0
    assert len(calls) == 4 and all(c == ["--config", "c.toml"] for c in calls)
    assert sleeps == [vigia.MEMORY_RESTART_DELAY_S] * 3


def test_crashes_are_restarted_with_a_longer_delay():
    run_collector, calls = scripted([1, 3, -1073741819, 0])   # erro, partida abortada, access violation
    sleeps = []
    assert vigia.run([], run_collector=run_collector, sleep=sleeps.append) == 0
    assert len(calls) == 4
    assert sleeps == [vigia.CRASH_RESTART_DELAY_S] * 3


def test_invalid_config_is_not_restarted():
    run_collector, calls = scripted([2])
    assert vigia.run([], run_collector=run_collector, sleep=lambda s: None) == 2
    assert len(calls) == 1


def test_ctrl_c_stops_the_watcher():
    run_collector, calls = scripted([4, None])          # None = parada pedida durante a execução
    assert vigia.run([], run_collector=run_collector, sleep=lambda s: None) == 0
    assert len(calls) == 2

    run_collector, calls = scripted([KeyboardInterrupt()])
    assert vigia.run([], run_collector=run_collector, sleep=lambda s: None) == 0


def test_ctrl_c_during_the_restart_wait_stops_the_watcher():
    run_collector, calls = scripted([4, 0])

    def interrupted_sleep(seconds):
        raise KeyboardInterrupt

    assert vigia.run([], run_collector=run_collector, sleep=interrupted_sleep) == 0
    assert len(calls) == 1


def test_real_child_process_exit_code_is_passed_through(monkeypatch):
    """_run_collector roda um processo de verdade e devolve o código dele (coletor trocado por um script)."""
    import subprocess
    import sys

    real_popen = subprocess.Popen
    seen_env = {}

    def fake_popen(cmd, env=None):
        assert cmd[1:3] == ["-m", "guarita.collector"]
        seen_env.update(env)
        return real_popen([sys.executable, "-c", "raise SystemExit(4)"], env=env)

    monkeypatch.setattr(vigia.subprocess, "Popen", fake_popen)
    assert vigia._run_collector(["--config", "x.toml"]) == 4
    import os
    assert seen_env[vigia.PARENT_PID_ENV] == str(os.getpid())
