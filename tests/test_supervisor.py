from guarita.supervisor import Health, MemoryGuard, metrics_line, process_tree_rss_mb, system_memory


def make_guard(process_mb, system_percent, total_mb=16000.0, max_process=60.0, max_system=95.0):
    return MemoryGuard(max_process, max_system, process_mb=lambda: process_mb,
                       system=lambda: (total_mb, system_percent))


def test_memory_guard_is_quiet_under_the_limits():
    guard = make_guard(process_mb=2000, system_percent=50)
    assert guard.check() is None
    assert guard.last_process_mb == 2000


def test_memory_guard_trips_when_the_collector_passes_its_share_of_ram():
    reason = make_guard(process_mb=9600, system_percent=70).check()   # 60% de 16000
    assert reason and "9600 MB" in reason and "60%" in reason


def test_memory_guard_trips_on_full_system_ram_only_when_the_collector_is_a_big_part_of_it():
    assert make_guard(process_mb=4000, system_percent=96).check()            # 25% da RAM: é ele
    assert make_guard(process_mb=1000, system_percent=99).check() is None    # 6%: culpa de outro programa


def test_memory_guard_rules_turn_off_with_zero():
    assert make_guard(process_mb=15000, system_percent=99, max_process=0, max_system=0).check() is None


def test_real_memory_measurements_are_sane():
    total_mb, percent = system_memory()
    assert total_mb > 0 and 0 <= percent <= 100
    assert 0 < process_tree_rss_mb() < total_mb


def test_health_is_stale_until_the_first_frame_and_after_silence():
    clock = [100.0]
    health = Health(clock=lambda: clock[0])
    assert health.is_healthy(30) is False
    health.touch()
    assert health.is_healthy(30) is True
    clock[0] = 129.0
    assert health.is_healthy(30) is True
    clock[0] = 131.0
    assert health.is_healthy(30) is False


def test_counters_and_metrics_line():
    health = Health()
    health.count("frames", 3)
    health.count("frames")
    health.count("readings")
    assert health.snapshot() == {"frames": 4, "readings": 1}
    line = metrics_line("cam-01", health, ocr_pending=2, outbox_counts={"pending": 5, "delivered": 9, "failed": 1})
    for fragment in ("cam-01", "frames=4", "readings=1", "ocr_pendentes=2", "fila_pendente=5", "entregues=9", "falhas=1"):
        assert fragment in line
