"""Synthetic helper tests for development-only guarded P6 endurance."""

from types import SimpleNamespace

from reports.m4_standalone.p6_guarded_endurance import (
    _process_tree_rss, _required_available_bytes, _terminate_process_tree,
)
from reports.m4_standalone.p6_continuous_endurance import required_available_bytes


def test_synthetic_supervisor_and_worker_resource_guards_match():
    for shape in ((576, 704), (720, 1280)):
        assert _required_available_bytes(1000, shape) == required_available_bytes(1000, shape)


class _FakeProcess:
    def __init__(self, rss, children=(), log=None):
        self.rss = rss
        self.descendants = children
        self.log = log

    def children(self, recursive=False):
        assert recursive
        return self.descendants

    def memory_info(self):
        return SimpleNamespace(rss=self.rss)

    def terminate(self):
        self.log.append(self.rss)


def test_synthetic_resource_watchdog_counts_windows_launcher_descendant():
    worker = _FakeProcess(5000)
    launcher = _FakeProcess(100, (worker,))
    assert _process_tree_rss(launcher) == 5100


def test_synthetic_resource_watchdog_stops_worker_before_launcher():
    log = []
    worker = _FakeProcess(5000, log=log)
    launcher = _FakeProcess(100, (worker,), log)
    _terminate_process_tree(launcher)
    assert log == [5000, 100]
