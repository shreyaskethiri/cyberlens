"""Synthetic development runner resource guard, never held-out evaluation."""

import json
from types import SimpleNamespace

import pytest

from reports.m4_standalone import p6_continuous_endurance as runner


def test_synthetic_hd_guard_is_derived_from_measured_pilot_with_reserve():
    assert runner.required_available_bytes(1000, (720, 1280)) == 7_702_708_224
    assert runner.required_available_bytes(1000, (576, 704)) == 5_939_789_824


def test_synthetic_high_resolution_preflight_stops_before_processing(monkeypatch, capsys):
    monkeypatch.setattr(runner.sys, "argv", ["endurance", "--mask", "on",
                                              "--size", "1280x720", "--frames", "1000"])
    monkeypatch.setattr(runner.psutil, "virtual_memory",
                        lambda: SimpleNamespace(available=3 * (1 << 30)))
    monkeypatch.setattr(runner, "run", lambda **_: pytest.fail("processing started"))
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2
    record = json.loads(capsys.readouterr().out)
    assert record["status"] == "BLOCKED_RESOURCE_PREFLIGHT"
    assert record["completed_frames"] == 0
    assert record["size_hw"] == [720, 1280]


def test_synthetic_endurance_preflight_passes_requested_shape(monkeypatch, capsys):
    monkeypatch.setattr(runner.sys, "argv", ["endurance", "--mask", "off",
                                              "--size", "704x576", "--frames", "1000"])
    monkeypatch.setattr(runner.psutil, "virtual_memory",
                        lambda: SimpleNamespace(available=20 * (1 << 30)))
    monkeypatch.setattr(runner, "run", lambda **kwargs: kwargs)
    runner.main()
    assert json.loads(capsys.readouterr().out) == {
        "count": 1000, "seed": 9301, "masks": False, "shape": [576, 704]}
