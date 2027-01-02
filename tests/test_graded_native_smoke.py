"""Offline acceptance-receipt checks; no physical test is claimed here."""
import importlib.util
from pathlib import Path
import sys
import pytest


def test_independent_control_and_receipt_failures(monkeypatch):
    source = Path(__file__).parents[1]/"benchmarks/preset-capacity"
    monkeypatch.syspath_prepend(str(source))
    spec = importlib.util.spec_from_file_location("graded_native_smoke", source/"graded_native_smoke.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    controls = list(module.controls())
    assert len(controls) == 6
    for name, _, graph in controls:
        layers = graph.exact_layers(100_000)
        sizes = list(map(len, layers))
        report = dict(status="COMPLETE", layer_sizes=sizes)
        assert module.check_exact(report, sizes, layers[-1], layers[-2], layers)
        with pytest.raises(RuntimeError, match="INCORRECT_COMPLETION"):
            module.check_exact(dict(report, layer_sizes=sizes[:-1]), sizes, [], [], layers)
        with pytest.raises(RuntimeError, match="INCORRECT_LAYER_PREFIX"):
            module.check_exact(dict(report, layer_sizes=sizes[:-1]+[sizes[-1]+1]), sizes, [], [], layers)
        with pytest.raises(RuntimeError, match="INCOMPLETE_SMALL_LAYER_SAMPLE"):
            module.check_exact(report, sizes, [], layers[-2], layers)
        with pytest.raises(RuntimeError, match="INCORRECT_LAYER_SAMPLE"):
            module.check_exact(report, sizes, layers[-1]+layers[-1], layers[-2], layers)
        assert not module.check_exact(dict(status="INCOMPLETE", layer_sizes=sizes[:1]),
                                      sizes, layers[0], [], layers)
    with pytest.raises(RuntimeError, match="PHYSICAL_PEAK_NOT_OBSERVED"):
        module.physical_peak({})
    module.physical_peak(dict(samples=1))
