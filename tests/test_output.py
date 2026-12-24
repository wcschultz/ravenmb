import logging
import tracemalloc
from types import SimpleNamespace

from ravenmb import output


def test_plot_candidates_memory_check_collects_and_reports(monkeypatch, caplog):
    candidate = SimpleNamespace(index=7)
    collected = []

    def fake_plot_candidates(candidates, image_model, save_figures, after_candidate):
        after_candidate(candidate)

    monkeypatch.setattr(output, "_plot_candidates", fake_plot_candidates)
    monkeypatch.setattr("gc.collect", lambda: collected.append(True) or 3)

    was_tracing = tracemalloc.is_tracing()
    with caplog.at_level(logging.INFO, logger="ravenmb.output"):
        output.plot_candidates([], None, save_figures=True, check_memory=True)

    assert collected == [True]
    assert "Candidate 7:" in caplog.text
    assert "open figures []" in caplog.text
    assert tracemalloc.is_tracing() is was_tracing
