# Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.


import numpy as np
import pytest

from celeris.plotstyle import background_reports, report_figure


def test_reports_copy_inputs_and_wait(tmp_path):
    data = np.arange(4)
    with background_reports():
        report_figure(np.save, tmp_path / "one.npy", data)
        data[:] = 1
        report_figure(np.save, tmp_path / "two.npy", data)
    np.testing.assert_array_equal(np.load(tmp_path / "one.npy"), np.arange(4))
    np.testing.assert_array_equal(np.load(tmp_path / "two.npy"), data)


def test_failed_reports_restore_synchronous_calls():
    with pytest.raises(ValueError, match="failure"):
        with background_reports():
            report_figure(int, "failure")
    assert report_figure(str, 42) == "42"


def test_selection_plot_unchanged(tmp_path):
    from celeris.jobs_class2d import _selection_figure

    args = (np.random.default_rng(11).normal(size=(3, 32, 32)), np.array([10, 20, 30]),
            [2, 1], "Selected classes", "two of three")
    _selection_figure(tmp_path / "sync.png", *args)
    with background_reports():
        _selection_figure(tmp_path / "async.png", *args)
    for suffix in (".png", ".plot.json"):
        assert (tmp_path / ("sync" + suffix)).read_bytes() == (tmp_path / ("async" + suffix)).read_bytes()


def test_queue_keeps_last_write_and_propagates_early_failure(tmp_path):
    path = tmp_path / "series.npy"
    with background_reports():
        for i in range(8):
            report_figure(np.save, path, np.array([i]))
    np.testing.assert_array_equal(np.load(path), [7])
    with pytest.raises(ValueError, match="bad plot"):
        with background_reports():
            report_figure(int, "bad plot")
            for i in range(8):
                report_figure(np.save, path, np.array([i]))
