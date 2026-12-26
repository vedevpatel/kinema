"""Episodes recorded at another rate than the declared fps (lerobot/FineART:
rows and video at 90 Hz, info.json says 30)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from kinema.checks.base import CheckConfig, Severity
from kinema.checks.timestamps import TimestampGridCheck


def _ctx(rates: dict, catalogue: dict | None = None, rows: int = 90, fps: float = 30.0):
    """Loaded episodes stamped at ``rates`` Hz. ``catalogue`` adds unloaded
    episodes as {episode: (length, segment seconds)}."""
    ids = list(rates)
    lengths = {e: rows for e in ids}
    segments = {e: {"cam": (0, 0, 0.0, rows / rates[e])} for e in ids}
    for e, (length, seconds) in (catalogue or {}).items():
        lengths[e] = length
        segments[e] = {"cam": (0, 0, 0.0, seconds)}
    t = np.concatenate([np.arange(rows) / rates[e] for e in ids])
    return SimpleNamespace(
        fps=fps, info={}, present_columns=None, timestamp=t, total_episodes=len(ids),
        video_segments=segments, catalogue_lengths=lengths, episode_ids=lambda: ids,
        rows_for=lambda ep: np.arange(ids.index(ep) * rows, (ids.index(ep) + 1) * rows),
    )


def _run(ctx):
    return TimestampGridCheck().run(ctx, CheckConfig())


@pytest.mark.parametrize("hz", [90.0, 10.0])
def test_even_wrong_rate_is_named_not_called_jitter_or_gaps(hz):
    (finding,) = _run(_ctx({0: 30.0, 1: hz})).findings
    assert finding.severity == Severity.WARN
    assert "declared 30 fps is wrong" in finding.message and f"about {hz:.0f} Hz" in finding.message
    assert "off the" not in finding.message and "dropped-frame" not in finding.message
    assert finding.details["episodes"] == [1]


def test_unloaded_episodes_at_the_same_rate_are_counted_from_metadata():
    ctx = _ctx({0: 30.0, 1: 90.0},
               catalogue={2: (900, 10.0), 3: (900, 30.0), 4: (900, 20.0)})
    (finding,) = _run(ctx).findings
    assert finding.details["catalogue_episodes"] == {"90": [1, 2]}
    assert "2 of 5 episodes in the metadata" in finding.message


def test_metadata_alone_never_claims_a_wrong_rate():
    """A segment a third of the expected length can also be a short video."""
    assert _run(_ctx({0: 30.0}, catalogue={1: (900, 10.0)})).findings == []


def test_uneven_spacing_is_still_off_the_grid():
    ctx = _ctx({0: 30.0})
    ctx.timestamp = ctx.timestamp + np.where(np.arange(90) % 2, 0.02, 0.0)
    (finding,) = _run(ctx).findings
    assert "off the 30 fps grid" in finding.message
