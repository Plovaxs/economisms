"""A synthetic regime-switching panel in the arena's `Problem` shape, for the track T series and
regime jobs. No real data: every value is drawn from a seeded generator."""

from __future__ import annotations

import numpy as np

from prometheus.arena.v2.problems import Problem


def switching(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    state, y = 0, np.zeros(n)
    for t in range(1, n):
        if rng.random() < (0.03 if state == 0 else 0.15):
            state = 1 - state
        mean = 0.2 if state == 0 else -1.5
        y[t] = mean + 0.4 * y[t - 1] + rng.normal() * (0.5 if state == 0 else 2.0)
    return y


def panel(
    lengths: tuple[int, ...] = (300, 300, 40),
    gap: bool = True,
    start: str | tuple[str, ...] = "1990-02",
) -> Problem:
    """Monthly series; the target of month t + 1 is y[t + 1] and the window's one channel holds
    y up to the decision month t. `gap` removes month 151 of series 0 from the data: the sample
    whose target it is and the sample whose window holds it are both dropped, as the panel rules
    drop every sample touching a missing period."""
    target, windows, series, months = [], [], [], []
    for s, n in enumerate(lengths):
        y = switching(n + 3, s)
        t = np.arange(3, n + 3)  # target index; the window holds y[t-3 .. t-1]
        keep = np.ones(n, dtype=bool)
        if gap and s == 0:
            keep[150:152] = False
        target.append(y[t][keep])
        windows.append(np.stack([y[t - 3], y[t - 2], y[t - 1]], axis=1)[keep][:, :, None])
        series.append(np.full(int(keep.sum()), s))
        first = start if isinstance(start, str) else start[s]
        months.append((np.datetime64(first, "M") + np.arange(n))[keep])
    y_all, s_all, m_all = (np.concatenate(a) for a in (target, series, months))
    w_all = np.concatenate(windows)
    rows = np.arange(len(y_all))
    cut_v, cut_t = np.datetime64("2005-01", "M"), np.datetime64("2010-01", "M")
    validation = rows[(m_all > cut_v) & (m_all < cut_t)]  # the split's gap: 2005-01 dropped
    return Problem(
        name="synthetic",
        title="synthetic",
        track="N",
        kind="regression",
        channel_names=("past",),
        scaled_channels=(True,),
        windows=w_all,
        static=np.zeros((len(y_all), 0)),
        target=y_all,
        series=s_all,
        series_names=tuple(f"s{i}" for i in range(len(lengths))),
        decision_month=m_all - np.timedelta64(1, "M"),
        target_month=m_all,
        train=rows[m_all < cut_v],
        validation=validation,
        test=rows[m_all > cut_t],
        basic={},
        lookbacks=(1, 3),
        target_channel=0,
    )
