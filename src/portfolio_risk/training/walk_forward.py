"""Walk-forward (rolling-origin) validation splits.

Time-series models must never be evaluated on data that precedes their training
window. ``walk_forward_splits`` yields chronological train/val/test index ranges;
each fold's test segment is strictly after its train+val data.

- ``expanding=True``  : training window is anchored at 0 and grows each fold.
- ``expanding=False`` : fixed-length training window that rolls forward.

Index conventions: ranges are half-open ``[start, end)``.
- train : ``[train_start, train_end)``
- val   : ``[train_end, val_end)``
- test  : ``[val_end, test_end)``
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional


@dataclass(frozen=True)
class WalkForwardSplit:
    train_start: int
    train_end: int   # exclusive; also val start
    val_end: int     # exclusive; also test start
    test_end: int    # exclusive
    fold: int

    @property
    def train_range(self) -> range:
        return range(self.train_start, self.train_end)

    @property
    def val_range(self) -> range:
        return range(self.train_end, self.val_end)

    @property
    def test_range(self) -> range:
        return range(self.val_end, self.test_end)


def walk_forward_splits(
    n: int,
    train_size: int,
    val_size: int,
    test_size: int,
    step: Optional[int] = None,
    expanding: bool = True,
) -> Iterator[WalkForwardSplit]:
    """Yield :class:`WalkForwardSplit` folds covering ``n`` timesteps.

    ``step`` (how far the origin advances each fold) defaults to ``test_size``,
    giving non-overlapping test segments.
    """
    if min(train_size, val_size, test_size) <= 0:
        raise ValueError("train/val/test sizes must be positive")
    step = step or test_size

    fold = 0
    while True:
        if expanding:
            train_start = 0
            train_end = train_size + fold * step
        else:
            train_start = fold * step
            train_end = train_start + train_size
        val_end = train_end + val_size
        test_end = val_end + test_size
        if test_end > n:
            break
        yield WalkForwardSplit(train_start, train_end, val_end, test_end, fold)
        fold += 1
