"""Entry point of track L. It is this thin on purpose: a spawned worker has to import the job from
`prometheus.arena.v2.large`, and cannot import a function defined in `__main__`."""

from __future__ import annotations

import sys

from prometheus.arena.v2 import large

if __name__ == "__main__":
    sys.exit(large.main())
