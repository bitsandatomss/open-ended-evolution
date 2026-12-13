"""Local vacancy-dependent resource renewal and crowding on a Moore torus."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from scipy.ndimage import convolve


@dataclass(frozen=True)
class Habitat:
    reserve: int = 1
    recovery: int = 2
    capacity: int = 8
    patches: bool = False

    def __post_init__(self):
        if not (1 <= self.reserve <= 100 and 1 <= self.recovery <= 100
                and 0 <= self.capacity <= 8):
            raise ValueError("reserve and recovery must be 1..100, capacity 0..8")

    def initial(self, grid):
        stock = np.full(grid.shape, self.reserve * self.recovery, dtype=np.int16)
        # In the patch control every resident, including a founder, has paid
        # its first occupancy cost on arrival.
        if self.patches:
            stock[grid != 0] -= self.recovery
        return stock

    def advance(self, grid, proposed, stock, metrics=None):
        # Each site can host one cell. Each admitted cell spends recovery
        # units. Only sites left vacant recover one unit at the end of a tick.
        wants = proposed != 0
        hungry = wants & (stock < self.recovery)
        crowded = np.zeros_like(wants)
        if self.capacity < 8:
            count = convolve((grid != 0).astype(np.uint8), NEIGHBORS, mode="wrap")
            crowded = wants & ~hungry & (count > self.capacity)
        denied = hungry | crowded
        result = np.where(denied, 0, proposed)
        admitted = result != 0
        after = np.minimum(stock + 1, self.reserve * self.recovery)
        after[admitted] = stock[admitted] - self.recovery
        if metrics is not None:
            metrics.update(stock=int(after.sum()), spent=int(admitted.sum()) * self.recovery,
                           renewed=int(np.count_nonzero(~admitted & (stock < after))),
                           hungry=int(hungry.sum()), crowded=int(crowded.sum()))
        return result, after


NEIGHBORS = np.ones((3, 3), dtype=np.uint8)
NEIGHBORS[1, 1] = 0


def advance(engine, grid, habitat, stock, metrics=None):
    if habitat and habitat.patches:
        # Directional positive control. Residents have priority. Contact
        # between two state-one patches changes the eastward offspring.
        source = grid[::3, ::3]
        north = np.roll(source, 1, 0)
        west = np.roll(source, 1, 1)
        contact = (source == 1) & (north == 1) & (west == 0)
        viable = stock[::3, ::3] >= habitat.recovery
        arriving = np.roll(np.where(viable, np.where(contact, 2, source), 0), 1, 1)
        target = np.where(source != 0, source, arriving)
        proposal = np.zeros_like(grid)
        for y in (0, 1):
            for x in (0, 1):
                proposal[y::3, x::3] = target
    else:
        proposal = engine.step(grid.ravel()).reshape(grid.shape)
    if habitat is None:
        return proposal, None
    return habitat.advance(grid, proposal, stock, metrics)


def stock_digest(stocks):
    digest = sha256()
    for stock in stocks:
        digest.update(stock.astype('<i2', copy=False).tobytes())
    return digest.hexdigest()


def first_cycle(frames, stocks):
    """Find the first exact repeat, including the hidden environmental state."""
    seen = {}
    for t, (frame, stock) in enumerate(zip(frames, stocks, strict=True)):
        state = (frame.tobytes(), None if stock is None else stock.tobytes())
        if state in seen:
            return dict(start=seen[state], period=t - seen[state])
        seen[state] = t
    return None
