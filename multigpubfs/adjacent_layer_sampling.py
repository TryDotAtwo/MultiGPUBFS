"""Random access to exact BFS layers of certified adjacent swap chains."""

from dataclasses import dataclass
from itertools import accumulate
from random import Random

from .graph_definition import GraphDefinition


_MAX_WIDTH = 32
_MAX_GENERATORS = 4096
_MAX_SAMPLE_STATES = 4096


def _chain_order(generators, width):
    neighbors = [set() for _ in range(width)]
    for generator in generators:
        moved = [i for i, source in enumerate(generator) if i != source]
        if not moved:
            continue
        if len(moved) != 2:
            return None
        first, second = moved
        neighbors[first].add(second)
        neighbors[second].add(first)

    if width == 1:
        return (0,)
    degrees = [len(adjacent) for adjacent in neighbors]
    if degrees.count(1) != 2 or any(degree not in (1, 2) for degree in degrees):
        return None
    # The first endpoint fixes a deterministic orientation. A stray cycle
    # appears as a shorter walk and fails the coverage check.
    position = degrees.index(1)
    order = []
    seen = set()
    while position is not None:
        order.append(position)
        seen.add(position)
        position = next(iter(neighbors[position] - seen), None)
    return tuple(order) if len(order) == width else None


def _inversion_counts(width):
    counts = [(1,)]
    for size in range(1, width + 1):
        previous = counts[-1]
        prefix = tuple(accumulate(previous, initial=0))
        counts.append(tuple(
            prefix[min(depth + 1, len(previous))] - prefix[max(0, depth + 1 - size)]
            for depth in range(len(previous) + size - 1)
        ))
    return tuple(counts)


@dataclass(frozen=True, slots=True)
class AdjacentLayerSampler:
    """Exact BFS layer sizes and uniformly sampled states for a swap chain.

    Number tokens by their order in the start along the coordinate path.
    Swapping neighbors changes the inversion count by one, and removing
    descents reaches the start in exactly that many steps. Each permutation
    has one Lehmer code, whose digit sum is its inversion count. The table
    counts suffix completions of each digit choice and lets us unrank any
    index within a layer without visiting earlier layers.
    """

    _positions: tuple[int, ...]
    _labels: tuple[int, ...]
    _counts: tuple[tuple[int, ...], ...]

    @classmethod
    def certify(cls, graph: GraphDefinition) -> "AdjacentLayerSampler | None":
        """Return a sampler only for the full chain with distinct start labels.

        Identity actions and duplicate swaps preserve the distance contract.
        The bounds keep graph inspection and the integer DP practical at
        startup. Certification costs O(g*n + n^3) time and space for the
        copied actions and O(n^3) table entries, for width n and g generators.
        """
        width = graph.state_elements
        if width > _MAX_WIDTH or graph.generator_count > _MAX_GENERATORS:
            return None
        start = graph.start
        action = graph.action
        if action["kind"] != "permutation" or len(set(start)) != width:
            return None
        positions = _chain_order(action["generators"], width)
        if positions is None:
            return None
        return cls(positions, tuple(start[position] for position in positions), _inversion_counts(width))

    @property
    def layer_sizes(self) -> tuple[int, ...]:
        return self._counts[-1]

    def _layer_size(self, depth):
        if type(depth) is not int or not 0 <= depth < len(self.layer_sizes):
            raise ValueError("depth is outside the certified BFS layers")
        return self.layer_sizes[depth]

    def state_at(self, depth: int, index: int) -> tuple[int, ...]:
        """Return the indexed layer state in original coordinate order."""
        if type(index) is not int or not 0 <= index < self._layer_size(depth):
            raise ValueError("index is outside the BFS layer")
        return self._unrank(depth, index)

    def _unrank(self, depth, index):
        available = list(self._labels)
        state = [0] * len(available)
        for i, position in enumerate(self._positions):
            suffix = self._counts[len(available) - 1]
            first = max(0, depth - len(suffix) + 1)
            last = min(depth, len(available) - 1)
            for digit in range(first, last + 1):
                completions = suffix[depth - digit]
                if index < completions:
                    break
                index -= completions
            state[position] = available.pop(digit)
            depth -= digit
        return tuple(state)

    def sample(self, depth: int, count: int, *, seed: int = 0) -> tuple[tuple[int, ...], ...]:
        """Uniformly sample distinct layer states, up to the size of the layer.

        Sampling uses O(count*n^2) time and O(count*n) space. Each call accepts
        at most 4096 requested states. The seed is explicit and independent of
        the global RNG. Layer sizes may exceed the platform's sequence length.
        """
        return tuple(self.iter_sample(depth, count, seed=seed))

    def iter_sample(self, depth: int, count: int, *, seed: int = 0):
        """Decode one sampled parent at a time so the caller can stop early."""
        size = self._layer_size(depth)
        if type(count) is not int or not 0 <= count <= _MAX_SAMPLE_STATES:
            raise ValueError(f"sample count must be between 0 and {_MAX_SAMPLE_STATES}")
        if type(seed) is not int:
            raise ValueError("sample seed must be an integer")
        count = min(count, size)
        rng = Random(seed)
        chosen = set()
        ranks = []
        # In Floyd's algorithm, each possible k-subset after a step has k
        # equally likely preimages (previous subset, random draw). Shuffling
        # the uniform subset also makes the returned order uniform.
        for last in range(size - count, size):
            index = rng.randrange(last + 1)
            if index in chosen:
                index = last
            chosen.add(index)
            ranks.append(index)
        rng.shuffle(ranks)
        for index in ranks:
            yield self._unrank(depth, index)
