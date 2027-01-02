"""Certified matrix orbits indexed by the value of a radix word."""

from bisect import bisect_right
from dataclasses import dataclass, replace
from heapq import merge
from itertools import combinations, islice, product, repeat
from sys import getsizeof
from math import comb, gcd

from .graph_definition import I64_MAX
from .structural_storage import ProofStorage, ProofStorageExceeded


@dataclass(frozen=True)
class RadixLayers:
    modulus: int
    domain: int
    labels: tuple
    differences: tuple
    projection: tuple
    digit_labels: tuple
    resets: tuple = ()  # (original label, destination digit)
    idle: tuple = ()
    digit_decoder: object | None = None
    backend = "analytic_matrix_radix"

    def path_targets(self, targets, check):
        origin = _project(self.projection, self.differences[0], self.modulus)
        step = _project(self.projection, self.differences[1], self.modulus)
        divisor = gcd(step, self.modulus)
        inverse = pow(step // divisor, -1, self.domain)
        for index, target in targets:
            check()
            offset = (_project(self.projection, target, self.modulus) - origin) % self.modulus
            if offset % divisor:
                continue
            value = (offset // divisor) * inverse % self.domain
            if self.decode(value) != tuple(target):
                continue
            distance, remaining = 0, value
            while remaining:
                remaining //= len(self.labels)
                distance += 1
            yield distance, index, target, value

    def words(self, value, length, check):
        yield from self._suffixes(value, length, 0, check)
        if not self.resets:
            return
        # The last constant action discards an arbitrary prefix. It puts
        # its own digit in the accumulator before the remaining letters.
        alphabet = tuple(i for i, _ in self.resets) + self.idle + sum(self.digit_labels, ())
        for size in range(length - 1, -1, -1):
            check()
            if value >= len(self.labels) ** (size + 1):
                break
            for reset, digit in self.resets:
                for suffix in self._suffixes(value, size, digit, check):
                    for prefix in product(alphabet, repeat=length - size - 1):
                        check()
                        yield prefix + (reset,) + suffix

    def _suffixes(self, value, size, start, check):
        # With k actual digits the destination is start*b**k + code
        # modulo the period. Insert identities only for matching codes.
        b = len(self.labels)
        span = b ** size
        for k in range(size, -1, -1):
            check()
            for code in range((value - start*span) % self.domain, span, self.domain):
                digits = []
                for _ in range(k):
                    code, digit = divmod(code, b)
                    digits.append(self.digit_labels[digit])
                digits.reverse()
                if k == size:
                    for word in product(*digits):
                        check()
                        yield word
                    continue
                for positions in combinations(range(size), k):
                    choices = [self.idle] * size
                    for pos, labels in zip(positions, digits):
                        choices[pos] = labels
                    for word in product(*choices):
                        check()
                        yield word
            if not self.idle:
                break
            span //= b

    def nearest(self, targets, check):
        best = min(self.path_targets(targets, check), key=lambda x: x[:2], default=None)
        if best is None:
            return None
        distance, index, target, value = best
        return distance, index, target, next(self.words(value, distance, check))

    def decode(self, value, order=0):
        if self.digit_decoder is not None:
            if not order:
                return self.digit_decoder.decode(value)
            # Exact forward difference of the direct digit decoder.
            rows = [self.digit_decoder.decode(value + i) for i in range(order + 1)]
            return tuple(sum((-1)**(order-i) * comb(order, i) * v for i, v in enumerate(col)) % self.modulus
                         for col in zip(*rows))
        weights = [comb(value, k) % self.modulus for k in range(len(self.differences)-order)]
        return tuple(sum(w*x for w, x in zip(weights, column)) % self.modulus
                     for column in zip(*self.differences[order:]))

    def layer_sizes(self):
        covered = 1
        sizes = [1]
        while covered < self.domain:
            end = min(self.domain, covered * len(self.labels))
            sizes.append(end - covered)
            covered = end
        return tuple(sizes)

    def interval(self, depth):
        b = len(self.labels)
        return (0 if depth == 0 else b**(depth-1), min(self.domain, b**depth))

    def iter_layer_states(self, depth):
        lo, hi = self.interval(depth)
        for value in range(lo, hi):
            yield self.decode(value)

    def archive_blocks(self, depth):
        yield from self._blocks(*self.interval(depth))

    def _blocks(self, lo, hi):
        if self.digit_decoder is not None:
            import struct
            pack = struct.Struct("<" + "q"*len(self.differences[0])).pack
            for value in range(lo, hi):
                yield pack(*self.decode(value))
            return
        # Reconstruct consecutive rows by integrating forward differences.
        # Reduce between scans. Each term is at most modulus-1.
        try:
            import numpy as np
        except ImportError:
            import struct
            pack = struct.Struct("<" + "q"*len(self.differences[0])).pack
            for value in range(lo, hi):
                yield pack(*self.decode(value))
            return
        width = len(self.differences[0])
        from .traversal_receipt import _CHUNK_BYTES
        batch = max(1, min(I64_MAX//(self.modulus-1), _CHUNK_BYTES//(8*width)))
        for start in range(lo, hi, batch):
            rows = np.empty((min(batch, hi-start), width), dtype="<i8")
            rows[:] = self.differences[-1]
            for order in reversed(range(len(self.differences)-1)):
                rows[1:] = rows[:-1]
                rows[0] = self.decode(start, order)
                np.cumsum(rows, axis=0, out=rows)
                rows %= self.modulus
            yield rows.tobytes()


def _project(projection, row, q):
    return sum(row[i] * scale for i, scale in projection) % q


def _projections(origin, images, q, check):
    for i in range(len(origin)):
        yield ((i, 1),)
    # A putative digit-one displacement v has additive order q/gcd(q,v).
    # Bezout coefficients recover this full order even when every single
    # coordinate wraps earlier. The polynomial checks still certify the map.
    seen = set()
    for image in images:
        check()
        key = _bezout(tuple((y - x) % q for x, y in zip(origin, image)), q)
        if len(key) > 1 and key not in seen:
            seen.add(key)
            yield key


def _bezout(step, q):
    """Dual coefficients pairing with step to gcd(q, *step) modulo q."""
    divisor, terms = q, []
    for i, x in enumerate(step):
        smaller = gcd(divisor, x)
        if smaller == divisor:
            continue
        scale = pow(x // smaller, -1, divisor // smaller)
        factor = (smaller - scale * x) // divisor
        terms = [(j, a * factor % q) for j, a in terms]
        terms.append((i, scale))
        divisor = smaller
        if divisor == 1:
            break
    return tuple((i, a) for i, a in terms if a)


@dataclass(frozen=True)
class ScaledDigitLayers:
    """A layer is a disjoint union of index intervals on one affine line."""

    modulus: int
    origins: tuple
    step: tuple
    projection: tuple
    period: int
    intervals: tuple
    shifts: tuple  # One entry per original action. None means identity.
    backend = "analytic_matrix_scaled_digits"

    @property
    def domain(self):
        return sum(self.layer_sizes())

    def layer_sizes(self):
        return tuple(sum(hi-lo for lo, hi in layer) for layer in self.intervals)

    def decode(self, depth, z):
        return tuple((x + z*h) % self.modulus for x, h in zip(self.origins[depth], self.step))

    def iter_layer_states(self, depth):
        for lo, hi in self.intervals[depth]:
            for z in range(lo, hi):
                yield self.decode(depth, z)

    def archive_blocks(self, depth):
        try:
            import numpy as np
        except ImportError:
            import struct
            pack = struct.Struct("<" + "q"*len(self.step)).pack
            for state in self.iter_layer_states(depth):
                yield pack(*state)
            return
        from .traversal_receipt import _CHUNK_BYTES
        batch = max(1, _CHUNK_BYTES//(8*len(self.step)))
        for start, end in self.intervals[depth]:
            for lo in range(start, end, batch):
                z = np.arange(lo, min(end, lo+batch), dtype="<i8")[:, None]
                rows = (z*self.step + self.origins[depth]) % self.modulus
                yield rows.astype("<i8", copy=False).tobytes()

    def contains(self, depth, z):
        layer = self.intervals[depth]
        i = bisect_right(layer, (z, self.period)) - 1
        return i >= 0 and z < layer[i][1]

    def path_targets(self, targets, check):
        divisor = self.modulus // self.period
        for index, target in targets:
            for depth, origin in enumerate(self.origins):
                check()
                offset = (_project(self.projection, target, self.modulus)
                          - _project(self.projection, origin, self.modulus)) % self.modulus
                if offset % divisor:
                    continue
                z = offset // divisor
                if self.contains(depth, z) and self.decode(depth, z) == tuple(target):
                    yield depth, index, target, (depth, z)
                    break

    nearest = RadixLayers.nearest

    def accepts_length(self, depth, length):
        return length == depth or (length > depth and (
            depth == len(self.shifts) or None in self.shifts[0]))

    def words(self, value, length, check):
        depth, z = value
        if not self.accepts_length(depth, length):
            return
        # Walk backwards only through certified reachable intervals. The
        # explicit stack also handles long terminal suffixes without recursion.
        def parents(d, index, remaining):
            if remaining > d:
                for label, shift in enumerate(self.shifts[0]):
                    if d == len(self.shifts) or shift is None:
                        yield label, d, index
            # Without idle labels the first arrival is exactly at depth d.
            if d and (remaining == d or None in self.shifts[0]):
                for label, shift in enumerate(self.shifts[d-1]):
                    if shift is not None:
                        parent = (index-shift) % self.period
                        if self.contains(d-1, parent):
                            yield label, d-1, parent

        if length == 0:
            yield ()
            return
        stack = [parents(depth, z, length)]
        word = [0] * length
        while stack:
            check()
            edge = next(stack[-1], None)
            if edge is None:
                stack.pop()
                continue
            remaining = length - len(stack)
            word[remaining], d, index = edge
            if remaining:
                stack.append(parents(d, index, remaining))
            else:
                yield tuple(word)


def _shift_union(layer, shifts, period, storage):
    """Merge sorted cyclic shifts without storing their Cartesian product."""
    def pieces(shift):
        cut = period - shift
        # Wrapped tail first, then the prefix. Split one crossing interval.
        split = bisect_right(layer, (cut, period))
        for j in range(max(0, split-1), len(layer)):
            storage.check()
            lo, hi = layer[j]
            if hi > cut:
                yield max(0, lo-cut), hi-cut
        for j in range(split):
            storage.check()
            lo, hi = layer[j]
            if lo < cut:
                yield lo+shift, min(hi, cut)+shift

    offsets = set(shifts) - {None}
    storage.fits(len(offsets)*getsizeof(pieces(0)))
    merged = []
    for lo, hi in merge(*(pieces(shift) for shift in offsets)):
        if merged and merged[-1][1] >= lo:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            storage.retain(storage.pointer + storage.tuple_bytes(2))
            merged.append((lo, hi))
    return tuple(merged)


def _line_step(active, q, check):
    """Construct an element of the subgroup exponent by CRT.

    For each prime power keep the old step unless the new difference
    has strictly larger order there. If the subgroup is cyclic the
    result generates it, even when no individual difference does.
    """
    step = (0,) * len(active[0])
    order = 1
    for image in active[1:]:
        check()
        delta = tuple((y-x) % q for x, y in zip(active[0], image))
        new = q // gcd(q, *delta)
        part = new // gcd(new, order)
        if part == 1:
            continue
        order *= part
        while (factor := gcd(part, order // part)) > 1:
            part *= factor
        keep = part * pow(part, -1, order // part)
        step = tuple((keep*x + (1-keep)*y) % q for x, y in zip(step, delta))
        if order == q:
            break
    return step, order


def _scaled_digits(graph, q, origin, groups, check):
    """Prove every labelled transition on parallel lines by linearity."""
    active = [image for image in groups if image != origin]
    if len(active) < 2:
        return None
    step, period = _line_step(active, q, check)
    projection = _bezout(step, q)
    divisor = q // period

    def index_on_line(base, point):
        offset = (_project(projection, point, q) - _project(projection, base, q)) % q
        if offset % divisor:
            return None
        z = offset // divisor
        if all((x + z*h) % q == y for x, h, y in zip(base, step, point)):
            return z
        return None

    def line_key(point):
        shift = _project(projection, point, q) // divisor
        return tuple((x-shift*h) % q for x, h in zip(point, step))

    labels = range(graph.generator_count)
    for g in labels:
        check()
        if tuple(graph.successor(list(step), g)) != step:
            return None
    idle = set(groups.get(origin, ()))
    origins, intervals, shifts = [origin], [((0, 1),)], []
    lines = {line_key(origin)}
    storage = ProofStorage(check)
    # The bases follow one fixed generator M. A terminal line needs
    # M**t (M-I) X = 0, column by column. Kernels on (Z/q)^n at least
    # double with each strict inclusion and stop forever at equality.
    n = graph._data["action"]["rows"]
    for _ in range((q**n).bit_length()):
        check()
        parent = origins[-1]
        base = tuple(graph.successor(list(parent), groups[active[0]][0]))
        offsets = [None] * len(labels)
        terminal = True
        for g in labels:
            check()
            image = tuple(graph.successor(list(parent), g))
            if g in idle:
                if image != parent:
                    return None
            else:
                terminal &= image == parent
                offsets[g] = index_on_line(base, image)
                if offsets[g] is None:
                    return None
        if terminal:
            return ScaledDigitLayers(q, tuple(origins), step, projection, period,
                                     tuple(intervals), tuple(shifts))
        key = line_key(base)
        if key in lines:
            return None
        storage.retain(getsizeof(key) + getsizeof(base) + storage.tuple_bytes(len(labels)))
        lines.add(key)
        intervals.append(_shift_union(intervals[-1], offsets, period, storage))
        origins.append(base)
        shifts.append(tuple(offsets))
    return None


@dataclass(frozen=True)
class _TranslationPhases:
    origin: tuple
    delta: tuple
    modulus: int

    def __len__(self):
        return self.modulus // gcd(self.modulus, *self.delta)

    def __getitem__(self, phase):
        if not 0 <= phase < len(self):
            raise IndexError(phase)
        return tuple((x + phase*d) % self.modulus for x, d in zip(self.origin, self.delta))

    def index_of(self, target):
        q = self.modulus
        projection = _bezout(self.delta, q)
        offset = (_project(projection, target, q) - _project(projection, self.origin, q)) % q
        phase = offset // (q // len(self))
        return phase if self[phase] == target else None


@dataclass(frozen=True)
class _PaddedWitness:
    """Delay zero padding until the path writer has admitted the row."""

    length: int
    zero: int
    suffix: tuple

    def __len__(self):
        return self.length

    def __iter__(self):
        yield from repeat(self.zero, self.length - len(self.suffix))
        yield from self.suffix


@dataclass(frozen=True)
class PhasedRadixLayers:
    base: RadixLayers
    positions: tuple
    phases: tuple | _TranslationPhases
    cycle_start: int = 0
    shear: tuple = ()
    active_labels: tuple = ()
    paused_labels: tuple = ()
    reset_labels: tuple = ()
    sizes: tuple | None = None
    backend = "analytic_matrix_phased_radix"

    @property
    def period(self):
        return len(self.phases) - self.cycle_start

    @property
    def domain(self):
        # Each transient phase occurs once, each cycle phase eventually
        # contains the entire base. No phase table is needed for this sum.
        b = len(self.base.labels)
        early = min(self.cycle_start, len(self.base.layer_sizes()) - 1)
        return (b**early-1)//(b-1) + (len(self.phases)-early)*self.base.domain

    def phase_at(self, depth):
        if depth < self.cycle_start:
            return self.phases[depth]
        return self.phases[self.cycle_start + (depth-self.cycle_start) % self.period]

    def interval(self, depth):
        # Saturate before exponentiation, including for very long clocks.
        b = len(self.base.labels)
        bound = len(self.base.layer_sizes()) - 1
        def end(d):
            return self.base.domain if d >= bound else b**d

        lo = 0 if depth < len(self.phases) else end(depth-self.period)
        return lo, end(depth)

    def _sizes(self, check):
        saturation = len(self.base.layer_sizes()) - 1
        stop = max(self.cycle_start, saturation) + self.period
        storage = ProofStorage(check)
        storage.fits(storage.tuple_bytes(stop))
        def counts():
            # Reuse the saturated count, including throughout a long cycle.
            for depth in range(stop):
                check()
                if saturation <= depth < len(self.phases):
                    yield self.base.domain
                else:
                    lo, hi = self.interval(depth)
                    yield hi - lo
        return tuple(counts())

    def layer_sizes(self):
        return self.sizes if self.sizes is not None else self._sizes(lambda: None)

    def lift(self, row, depth):
        state = list(row)
        for i, x in zip(self.positions, self.phase_at(depth)):
            state[i] = x
        for dst, terms in self.shear:
            state[dst] = (state[dst]+sum(t*state[i] for i,t in terms)) % self.base.modulus
        return tuple(state)

    def iter_layer_states(self, depth):
        for value in range(*self.interval(depth)):
            yield self.lift(self.base.decode(value), depth)

    def archive_blocks(self, depth):
        try:
            import numpy as np
        except ImportError:
            import struct
            pack = struct.Struct("<" + "q"*len(self.base.differences[0])).pack
            for state in self.iter_layer_states(depth):
                yield pack(*state)
            return
        phase = self.phase_at(depth)
        for block in self.base._blocks(*self.interval(depth)):
            rows = np.frombuffer(block, dtype="<i8").reshape(-1, len(self.base.differences[0])).copy()
            rows[:, self.positions] = phase
            for dst, terms in self.shear:
                for i, t in terms:
                    rows[:, dst] += t*rows[:, i]
                rows[:, dst] %= self.base.modulus
            yield rows.tobytes()

    def path_targets(self, targets, check):
        if isinstance(self.phases, _TranslationPhases):
            index_of = self.phases.index_of
        else:
            indices = {}
            for i, state in enumerate(self.phases):
                check()
                indices[state] = i
            index_of = indices.get
        for index, target in targets:
            check()
            projected = list(target)
            if any(not 0 <= target[dst] < self.base.modulus for dst, _ in self.shear):
                continue
            for dst, terms in reversed(self.shear):
                projected[dst] = (projected[dst]-sum(t*projected[i] for i, t in terms)) % self.base.modulus
            phase = index_of(tuple(projected[i] for i in self.positions))
            if phase is None:
                continue
            for i in self.positions:
                projected[i] = 0
            for d, _, _, value in self.base.path_targets([(index, projected)], check):
                if phase < self.cycle_start:
                    if d <= phase:
                        yield phase, index, target, (phase, value) if self.active_labels else value
                    continue
                first = max(d, phase)
                depth = first + (phase-first) % self.period
                yield depth, index, target, (depth, value) if self.active_labels else value

    def accepts_length(self, depth, length):
        if self.active_labels:
            return length >= depth
        if depth < self.cycle_start:
            return length == depth
        return length >= depth and (length-depth) % self.period == 0

    def words(self, value, length, check):
        if not self.active_labels:
            yield from self.base.words(value, length, check)
            return
        yield from self._active_suffix(value, length, check)
        if self.reset_labels:
            # The last reset discards the entire prefix, including its phase.
            # Its position uniquely partitions the remaining labelled words.
            alphabet = self.active_labels + self.paused_labels + self.reset_labels
            for size in range(length - 1, value[0] - 1, -1):
                check()
                for suffix in self._active_suffix(value, size, check):
                    for reset in self.reset_labels:
                        for prefix in product(alphabet, repeat=length - size - 1):
                            check()
                            yield prefix + (reset,) + suffix

    def _active_suffix(self, value, length, check):
        # Removing global identities gives a unique active word and set of
        # positions. Only active letters advance the clock, including aliases.
        depth, digit = value
        stop = depth + 1 if depth < self.cycle_start else length + 1
        for size in range(depth, stop, self.period):
            check()
            if not self.paused_labels and size != length:
                continue
            for word in self.base.words(digit, size, check):
                active = tuple(self.active_labels[g] for g in word)
                for positions in combinations(range(length), size):
                    check()
                    choices = [self.paused_labels] * length
                    for pos, label in zip(positions, active):
                        choices[pos] = (label,)
                    for expanded in product(*choices):
                        check()
                        yield expanded

    def nearest(self, targets, check):
        best = min(self.path_targets(targets, check), key=lambda x: x[:2], default=None)
        if best is None:
            return None
        depth, index, target, value = best
        # Depth is determined by the first compatible phase. Append the
        # base digits, preceded by enough zero digits to reach that phase.
        if self.active_labels:
            _, value = value

        def label(digit):
            g = self.base.labels[digit]
            return self.active_labels[g] if self.active_labels else g

        suffix = []
        while value:
            check()
            value, digit = divmod(value, len(self.base.labels))
            suffix.append(label(digit))
        return depth, index, target, _PaddedWitness(depth, label(0), tuple(reversed(suffix)))


def _modular_solution(equations, width, q, check, *, return_kernel=False, storage=None):
    """Intersect x + span(columns) with one modular equation at a time."""
    if storage is None:
        storage = ProofStorage(check)
    storage.fits(width*width*storage.pointer)
    x = [0] * width
    columns = [[int(i == j) for i in range(width)] for j in range(width)]
    rows = equations if callable(equations) else lambda: iter(equations)
    for coeff, rhs in rows():
        check()
        terms = [(i, a % q) for i, a in enumerate(coeff) if a % q]
        residual = (rhs - sum(a*x[i] for i, a in terms)) % q
        if not terms or not columns:
            if residual:
                return None
            continue
        # Reduce the functional on free parameters to [g, 0, ...].
        # Each two-column Bezout transform has determinant one, so even
        # over a composite modulus it preserves the represented set.
        pivot = None
        g = 0
        for j, col in enumerate(columns):
            b = sum(a*col[i] for i, a in terms) % q
            if not b:
                continue
            if pivot is None:
                pivot, g = j, b
                continue
            d = gcd(g, b)
            u = g // d
            v = b // d
            left = pow(u, -1, v) if v > 1 else 0
            right = (1 - left*u) // v
            old = columns[pivot]
            columns[pivot] = [(left*r + right*s) % q for r, s in zip(old, col)]
            columns[j] = [(u*s - v*r) % q for r, s in zip(old, col)]
            g = d
        if pivot is None:
            if residual:
                return None
            continue
        divisor = gcd(g, q)
        if residual % divisor:
            return None
        step = q // divisor
        value = (residual // divisor) * pow(g // divisor, -1, step) % step
        direction = columns[pivot]
        x = [(r + value*s) % q for r, s in zip(x, direction)]
        # g*t = residual leaves exactly the multiples of step free.
        kernel = [step*s % q for s in direction]
        if any(kernel):
            columns[pivot] = kernel
        else:
            columns.pop(pivot)
    for coeff, rhs in rows():
        check()
        if (sum(a*b for a, b in zip(coeff, x)) - rhs) % q:
            return None
    return (x, columns) if return_kernel else x


def _mixed_phase_product(graph, check, q, n, moves, origin):
    """Find a clock h = z - t X for a sink row z, with other rows X."""
    cols = len(origin) // n
    matrices = [move["matrix"] for move in moves]
    fixed = {i for i in range(n) if all(
        all((m[i*n+j] - int(i == j)) % q == 0 for j in range(n)) for m in matrices)}
    for z in range(n):
        check()
        variables = [i for i in range(n) if i != z and i not in fixed]
        if not variables or z in fixed:
            continue
        a = matrices[0][z*n+z] % q
        if any((m[i*n+z] - (a if i == z else 0)) % q for m in matrices for i in range(n)):
            continue
        # For X'=A X and z'=a z+r X require t(A-aI)=r on
        # variable columns. On fixed columns only the differences
        # between labels must vanish, allowing a common clock offset.
        def equations():
            for m in matrices:
                for j in variables:
                    yield [m[i*n+j] - a*(i == j) for i in variables], m[z*n+j]
                if m is not matrices[0]:
                    for j in sorted(fixed):
                        yield ([m[i*n+j]-matrices[0][i*n+j] for i in variables],
                               m[z*n+j]-matrices[0][z*n+j])
        solution = _modular_solution(equations, len(variables), q, check)
        if not solution or not any(solution):
            continue
        terms = [(i, t if 2*t <= q else t-q) for i, t in zip(variables, solution) if t]
        if (1 + sum(abs(t) for _, t in terms))*(q-1) > I64_MAX:
            continue
        transformed = []
        for m in matrices:
            check()
            row = [(m[z*n+j]-sum(t*m[i*n+j] for i, t in terms)) % q if j in fixed
                   else a if j == z else 0 for j in range(n)]
            if sum(row)*(q-1) > I64_MAX:
                break
            matrix = list(m)
            matrix[z*n:(z+1)*n] = row
            transformed.append((matrix, q))
        if len(transformed) != len(matrices):
            continue
        seed = list(origin)
        shear = []
        for c in range(cols):
            dst = z*cols+c
            offsets = tuple((i*cols+c, t) for i, t in terms)
            seed[dst] = (seed[dst]-sum(t*seed[i] for i, t in offsets)) % q
            shear.append((dst, offsets))
        changed = graph.matrix(n, cols, transformed, seed)
        plan = _phase_product(changed, check, q, n, changed._data["action"]["generators"], seed)
        if plan is not None:
            return replace(plan, shear=tuple(shear))


def _common_direction_rows(matrices, active, n, q, check):
    """Observations that must vanish along any common eigenline.

    If D=M_i-M_0 and M_0 v=a v, then D M_0**k v=0 for all k. Close
    these row generators under M_0. A dependent row has dependent
    descendants, including over a composite modulus.
    """
    from .radix_certificate import Span

    storage = ProofStorage(check)
    span = Span(q, storage)
    rows = []
    first = matrices[0]
    for m in matrices[1:]:
        for i in active:
            check()
            row = tuple((m[i*n+j]-first[i*n+j]) % q for j in active)
            while span.insert(row):
                storage.retain(getsizeof(row))
                rows.append(row)
                row = tuple(sum(x*first[i*n+j] for x, i in zip(row, active)) % q for j in active)
    return rows


def _clock_scalars(rows, matrices, active, z, n, q, check):
    """Derive the permitted scalar coset on the chart v[z]=1.

    If the coset is a singleton this determines the scalar completely.
    Otherwise try scalar images of the affine generators, coordinate
    factors and the annihilator, fixed and sign actions. Inconclusive
    proposals do not disprove a clock on another chart.
    """
    pivot = active.index(z)
    other = [i for i in active if i != z]

    def equations():
        for row in rows:
            yield row[:pivot] + row[pivot+1:], -row[pivot]

    result = _modular_solution(equations, len(other), q, check, return_kernel=True)
    if result is None:
        return
    x, columns = result
    first = matrices[0]

    def functional(v):
        return sum(first[z*n+j]*t for j, t in zip(other, v)) % q

    a = (first[z*n+z] + functional(x)) % q
    yield a
    directions = [functional(col) for col in columns]
    stride = gcd(q, *directions)
    if stride == q:
        return
    seen = {a}
    proposals = [a+d for d in directions] + [0, 1, -1]
    proposals.extend(first[i*n+i] for i in active)
    for value in proposals:
        value %= q
        if value not in seen and (value-a) % stride == 0:
            seen.add(value)
            yield value


def _project_clock(graph, check, q, n, moves, origin):
    """Expose a hidden clock direction shared by every generator.

    For a common right eigenvector v with v[z]=1, the elementary change
    y_i=x_i-v_i*x_z (i != z) isolates column z. Its inverse adds the
    same multiples, even over a ring. A sink alone proves no distances:
    the transformed graph still needs the full phase and radix proofs.
    """
    cols = len(origin) // n
    matrices = [move["matrix"] for move in moves]
    fixed = {i for i in range(n) if all(
        all((m[i*n+j] - int(i == j)) % q == 0 for j in range(n)) for m in matrices)}
    active = [i for i in range(n) if i not in fixed]
    if len(active) < 2:
        return None
    rows = _common_direction_rows(matrices, active, n, q, check)

    def centered(x):
        x %= q
        return x if 2*x <= q else x-q

    for z in active:
        check()
        if all(all(m[i*n+z] % q == 0 for i in active if i != z) for m in matrices):
            continue
        other = [i for i in active if i != z]
        for a in _clock_scalars(rows, matrices, active, z, n, q, check):
            check()
            def equations():
                for m in matrices:
                    for i in active:
                        yield [m[i*n+j]-a*(i == j) for j in other], a*(i == z)-m[i*n+z]
            solution = _modular_solution(equations, len(other), q, check)
            if not solution or not any(solution):
                continue
            terms = [(i, centered(t)) for i, t in zip(other, solution) if t]
            if any((1+abs(t))*(q-1) > I64_MAX for _, t in terms):
                continue
            transformed = []
            for m in matrices:
                check()
                # Conjugate by the elementary change. Column z is a*e_z.
                matrix = list(m)
                for i, t in terms:
                    for j in range(n):
                        matrix[i*n+j] = centered(m[i*n+j]-t*m[z*n+j])
                for i in range(n):
                    matrix[i*n+z] = centered(a) if i == z else 0
                if any(sum(map(abs, matrix[j:j+n]))*(q-1) > I64_MAX for j in range(0, n*n, n)):
                    break
                transformed.append((matrix, q))
            if len(transformed) != len(moves):
                continue
            seed, inverse = list(origin), []
            for i, t in terms:
                for c in range(cols):
                    dst, src = i*cols+c, z*cols+c
                    seed[dst] = (origin[dst]-t*origin[src]) % q
                    inverse.append((dst, ((src, t),)))
            changed = graph.matrix(n, cols, transformed, seed)
            actions = changed._data["action"]["generators"]
            plan = (_phase_product(changed, check, q, n, actions, seed)
                    or _mixed_phase_product(changed, check, q, n, actions, seed))
            if plan is not None:
                return replace(plan, shear=plan.shear+tuple(inverse))


def _phase_product(graph, check, q, n, moves, origin):
    # Greatest closed subsystem with the same linear action for every label.
    # All integer dot products have already passed the wrap bound.
    cols = len(origin) // n
    first = moves[0]["matrix"]
    common = set(range(n))
    for g in moves[1:]:
        check()
        common = {i for i in common if all((g["matrix"][j]-first[j]) % q == 0
                                         for j in range(i*n, (i+1)*n))}
    while common:
        check()
        closed = {i for i in common if all(j in common or not first[i*n+j] % q for j in range(n))}
        if closed == common:
            break
        common = closed
    if not common or len(common) == n:
        return None
    indices = tuple(i*cols+j for i in sorted(common) for j in range(cols))
    state = list(origin)
    # Successive differences on this closed subsystem are M**k delta.
    # Cayley-Hamilton makes the first |common| differences sufficient
    # to identify every row which will ever change, over any Z/q.
    changing = set()
    delta = None
    for _ in range(len(common)):
        check()
        after = graph.successor(state, 0)
        step = tuple((after[i]-state[i]) % q for i in indices)
        changing.update(i // cols for i, d in zip(indices, step) if d)
        if delta is None:
            delta = step
        elif step == delta:
            # Future differences now repeat. Check translation explicitly below.
            break
        if not any(step):
            break
        state = after
    if not changing:
        return None
    basis = sorted(common)
    translates = all(sum(first[i*n+j]*delta[t*cols+k] for t, j in enumerate(basis)) % q
                     == delta[r*cols+k] for r, i in enumerate(basis) for k in range(cols))
    storage = ProofStorage(check)
    storage.fits(len(moves) * n*n * storage.pointer)
    # Keep constant rows, including homogeneous offsets. The remaining
    # subsystem must never read a changing row, even after the first step.
    reduced = []
    for move in moves:
        check()
        matrix = list(move["matrix"])
        for i in range(n):
            if i in changing:
                matrix[i*n:(i+1)*n] = [0]*n
            elif any(matrix[i*n+j] % q for j in changing):
                return None
        reduced.append((matrix, q))
    positions = tuple(i for i in indices if i // cols in changing)
    seed = [0 if i // cols in changing else x for i, x in enumerate(origin)]
    base = compile_radix_layers(graph.matrix(n, cols, reduced, seed), check, _phases=False)
    if not isinstance(base, RadixLayers):
        return None
    if translates:
        offsets = tuple(d for i, d in zip(indices, delta) if i // cols in changing)
        phases = _TranslationPhases(tuple(origin[i] for i in positions), offsets, q)
        return PhasedRadixLayers(base, positions, phases)

    # Only materialize an explicit clock once the whole base is certified.
    # First repetition is exact because all omitted common rows are constant.
    storage.refresh()
    state, cycle, seen = list(origin), [], {}
    while True:
        check()
        phase = tuple(state[i] for i in positions)
        if phase in seen:
            cycle_start = seen[phase]
            break
        index = len(cycle)
        storage.retain(getsizeof(phase) + getsizeof(index) + storage.pointer)
        previous_size = getsizeof(seen)
        seen[phase] = index
        cycle.append(phase)
        if getsizeof(seen) != previous_size:
            storage.refresh()
        state = graph.successor(state, 0)
    return PhasedRadixLayers(base, positions, tuple(cycle), cycle_start)


def session_radix_layers(graph, check, session, *, traversal=False, deferred_clock=None, resume_clock=None):
    """Cache the decoder only. Recheck full result allocation per traversal."""
    if graph.action_kind != "matrix":
        return None
    check()
    cached = None if session is None else session._radix_certificate
    if cached is not None and cached[0] == graph._data["action"] and cached[1] == graph.start:
        plan = cached[2]
    else:
        if resume_clock is not None:
            if not resume_clock:return None
            plan=_attempt(_project_clock,*resume_clock.pop())
        else:
            plan = compile_radix_layers(graph, check, deferred_clock)
        if session is not None and plan is not None:
            # Independent snapshots preserve even label multiplicity/order.
            try:
                storage = ProofStorage(check)
                n = graph._data["action"]["rows"]
                storage.fits((graph.generator_count*n*n + graph.state_elements)*storage.pointer)
                session._radix_certificate = graph.action, graph.start, plan
            except (MemoryError, ProofStorageExceeded):
                pass  # A cache miss must not invalidate the exact plan.
    check()
    if traversal and isinstance(plan, PhasedRadixLayers):
        try:
            return replace(plan, sizes=plan._sizes(check))
        except (MemoryError, ProofStorageExceeded, OverflowError):
            return None
    return plan


def _paused_clock(graph, check, moves, origin, paused, unproved):
    """Certify that re-inserting every omitted label preserves the active orbit."""
    check()
    action = graph._data["action"]
    removed = set(paused)
    keep = tuple(i for i in range(len(moves)) if i not in removed)
    reduced = graph.matrix(action["rows"], action["cols"],
                           [(moves[i]["matrix"], moves[i]["modulo"]) for i in keep], list(origin))
    plan = compile_radix_layers(reduced, check)
    # No remaining label fixes the seed, so this reduction cannot recurse.
    if not isinstance(plan, PhasedRadixLayers):
        return None
    identities = set(unproved)
    resets = set(unproved)
    if unproved:
        # A fixed phase and the inverse shears preserve the Newton degree.
        # On each layer (G-I)X(z) vanishes on the entire interval iff it
        # vanishes at its first degree+1 points, or all points if shorter.
        # Consecutive differences need no division in the residue ring.
        terms = len(plan.base.differences)
        # Each recurrent phase eventually sees the whole base. An additive
        # phase is affine in depth, so phases 0 and 1 span the whole clock.
        phases = (range(2) if isinstance(plan.phases, _TranslationPhases)
                  else range(len(plan.phases)))
        for depth in phases:
            check()
            # For a digit transducer use a spanning set of its augmented
            # base orbit. A fixed phase acts affinely on this whole span.
            if depth < plan.cycle_start:
                # A transient phase may only carry a prefix of the base.
                witnesses = (islice(plan.iter_layer_states(depth), terms)
                             if plan.base.digit_decoder is None else
                             (plan.lift(x, depth) for x in plan.base.digit_decoder.witnesses))
            else:
                rows = ((plan.base.decode(i) for i in range(terms))
                        if plan.base.digit_decoder is None else plan.base.digit_decoder.witnesses)
                witnesses = (plan.lift(x, depth) for x in rows)
            for state in witnesses:
                for label in unproved:
                    check()
                    image = tuple(graph.successor(list(state), label))
                    if image != state:
                        identities.discard(label)
                    if image != origin:
                        resets.discard(label)
                    if label not in identities and label not in resets:
                        return None
    # Both G X(z) - X(z) and G X(z) - origin have the same degree bound.
    # Every omitted label must satisfy one fixed identity across all layers.
    resets -= identities
    return replace(plan, active_labels=keep,
                   paused_labels=tuple(i for i in paused if i not in resets),
                   reset_labels=tuple(i for i in paused if i in resets))


def _attempt(proof, *args):
    try:
        return proof(*args)
    except (MemoryError, ProofStorageExceeded):
        return None


def compile_radix_layers(graph, check, _deferred_clock=None, *, _phases=True):
    """Try an exact periodic decoder without publishing partial evidence."""
    return _attempt(_compile_radix, graph, check, _phases, _deferred_clock)


def _separate_active_rows(moves,n,q,origin,images,check):
    """Witness more than one actual active dependency block.

    This only changes the order of exact proposals; it is not a
    mathematical exclusion of a hidden clock. Modulo-q rows, already
    admitted under the no-wrap condition, define the dependencies.
    """
    parent=list(range(n));size=[1]*n
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for move in moves:
        matrix=move["matrix"]
        for i in range(n):
            check()
            for j,w in enumerate(matrix[i*n:(i+1)*n]):
                if i==j or not w%q:continue
                a,b=find(i),find(j)
                if a==b:continue
                if size[a]<size[b]:a,b=b,a
                parent[b]=a;size[a]+=size[b]
    cols=len(origin)//n
    active=set()
    for image in images:
        check()
        active.update(find(k//cols) for k,(a,b) in enumerate(zip(origin,image)) if a!=b)
        if len(active)>1:return True
    return False


def _compile_radix(graph, check, _phases, _deferred_clock=None):
    if graph.action_kind != "matrix":
        return None
    action = graph._data["action"]
    moves, n = action["generators"], action["rows"]
    if not moves:
        return None
    q = moves[0]["modulo"]
    origin = tuple(graph.start)
    if q < 2 or any(not 0 <= x < q for x in origin):
        return None
    for move in moves:
        check()
        matrix = move["matrix"]
        if move["modulo"] != q or any(sum(map(abs, matrix[i:i+n]))*(q-1) > I64_MAX
                                     for i in range(0, n*n, n)):
            return None
    # Equal seed images only propose aliases. Certify every original label
    # on the entire decoded orbit before reducing the branching factor.
    storage = ProofStorage(check)
    groups = {}
    for label in range(len(moves)):
        check()
        image = tuple(graph.successor(list(origin), label))
        if image not in groups:
            storage.retain(getsizeof(image) + getsizeof([]))
        storage.retain(storage.pointer)
        groups.setdefault(image, []).append(label)
    images = tuple(groups)
    representatives = tuple(ids[0] for ids in groups.values())
    b = len(images)
    scaled = _attempt(_scaled_digits, graph, q, origin, groups, check)
    if scaled is not None:
        return scaled
    if _phases and origin not in groups and b >= 2:
        for proof in (_phase_product, _mixed_phase_product):
            plan = _attempt(proof, graph, check, q, n, moves, origin)
            if plan is not None:
                return plan
        if (_deferred_clock is not None
                and _separate_active_rows(moves,n,q,origin,images,check)):
            # A physical block proof is cheaper to acquire on this
            # witnessed structure than proposing dense hidden clocks
            # one affine chart at a time. Resume the exact unmodified
            # clock search if the intervening proof cannot finish.
            _deferred_clock.append((graph,check,q,n,moves,origin))
            return None
        return _attempt(_project_clock,graph,check,q,n,moves,origin)
    unproved = ()
    if _phases and b >= 3 and origin in groups:
        paused = tuple(groups[origin])
        unproved = tuple(label for label in paused if any(
            (x - int(i // n == i % n)) % q
            for i, x in enumerate(moves[label]["matrix"])))
        if not unproved or b > q:
            plan = _attempt(_paused_clock, graph, check, moves, origin, paused, unproved)
            if plan is not None:
                return plan
    if b < 2 or b > q or origin not in groups:
        return None
    for projection in _projections(origin, images, q, check):
        base = _project(projection, origin, q)
        offsets = {(_project(projection, x, q)-base) % q: label
                   for label, x in zip(representatives, images)}
        if len(offsets) != b:
            continue
        for step in offsets:
            check()
            period = q // gcd(q, step)
            if period < b:
                continue
            labels = tuple(offsets.get(step*j % q) for j in range(b))
            if None in labels:
                continue
            # A probe at rank one separates a constant or an identity
            # from an append. Certify the proposed split on the decoder
            # below. For period == b all appends already act as constants.
            one = tuple(graph.successor(list(origin), labels[1]))
            resets, idle, aliases = [], [], []
            for digit, representative in enumerate(labels):
                image = tuple(graph.successor(list(origin), representative))
                appends = []
                for label in groups[image]:
                    check()
                    probe = tuple(graph.successor(list(one), label))
                    if digit == 0 and probe == one:
                        idle.append(label)
                    elif period > b and probe == image:
                        resets.append((label, digit))
                    else:
                        appends.append(label)
                aliases.append(tuple(appends))
            if not all(aliases):
                continue
            labels = tuple(ids[0] for ids in aliases)
            first = tuple((x-y) % q for x, y in zip(one, origin))
            orbit = RadixLayers(q, period, labels, (origin, first), projection,
                                tuple(aliases), tuple(resets), tuple(idle))
            proved = _attempt(_certify_decoder, graph, orbit, check)
            if proved is not None:
                return proved
    # Try the cheaper ordinary decoder first when the seed stabilizer
    # might be a leading zero digit or a reset instead of an idle action.
    if unproved:
        return _paused_clock(graph, check, moves, origin, paused, unproved)
    return None


def _certify_decoder(graph, proposal, check):
    """Prefer a compact Newton proof while its differences add directions.

    Dependence ends this proposal only. The finite carry proof below also
    covers nonlinear digit sequences outside the polynomial chart.
    """
    from .radix_certificate import Span, prove_period

    q, labels = proposal.modulus, proposal.labels
    b = len(labels)
    origin = proposal.differences[0]
    base = _project(proposal.projection, origin, q)
    step = _project(proposal.projection, proposal.differences[1], q)
    storage = ProofStorage(check)
    span = Span(q, storage)
    samples, diff, last = [origin], [origin], [origin]
    while True:
        check()
        parent, digit = divmod(len(samples), b)
        row = tuple(graph.successor(list(samples[parent]), labels[digit]))
        if (_project(proposal.projection, row, q) - base - len(samples)*step) % q:
            return None
        storage.retain(storage.tuple_bytes(len(row)))
        samples.append(row)
        for i, old in enumerate(last):
            last[i], row = row, tuple((x-y) % q for x, y in zip(row, old))
        last.append(row)
        if not any(row):
            break
        diff.append(row)
        if not span.insert(row):
            break
    orbit = replace(proposal, differences=tuple(diff))
    if _prove_polynomial(graph, orbit, check):
        return orbit
    decoder = prove_period(graph, proposal, check)
    return replace(proposal, digit_decoder=decoder) if decoder is not None else None


def _prove_polynomial(graph, orbit, check):
    # Degree d identities follow from d+1 consecutive values by finite
    # differences. This argument requires no division in the residue ring.
    b = len(orbit.labels)
    for z in range(len(orbit.differences)):
        check()
        state = orbit.decode(z)
        if orbit.decode(z+orbit.domain) != state:
            return False
        for label in orbit.idle:
            check()
            if tuple(graph.successor(list(state), label)) != state:
                return False
        for label, digit in orbit.resets:
            check()
            if tuple(graph.successor(list(state), label)) != orbit.decode(digit):
                return False
        for digit, ids in enumerate(orbit.digit_labels):
            target = orbit.decode(b*z+digit)
            for label in ids:
                check()
                if tuple(graph.successor(list(state), label)) != target:
                    return False
    return True
