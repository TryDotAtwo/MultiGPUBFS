"""Certified matrix orbits indexed by the value of a radix word."""

from bisect import bisect_right
from dataclasses import dataclass, replace
from itertools import combinations, islice, product
from math import comb, gcd

from .graph_definition import I64_MAX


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
        # Reconstruct consecutive rows by integrating forward differences.
        # Reduce between scans. At most 32768 terms below 2**31 fit in i64.
        try:
            import numpy as np
        except ImportError:
            import struct
            pack = struct.Struct("<" + "q"*len(self.differences[0])).pack
            for value in range(lo, hi):
                yield pack(*self.decode(value))
            return
        width = len(self.differences[0])
        batch = min(32768, (1 << 18)//width)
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
        divisor, terms = q, []
        for i, (x, y) in enumerate(zip(origin, image)):
            step = (y - x) % q
            smaller = gcd(divisor, step)
            if smaller == divisor:
                continue
            scale = pow(step // smaller, -1, divisor // smaller)
            factor = (smaller - scale * step) // divisor
            terms = [(j, a * factor % q) for j, a in terms]
            terms.append((i, scale))
            divisor = smaller
            if divisor == 1:
                break
        key = tuple((i, a) for i, a in terms if a)
        if len(key) > 1 and key not in seen:
            seen.add(key)
            yield key


@dataclass(frozen=True)
class ScaledDigitLayers:
    """A layer is a disjoint union of index intervals on one affine line."""

    modulus: int
    origins: tuple
    step: tuple
    pivot: int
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
        batch = min(32768, (1 << 18)//len(self.step))
        for start, end in self.intervals[depth]:
            for lo in range(start, end, batch):
                z = np.arange(lo, min(end, lo+batch), dtype="<i8")[:, None]
                rows = (z*self.step + self.origins[depth]) % self.modulus
                yield rows.astype("<i8", copy=False).tobytes()

    def contains(self, depth, z):
        layer = self.intervals[depth]
        i = bisect_right(layer, (z, self.modulus)) - 1
        return i >= 0 and z < layer[i][1]

    def path_targets(self, targets, check):
        p = self.pivot
        inv = pow(self.step[p], -1, self.modulus)
        for index, target in targets:
            for depth, origin in enumerate(self.origins):
                check()
                z = (target[p]-origin[p])*inv % self.modulus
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
                        parent = (index-shift) % self.modulus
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


def _shift_union(layer, shifts, q, check):
    pieces = []
    for shift in set(shifts):
        check()
        if shift is None:
            continue
        for lo, hi in layer:
            start = (lo+shift) % q
            end = start + hi-lo
            pieces.append((start, min(q, end)))
            if end > q:
                pieces.append((0, end-q))
    merged = []
    for lo, hi in sorted(pieces):
        if merged and merged[-1][1] >= lo:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))
    return tuple(merged)


def _scaled_digits(graph, q, origin, groups, check):
    """Prove every labelled transition on parallel lines by linearity."""
    active = [image for image in groups if image != origin]
    if len(active) < 2:
        return None
    # A unit coordinate of a seed difference makes the index unique.
    for zero, one in combinations(active, 2):
        check()
        step = tuple((y-x) % q for x, y in zip(zero, one))
        pivot = next((i for i, h in enumerate(step) if gcd(h, q) == 1), None)
        if pivot is not None:
            break
    else:
        return None
    inv = pow(step[pivot], -1, q)

    def index_on_line(base, point):
        z = (point[pivot]-base[pivot])*inv % q
        if all((x + z*h) % q == y for x, h, y in zip(base, step, point)):
            return z
        return None

    labels = range(graph.generator_count)
    for g in labels:
        check()
        if graph.successor(list(step), g) != list(step):
            return None
    idle = set(groups.get(origin, ()))
    origins, intervals, shifts = [origin], [((0, 1),)], []
    work = 0
    for _ in range(65):
        check()
        parent = origins[-1]
        images = [tuple(graph.successor(list(parent), g)) for g in labels]
        if any(images[g] != parent for g in idle):
            return None
        if all(image == parent for image in images):
            return ScaledDigitLayers(q, tuple(origins), step, pivot, tuple(intervals), tuple(shifts))
        base = images[groups[active[0]][0]]
        if any(index_on_line(old, base) is not None for old in origins):
            return None
        offsets = [None] * len(images)
        for g in labels:
            if g not in idle:
                offsets[g] = index_on_line(base, images[g])
                if offsets[g] is None:
                    return None
        work += len(intervals[-1]) * len(set(offsets))
        if work > 32768:
            return None
        intervals.append(_shift_union(intervals[-1], offsets, q, check))
        origins.append(base)
        shifts.append(tuple(offsets))
    return None


@dataclass(frozen=True)
class PhasedRadixLayers:
    base: RadixLayers
    positions: tuple
    phases: tuple
    cycle_start: int = 0
    shear: tuple = ()
    active_labels: tuple = ()
    paused_labels: tuple = ()
    reset_labels: tuple = ()
    backend = "analytic_matrix_phased_radix"

    @property
    def period(self):
        return len(self.phases) - self.cycle_start

    @property
    def domain(self):
        # Transient phases occur once and can contain fewer than D states.
        return sum(self.layer_sizes())

    def phase_at(self, depth):
        if depth < self.cycle_start:
            return self.phases[depth]
        return self.phases[self.cycle_start + (depth-self.cycle_start) % self.period]

    def interval(self, depth):
        # All phases are new until the first repeat. Subsequent visits
        # exclude exactly the representatives available one period ago.
        b = len(self.base.labels)
        lo = 0 if depth < len(self.phases) else b**(depth-self.period)
        return lo, min(self.base.domain, b**depth)

    def layer_sizes(self):
        # Every cyclic phase needs one visit at or beyond saturation.
        saturation = len(self.base.layer_sizes()) - 1
        stop = max(self.cycle_start, saturation) + self.period
        return tuple(hi-lo for lo, hi in map(self.interval, range(stop)))

    def iter_layer_states(self, depth):
        phase = self.phase_at(depth)
        for value in range(*self.interval(depth)):
            state = list(self.base.decode(value))
            for i, x in zip(self.positions, phase):
                state[i] = x
            for dst, terms in self.shear:
                state[dst] = (state[dst]+sum(t*state[i] for i,t in terms)) % self.base.modulus
            yield tuple(state)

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
        indices = {state: i for i, state in enumerate(self.phases)}
        for index, target in targets:
            check()
            projected = list(target)
            if any(not 0 <= target[dst] < self.base.modulus for dst, _ in self.shear):
                continue
            for dst, terms in reversed(self.shear):
                projected[dst] = (projected[dst]-sum(t*projected[i] for i, t in terms)) % self.base.modulus
            phase = indices.get(tuple(projected[i] for i in self.positions))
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

    nearest = RadixLayers.nearest


def _modular_solution(equations, width, q, check):
    """Intersect x + span(columns) with one modular equation at a time."""
    x = [0] * width
    columns = [[int(i == j) for i in range(width)] for j in range(width)]
    for coeff, rhs in equations:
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
    for coeff, rhs in equations:
        check()
        if (sum(a*b for a, b in zip(coeff, x)) - rhs) % q:
            return None
    return x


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
        equations = []
        for m in matrices:
            for j in variables:
                equations.append(([m[i*n+j] - a*(i == j) for i in variables], m[z*n+j]))
            if m is not matrices[0]:
                for j in sorted(fixed):
                    equations.append(([m[i*n+j]-matrices[0][i*n+j] for i in variables],
                                      m[z*n+j]-matrices[0][z*n+j]))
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
    # Bound elimination work independently of the number of possible scalars.
    work = len(moves) * n * len(active)**2
    if len(active) < 2 or work > 500_000:
        return None
    def centered(x):
        x %= q
        return x if 2*x <= q else x-q

    remaining = 2_000_000
    for a in dict.fromkeys([q-1, 1, 0] + [matrices[0][i*n+i] % q for i in active]):
        for z in active:
            check()
            remaining -= work
            if remaining < 0:
                return None
            if all(all(m[i*n+z] % q == 0 for i in active if i != z) for m in matrices):
                continue
            other = [i for i in active if i != z]
            equations = [([m[i*n+j]-a*(i == j) for j in other], a*(i == z)-m[i*n+z])
                         for m in matrices for i in active]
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
    cycle = []
    seen = {}
    for _ in range(256):
        check()
        phase = tuple(state[i] for i in indices)
        seen[phase] = len(cycle)
        cycle.append(phase)
        state = graph.successor(state, 0)
        cycle_start = seen.get(tuple(state[i] for i in indices))
        if cycle_start is not None:
            break
    else:
        return None
    if len(cycle) < 2:
        return None
    changing = {i // cols for i, values in zip(indices, zip(*cycle)) if len(set(values)) > 1}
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
    phases = tuple(tuple(x for i, x in zip(indices, row) if i // cols in changing) for row in cycle)
    plan = PhasedRadixLayers(base, positions, phases, cycle_start)
    return plan if plan.domain <= I64_MAX else None


def session_radix_layers(graph, check, session):
    """Reuse one exact decoder, never a result, target list or resource decision."""
    if session is None or graph.action_kind != "matrix":
        return compile_radix_layers(graph, check)
    check()
    cached = session._radix_certificate
    if cached is not None:
        # Compare the complete ordered action and seed. Names are not used
        # by the decoder, which returns indices in the original label order.
        action = graph._data["action"]
        if cached[0] == action and cached[1] == graph.start:
            check()
            return cached[2]
    plan = compile_radix_layers(graph, check)
    if plan is not None:
        # GraphDefinition.action and start give independent copies. Only
        # immutable, fully certified plans enter this session-local slot.
        entry = graph.action, graph.start, plan
        check()
        session._radix_certificate = entry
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
        for depth in range(len(plan.layer_sizes())):
            check()
            for state in islice(plan.iter_layer_states(depth), terms):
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


def compile_radix_layers(graph, check, *, _phases=True):
    """Prove a periodic Newton decoder and all labelled transitions."""
    if graph.action_kind != "matrix":
        return None
    action = graph._data["action"]
    moves, n = action["generators"], action["rows"]
    width = graph.state_elements
    if width > 64 or len(moves)*n*width > 32768:
        return None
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
    groups = {}
    for label in range(len(moves)):
        check()
        image = tuple(graph.successor(list(origin), label))
        groups.setdefault(image, []).append(label)
        if len(groups) > 32:
            return None
    images = tuple(groups)
    representatives = tuple(ids[0] for ids in groups.values())
    b = len(images)
    scaled = _scaled_digits(graph, q, origin, groups, check)
    if scaled is not None:
        return scaled
    if _phases and origin not in groups and b >= 2:
        return (_phase_product(graph, check, q, n, moves, origin)
                or _mixed_phase_product(graph, check, q, n, moves, origin)
                or _project_clock(graph, check, q, n, moves, origin))
    unproved = ()
    if _phases and b >= 3 and origin in groups:
        paused = tuple(groups[origin])
        unproved = tuple(label for label in paused if any(
            (x - int(i // n == i % n)) % q
            for i, x in enumerate(moves[label]["matrix"])))
        if not unproved or b > q:
            plan = _paused_clock(graph, check, moves, origin, paused, unproved)
            if plan is not None:
                return plan
    if b < 2 or b > q or origin not in groups:
        return None
    # Changing projection cannot change the decoder for a fixed digit order.
    # Cache only the last order to keep the host workspace bounded.
    last_labels = None
    tried = set()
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
            if None in labels or (labels, period) in tried:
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
            if (labels, period) in tried:
                continue
            # Interpolation proposes a decoder only. Prove the identities
            # below for the entire sequence before trusting a single count.
            if labels != last_labels:
                samples = [origin]
                for j in range(1, 9):
                    parent, digit = divmod(j, b)
                    samples.append(tuple(graph.successor(list(samples[parent]), labels[digit])))
                diff = []
                while samples:
                    diff.append(samples[0])
                    samples = [tuple((y-x) % q for x, y in zip(left, right))
                               for left, right in zip(samples, samples[1:])]
                while len(diff) > 1 and not any(diff[-1]):
                    diff.pop()
                last_labels = labels
            if (len(diff) < 2 or _project(projection, diff[1], q) != step
                    or any(_project(projection, v, q) for v in diff[2:])):
                continue
            # Only now is the candidate injective. The remaining identities
            # depend solely on digit order and period. Use the shared deadline.
            tried.add((labels, period))
            orbit = RadixLayers(q, period, labels, tuple(diff), projection,
                                tuple(aliases), tuple(resets), tuple(idle))
            # Both sides are integer-valued polynomials of degree <= d.
            # Equality mod q at d+1 consecutive integers implies equality
            # everywhere by forward differences, even over composite rings.
            for z in range(len(diff)):
                check()
                state = orbit.decode(z)
                if orbit.decode(z+period) != state:
                    break
                if any(tuple(graph.successor(list(state), label)) != state for label in idle):
                    break
                if any(tuple(graph.successor(list(state), label)) != orbit.decode(digit)
                       for label, digit in resets):
                    break
                expected = [orbit.decode(b*z+digit) for digit in range(b)]
                if any(tuple(graph.successor(list(state), label)) != expected[digit]
                       for digit, ids in enumerate(orbit.digit_labels) for label in ids):
                    break
            else:
                # The projection is injective modulo period. Nonnegative word
                # values below b**depth, padded by leading zeros, exhaust
                # the ball. Least representatives give the shortest words.
                return orbit
    # Try the cheaper ordinary decoder first when the seed stabilizer
    # might be a leading zero digit or a reset instead of an idle action.
    if unproved:
        return _paused_clock(graph, check, moves, origin, paused, unproved)
    return None
