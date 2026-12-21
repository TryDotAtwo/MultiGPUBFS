"""Certified matrix orbits indexed by the value of a radix word."""

from dataclasses import dataclass
from itertools import combinations, product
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
        # Reconstruct consecutive rows by integrating forward differences.
        # Reduce between scans. At most 32768 terms below 2**31 fit in i64.
        try:
            import numpy as np
        except ImportError:
            import struct
            pack = struct.Struct("<" + "q"*len(self.differences[0])).pack
            for state in self.iter_layer_states(depth):
                yield pack(*state)
            return
        lo, hi = self.interval(depth)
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
    """At depth d, state z is origins[d] + z*step for 0 <= z < b**d."""

    modulus: int
    origins: tuple
    step: tuple
    pivot: int
    digit_labels: tuple
    backend = "analytic_matrix_scaled_digits"

    @property
    def domain(self):
        return sum(self.layer_sizes())

    def layer_sizes(self):
        return tuple(len(self.digit_labels)**d for d in range(len(self.origins)))

    def decode(self, depth, z):
        return tuple((x + z*h) % self.modulus for x, h in zip(self.origins[depth], self.step))

    def iter_layer_states(self, depth):
        for z in range(len(self.digit_labels)**depth):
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
        size = len(self.digit_labels)**depth
        batch = min(32768, (1 << 18)//len(self.step))
        for lo in range(0, size, batch):
            z = np.arange(lo, min(size, lo+batch), dtype="<i8")[:, None]
            # Both factors are below the certified modulus (at most 2**31).
            rows = (z*self.step + self.origins[depth]) % self.modulus
            yield rows.astype("<i8", copy=False).tobytes()

    def path_targets(self, targets, check):
        p = self.pivot
        inv = pow(self.step[p], -1, self.modulus)
        for index, target in targets:
            for depth, origin in enumerate(self.origins):
                check()
                z = (target[p]-origin[p])*inv % self.modulus
                if z < len(self.digit_labels)**depth and self.decode(depth, z) == tuple(target):
                    yield depth, index, target, (depth, z)
                    break

    nearest = RadixLayers.nearest

    def words(self, value, length, check):
        depth, z = value
        if length < depth or (length > depth and depth != len(self.origins)-1):
            return
        choices = []
        for _ in range(depth):
            z, digit = divmod(z, len(self.digit_labels))
            choices.append(self.digit_labels[digit])
        # Every label fixes the terminal layer, including action aliases.
        choices.extend([sum(self.digit_labels, ())] * (length-depth))
        for word in product(*choices):
            check()
            yield word


def _scaled_digits(graph, q, origin, groups, check):
    """Certify each layer by linearity on a common direction, without a BFS."""
    b = len(groups)
    power = 1
    while power < q:
        power *= b
    if power != q:
        return None
    for zero in groups:
        for one in groups:
            check()
            step = tuple((y-x) % q for x, y in zip(zero, one))
            pivot = next((i for i, h in enumerate(step) if gcd(h, q) == 1), None)
            if pivot is None:
                continue
            aliases = tuple(tuple(groups.get(tuple((x+j*h) % q for x, h in zip(zero, step)), ()))
                            for j in range(b))
            if not all(aliases):
                continue
            if any(graph.successor(list(step), g) != list(step) for ids in aliases for g in ids):
                continue
            origins = [origin]
            stride = 1
            while True:
                check()
                parent = origins[-1]
                base = tuple(graph.successor(list(parent), aliases[0][0]))
                if stride == q and base != parent:
                    break
                if any(tuple(graph.successor(list(parent), g)) !=
                       tuple((x+j*stride*h) % q for x, h in zip(base, step))
                       for j, ids in enumerate(aliases) for g in ids):
                    break
                if stride == q:
                    return ScaledDigitLayers(q, tuple(origins), step, pivot, aliases)
                # A unit pivot gives unique indices within a layer. Reject
                # intersections even between the full parallel affine lines.
                inv = pow(step[pivot], -1, q)
                if any(all((x-y-(base[pivot]-old[pivot])*inv*h) % q == 0
                           for x, y, h in zip(base, old, step)) for old in origins):
                    break
                origins.append(base)
                stride *= b
    return None


def compile_radix_layers(graph, check):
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
    if b < 2 or b > q:
        return None
    if origin not in groups:
        return _scaled_digits(graph, q, origin, groups, check)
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
    return None
