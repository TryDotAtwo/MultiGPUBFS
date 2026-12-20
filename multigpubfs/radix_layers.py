"""Certified matrix orbits indexed by the value of a radix word."""

from dataclasses import dataclass
from itertools import product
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
    resets: tuple = ()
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
        yield from self._digit_words(value, length, check)
        if not self.resets:
            return
        # Partition by the last reset. Earlier letters are unrestricted,
        # including further resets. Only the suffix determines the target.
        alphabet = self.resets + sum(self.digit_labels, ())
        for suffix_length in range(length - 1, -1, -1):
            check()
            if value >= len(self.labels) ** suffix_length:
                break
            for suffix in self._digit_words(value, suffix_length, check):
                for prefix in product(alphabet, repeat=length - suffix_length - 1):
                    for reset in self.resets:
                        check()
                        yield prefix + (reset,) + suffix

    def _digit_words(self, value, length, check):
        # Length fixes leading zeros. Distinct values and choices of
        # original labels produce disjoint words, including after a wrap.
        b = len(self.labels)
        for code in range(value, b**length, self.domain):
            check()
            choices = []
            for _ in range(length):
                code, digit = divmod(code, b)
                choices.append(self.digit_labels[digit])
            for word in product(*reversed(choices)):
                check()
                yield word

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
            # At rank one a genuine zero digit maps to rank b. When
            # period == b it already acts as a reset on the whole orbit.
            # This probe only proposes a split; prove both classes below.
            resets = ()
            if period > b and len(groups[origin]) > 1:
                one = graph.successor(list(origin), labels[1])
                resets = tuple(label for label in groups[origin]
                               if tuple(graph.successor(list(one), label)) == origin)
                reset_ids = set(resets)
                zeros = tuple(label for label in groups[origin] if label not in reset_ids)
                if not zeros:
                    continue
                labels = (zeros[0],) + labels[1:]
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
            aliases = {ids[0]: tuple(ids) for ids in groups.values()}
            if resets:
                aliases[labels[0]] = zeros
            orbit = RadixLayers(q, period, labels, tuple(diff), projection, tuple(aliases[i] for i in labels), resets)
            # Both sides are integer-valued polynomials of degree <= d.
            # Equality mod q at d+1 consecutive integers implies equality
            # everywhere by forward differences, even over composite rings.
            for z in range(len(diff)):
                check()
                state = orbit.decode(z)
                if orbit.decode(z+period) != state:
                    break
                if any(tuple(graph.successor(list(state), label)) != origin for label in resets):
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
