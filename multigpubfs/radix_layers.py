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
    pivot: int
    digit_labels: tuple
    backend = "analytic_matrix_radix"

    def path_targets(self, targets, check):
        origin = self.differences[0][self.pivot]
        step = self.differences[1][self.pivot]
        divisor = gcd(step, self.modulus)
        inverse = pow(step // divisor, -1, self.domain)
        for index, target in targets:
            check()
            offset = (target[self.pivot] - origin) % self.modulus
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


def compile_radix_layers(graph, check):
    """Prove a periodic Newton decoder and all labelled transitions."""
    if graph.action_kind != "matrix":
        return None
    action = graph._data["action"]
    moves, n = action["generators"], action["rows"]
    width = graph.state_elements
    if width > 64 or len(moves)*n*width > 32768:
        return None
    groups = {}
    for label, move in enumerate(moves):
        check()
        groups.setdefault((move["modulo"], tuple(move["matrix"])), []).append(label)
    representatives = tuple(ids[0] for ids in groups.values())
    b = len(representatives)
    if not 2 <= b <= 32:
        return None
    q = moves[0]["modulo"]
    origin = tuple(graph.start)
    if q < b or any(not 0 <= x < q for x in origin):
        return None
    for move in moves:
        check()
        matrix = move["matrix"]
        if move["modulo"] != q or any(sum(map(abs, matrix[i:i+n]))*(q-1) > I64_MAX
                                     for i in range(0, n*n, n)):
            return None
    images = [tuple(graph.successor(list(origin), i)) for i in representatives]
    if origin not in images:
        return None
    tried = set()
    for pivot in range(width):
        offsets = {(x[pivot]-origin[pivot]) % q: label for label, x in zip(representatives, images)}
        if len(offsets) != b:
            continue
        for step in offsets:
            check()
            period = q // gcd(q, step)
            if period < b:
                continue
            labels = tuple(offsets.get(step*j % q) for j in range(b))
            if None in labels or (pivot, labels, period) in tried:
                continue
            if len(tried) >= 8:
                return None
            tried.add((pivot, labels, period))
            # Interpolation proposes a decoder only. Prove the identities
            # below for the entire sequence before trusting a single count.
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
            if len(diff) < 2 or diff[1][pivot] != step or any(v[pivot] for v in diff[2:]):
                continue
            aliases = {ids[0]: tuple(ids) for ids in groups.values()}
            orbit = RadixLayers(q, period, labels, tuple(diff), pivot, tuple(aliases[i] for i in labels))
            # Both sides are integer-valued polynomials of degree <= d.
            # Equality mod q at d+1 consecutive integers implies equality
            # everywhere by forward differences, even over composite rings.
            for z in range(len(diff)):
                check()
                state = orbit.decode(z)
                if orbit.decode(z+period) != state or any(
                        tuple(graph.successor(list(state), label)) != orbit.decode(b*z+digit)
                        for digit, label in enumerate(labels)):
                    break
            else:
                # The pivot is injective modulo period. Nonnegative word
                # values below b**depth, padded by leading zeros, exhaust
                # the ball. Least representatives give the shortest words.
                return orbit
    return None
