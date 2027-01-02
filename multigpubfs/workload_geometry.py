"""Certified workload bounds; no CPU successor generation in the GPU path."""

from bisect import bisect_left
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from itertools import chain, combinations, permutations, product, zip_longest
from math import comb, factorial, gcd, inf, isqrt, lcm, prod
from sys import getsizeof, maxsize
from types import GeneratorType

from .structural_storage import LocalTable, ProofProgress, ProofStorage, ProofUnavailable, optional_proof

from .graph_definition import wrap_i64
from .permutation_coordinates import StarTranspositionPaths, XorOrbit


# Retain explicit client limits without imposing an internal work quota.
# GraphDefinition stores the flattened width as an unsigned 32-bit value.
_INDEPENDENT_MAX_WIDTH = (1 << 32) - 1
_INDEPENDENT_SCAN_WORK = inf
_INDEPENDENT_LOCAL_STATES = maxsize
_INDEPENDENT_COEFFICIENT_WORK = inf


def _local_limits(check):
    storage = ProofStorage(check)
    # Every materialized state and every tuple coordinate needs a slot.
    # Actual rows, parents, sets and dictionaries are charged as they grow.
    slots = maxsize // storage.pointer
    if storage.remaining is not None:
        slots = min(slots, storage.remaining // storage.pointer)
    return min(_INDEPENDENT_LOCAL_STATES, slots), slots, _INDEPENDENT_COEFFICIENT_WORK


def _coefficient_rows(limit, cost):
    return limit // cost if limit != inf else inf


def _rows(initial):
    """Run nested row generators without consuming Python recursion depth."""
    stack = [initial]
    while stack:
        item = next(stack[-1], None)
        if item is None:
            stack.pop()
        elif isinstance(item, GeneratorType):
            stack.append(item)
        else:
            yield item


def _unit_interval_product(widths):
    sizes = [1]
    for width in widths:
        out = []
        window = 0
        for offset in range(len(sizes) + width - 1):
            if offset < len(sizes):
                window += sizes[offset]
            if offset >= width:
                window -= sizes[offset - width]
            out.append(window)
        sizes = out
    return sizes


def coxeter_frontier_bound(graph):
 a=graph.action;n=graph.state_elements
 if a['kind']!='permutation' or n<2 or len(set(graph.start))!=n:return None
 expected=set()
 for i in range(n-1):
  g=list(range(n));g[i],g[i+1]=g[i+1],g[i];expected.add(tuple(g))
 if {tuple(g) for g in a['generators']}!=expected:return None
 # Length in adjacent transpositions is the inversion number. Coefficients
 # count each exact layer; every rank's layer is bounded by its global size.
 sizes=_unit_interval_product(range(1,n+1))
 return {'kind':'CERTIFIED_COXETER_GLOBAL_FRONTIER','maximum_frontier':max(sizes),'maximum_live_states':max(sum(sizes[max(0,j-2):j+1]) for j in range(len(sizes))),'order':sum(sizes),'depth':len(sizes)-1,'scope':'global peak is a safe per-rank upper bound, independent of hash balance'}

def independent_swap_frontier_bound(graph):
 if graph.action["kind"] != "permutation":
  return None
 used = set()
 for generator in graph.action["generators"]:
  moved = [index for index, source in enumerate(generator) if index != source]
  if len(moved) != 2:
   return None
  left, right = moved
  if left in used or right in used or graph.start[left] == graph.start[right]:
   return None
  used.update(moved)
 dimensions = len(used) // 2
 return {"kind": "CERTIFIED_INDEPENDENT_SWAPS", "order": 1 << dimensions,
         "maximum_frontier": comb(dimensions, dimensions // 2)}


def _path_layer_polynomial(path_counts, check=None):
    sizes = [1]
    progress = ProofProgress(check)
    for counts in path_counts:
        if check is not None:
            check()
        previous = counts[0]
        for count in counts[1:]:
            # Multiply by the Gaussian binomial for interleaving the new
            # group with the previous ones. Each partial product is a
            # polynomial: [previous + i choose i]_q.
            for i in range(1, count + 1):
                numerator_shift = previous + i
                out = [0] * (len(sizes) + previous)
                for depth in range(len(out)):
                    if check is not None:
                        check()
                    if depth < len(sizes):
                        out[depth] = sizes[depth]
                    if depth >= numerator_shift:
                        out[depth] -= sizes[depth - numerator_shift]
                    if depth >= i:
                        out[depth] += out[depth - i]
                sizes = out
                rest = count - i
                progress.advance(len(out), rest*len(out) + previous*rest*(rest+1)//2)
            previous += count
    return sizes


def _convolve_layers(left, right, check=None):
    """Exact nonnegative layer convolution with optional sparse differences.

    If B is piecewise constant, multiply A by (1-z)B and integrate
    coefficients once. The operation count includes both change scans,
    the selected replay scan, and the integration. No timing transfer.
    """
    if not left or not right:
        return []
    if len(left) > len(right):
        left, right = right, left
    width = len(left) + len(right) - 1
    progress = ProofProgress(check)
    if check is None:check=lambda:None
    if len(left)==1:
        if left[0]==1:return list(right)
        return [left[0]*v for v in right]
    if all(x == right[0] for x in right):
        left, right = right, left
    sizes = [0] * width
    if all(x == left[0] for x in left):
        total = 0
        for depth in range(width):
            if depth < len(right):
                total += right[depth]
            if depth >= len(left):
                total -= right[depth-len(left)]
            sizes[depth] = total * left[0]
            progress.advance(1, width-depth-1)
        return sizes
    # For small or dense profiles, do not buy an additional scan unless
    # even its cheapest possible outcome reduces the coefficient work.
    a,b=len(left),len(right)
    scan=2*(a+b)+width
    dense=a*b
    if scan+min(a,b)<dense:
        def jumps(seq):
            prev=0
            for i,v in enumerate(seq):
                check()
                delta=v-prev
                if delta:yield i,delta
                prev=v
            if prev:yield len(seq),-prev
        jl=sum(1 for _ in jumps(left))
        jr=sum(1 for _ in jumps(right))
        if min(jl*b,jr*a)+scan<dense:
            if jr*a<jl*b:
                left,right=right,left
                jl=jr
            count=0
            for shift,delta in jumps(left):
                check()
                # The last coefficient of (1-z)AB lies just beyond
                # the returned interval and is not needed.
                for i,v in enumerate(right):
                    if shift+i>=width:break
                    sizes[shift+i]+=delta*v
                count+=1
                progress.advance(len(right),(jl-count)*len(right)+width)
            total=0
            for i,v in enumerate(sizes):
                total+=v
                sizes[i]=total
                progress.advance(1,width-i-1)
            return sizes
    for prefix, ways in enumerate(left):
        check()
        for depth, count in enumerate(right, prefix):
            sizes[depth] += ways * count
        progress.advance(len(right), (len(left)-prefix-1)*len(right))
    return sizes


def transposition_path_components(graph, *, check=None):
    """Compile disjoint position paths and their original generator IDs."""
    if graph.action["kind"] != "permutation":
        return None
    start = graph.start
    neighbors = [{} for _ in start]
    for label, move in enumerate(graph.action["generators"]):
        if check is not None:
            check()
        changed = [position for position, source in enumerate(move) if position != source]
        if not changed:
            continue
        if len(changed) != 2:
            return None
        left, right = changed
        neighbors[left].setdefault(right, label)
        neighbors[right].setdefault(left, label)
    unseen = set(range(len(start)))
    paths = []
    while unseen:
        if check is not None:
            check()
        component = [unseen.pop()]
        for position in component:
            adjacent = neighbors[position].keys() & unseen
            unseen.difference_update(adjacent)
            component.extend(adjacent)
        if len(component) == 1:
            paths.append((tuple(component), ()))
            continue
        if any(len(neighbors[position]) > 2 for position in component):
            return None
        endpoints = [position for position in component if len(neighbors[position]) == 1]
        if len(endpoints) != 2:
            return None
        path = [min(endpoints)]
        labels = []
        previous = None
        while True:
            following = next((p for p in neighbors[path[-1]] if p != previous), None)
            if following is None:
                break
            labels.append(neighbors[path[-1]][following])
            previous = path[-1]
            path.append(following)
        paths.append((tuple(path), tuple(labels)))
    return tuple(paths)


def transposition_path_distance(paths, start, target, check):
    """Count inversions of the stable occurrence matching in O(n log n)."""
    if len(target) != len(start):
        raise ValueError("TARGET_WIDTH")
    distance = 0
    for path, _ in paths:
        check()
        positions = {}
        for rank, position in enumerate(path, 1):
            positions.setdefault(start[position], deque()).append(rank)
        tree = [0] * (len(path) + 1)
        for matched, position in enumerate(path):
            check()
            occurrences = positions.get(target[position])
            if not occurrences:
                return None
            rank = occurrences.popleft()
            # Subtract already matched occurrences to this rank's left.
            distance += matched
            prefix = rank
            while prefix:
                distance -= tree[prefix]
                prefix -= prefix & -prefix
            while rank < len(tree):
                tree[rank] += 1
                rank += rank & -rank
    return distance


def transposition_path_witness(paths, start, target, check):
    """Cross each inversion of the stable occurrence matching once."""
    if len(target) != len(start):
        raise ValueError("TARGET_WIDTH")
    word = []
    for path, labels in paths:
        check()
        current = [start[position] for position in path]
        wanted = [target[position] for position in path]
        if Counter(current) != Counter(wanted):
            return None
        for index, symbol in enumerate(wanted):
            check()
            source = current.index(symbol, index)
            word.extend(labels[step] for step in range(source - 1, index - 1, -1))
            current[index + 1:source + 1] = current[index:source]
            current[index] = symbol
    return tuple(word)


@dataclass(frozen=True)
class _TranspositionPathPlan:
    positions: tuple
    symbols: tuple
    counts: tuple
    maximum: int
    occurrences: tuple = ()
    strides: tuple = ()
    suffix_maxima: tuple = ()
    region_symbols: tuple = ()
    region_parent: tuple[int, int] | None = None


def _path_plan(positions, occurrences, *, region_parent=None):
    counts = tuple(map(len, occurrences.values()))
    size = len(positions)
    maximum = (size * size - sum(count * count for count in counts)) // 2
    interleaved = any(indices[-1] - indices[0] + 1 != len(indices) for indices in occurrences.values())
    return _TranspositionPathPlan(
        tuple(positions), tuple(occurrences), counts, maximum,
        tuple(map(tuple, occurrences.values())) if interleaved else (),
        region_parent=region_parent,
    )


def _append_path_factors(paths, positions, occurrences):
    path = _path_plan(positions, occurrences)
    if not path.occurrences:
        paths.append(path)
        return
    regions = []
    end = -1
    for symbol, indices in occurrences.items():
        if indices[0] > end:
            regions.append({})
        regions[-1][symbol] = indices
        end = max(end, indices[-1])
    if len(regions) == 1:
        paths.append(path)
        return

    # All occurrences in one region precede every occurrence in the next.
    # Therefore the cross-region inversions depend only on the coarse word.
    # Within a region only the order of its own occurrences matters.
    counts = tuple(sum(map(len, region.values())) for region in regions)
    maximum = (len(positions) ** 2 - sum(count * count for count in counts)) // 2
    singletons = tuple(next(iter(region)) if len(region) == 1 else None for region in regions)
    parent = len(paths)
    paths.append(_TranspositionPathPlan(
        tuple(positions), tuple(range(len(regions))), counts, maximum, region_symbols=singletons,
    ))
    begin = 0
    for index, (region, count) in enumerate(zip(regions, counts)):
        end = begin + count
        if len(region) > 1:
            local = {symbol: [position - begin for position in indices]
                     for symbol, indices in region.items()}
            paths.append(_path_plan(positions[begin:end], local, region_parent=(parent, index)))
        begin = end


def _unused_before(occurrences, consumed, position):
    return position - sum(min(count, bisect_left(indices, position))
                          for indices, count in zip(occurrences, consumed))


def _interleaved_suffix_histograms(path, strides, slots, keep_paths, check=None, *, storage=None):
    """Count inversions internal to the unused suffix for every count vector."""
    if storage is None:
        storage = ProofStorage(check)
        storage.fits(slots * (storage.pointer + getsizeof([]) + storage.pointer))
    progress = ProofProgress(check)
    histograms = [None] * slots
    histograms[-1] = [1]
    for key in range(slots - 2, -1, -1):
        if check is not None:
            check()
        consumed = tuple(key // stride % (count + 1) for stride, count in zip(strides, path.counts))
        histogram = []
        for symbol, count in enumerate(consumed):
            if count == path.counts[symbol]:
                continue
            # Taking the earliest unused occurrence of this symbol puts it
            # ahead of every still-unused occurrence at a smaller source index.
            first = path.occurrences[symbol][count]
            shift = _unused_before(path.occurrences, consumed, first)
            tail = histograms[key + strides[symbol]]
            width = shift + len(tail)
            if width > len(histogram):
                histogram.extend([0] * (width - len(histogram)))
            for index, ways in enumerate(tail, shift):
                histogram[index] += ways
        storage.retain(getsizeof(histogram) + storage.pointer)
        histograms[key] = histogram
        progress.advance(1, key)
    result = histograms[0]
    maxima = tuple(len(histogram) - 1 for histogram in histograms) if keep_paths else ()
    return result, maxima


def _path_histograms(paths, keep_paths, check=None):
    if check is not None:
        check()
    contiguous = [path for path in paths if not path.occurrences]
    degree = sum(path.maximum for path in contiguous)
    counts = [sorted(path.counts, reverse=True) for path in contiguous]
    storage = ProofStorage(check)
    interleaved = {}
    for index, path in enumerate(paths):
        if check is not None:
            check()
        if not path.occurrences:
            continue
        strides, slots = [], 1
        for count in path.counts:
            strides.append(slots)
            slots *= count + 1
        degree += path.maximum
        interleaved[index] = tuple(strides), slots
    storage.fits((degree+1)*storage.pointer)
    sizes = _path_layer_polynomial(counts, check=check)
    for index, (strides, slots) in interleaved.items():
        path = paths[index]
        # Every count vector retains a nonempty list until the root is
        # complete. Check the table, headers and one coefficient per row
        # before entering the DP, even for a counts-only request.
        storage.refresh()
        storage.fits(slots * (storage.pointer + getsizeof([]) + storage.pointer))
        histogram, maxima = _interleaved_suffix_histograms(
            path, strides, slots, keep_paths, check=check, storage=storage,
        )
        sizes = _convolve_layers(sizes, histogram, check)
        if keep_paths:
            paths[index] = replace(path, maximum=len(histogram) - 1, strides=strides, suffix_maxima=maxima)
    return tuple(sizes), tuple(paths) if keep_paths else ()


def _transposition_geometry(graph, *, keep_paths=False, check=None):
    if check is not None:
        check()
    action = graph.action
    if action['kind'] != 'permutation':
        return None
    start = graph.start
    neighbors = [set() for _ in start]
    for generator in action['generators']:
        if check is not None:
            check()
        changed = [index for index, source in enumerate(generator) if index != source]
        if not changed:
            continue
        if len(changed) != 2:
            return None
        left, right = changed
        neighbors[left].add(right)
        neighbors[right].add(left)

    unseen = set(range(len(start)))
    domain, diameter = 1, 0
    paths = []
    exact_paths = True
    while unseen:
        if check is not None:
            check()
        component = [unseen.pop()]
        for position in component:
            if check is not None:
                check()
            new = neighbors[position] & unseen
            unseen.difference_update(new)
            component.extend(new)
        counts = Counter(start[position] for position in component)
        if len(counts) == 1:
            continue
        size = len(component)
        seen = 0
        for count in counts.values():
            seen += count
            domain *= comb(seen, count)
        diameter += comb(size, 2)
        degrees = [len(neighbors[position]) for position in component]
        if max(degrees) > 2 or sum(degrees) != 2 * (size - 1):
            exact_paths = False
            continue
        position = min(p for p in component if len(neighbors[p]) == 1)
        ordered = []
        prior = None
        while position is not None:
            if check is not None:
                check()
            ordered.append(position)
            following = next((p for p in neighbors[position] if p != prior), None)
            prior, position = position, following
        occurrences = {}
        for index, position in enumerate(ordered):
            occurrences.setdefault(start[position], []).append(index)
        _append_path_factors(paths, ordered, occurrences)

    diameter = min(diameter, domain - 1)
    try:
        layers, plans = _path_histograms(paths, keep_paths, check=check) if exact_paths else (None, ())
    except (ProofUnavailable, MemoryError):
        # The domain and diameter bound require no exact histogram.
        layers, plans = None, ()
    if layers is not None:
        if sum(layers) != domain:
            raise RuntimeError("TRANSPOSITION_LAYER_DOMAIN_MISMATCH")
        diameter = len(layers) - 1
    peak = max(layers) if layers is not None else None
    # Apart from the one seed, the remaining states occupy at most diameter layers.
    minimum = peak if peak is not None else (domain - 2) // diameter + 1 if diameter else 1
    geometry = {'kind': 'CERTIFIED_TRANSPOSITION_COMPONENTS', 'rank_domain': domain,
                'diameter_upper_bound': diameter, 'minimum_peak_frontier': minimum, 'maximum_frontier': peak}
    return geometry, layers, plans


def transposition_geometry(graph, *, include_layers=False, check=None):
    """Certify domain and frontier bounds of isolated adjacent-swap components.

    In a connected position component the exact domain is multinomial,
    even if the edges branch. Moving each target token to a spanning-tree
    leaf and removing that leaf gives a diameter upper bound. When the
    changing components are paths, independent inversion distances add.
    Contiguous symbol blocks use Gaussian multinomials. Interleaving is
    factored into disjoint regions and counted with bounded suffix histograms.
    """
    planned = _transposition_geometry(graph, check=check)
    if planned is None:
        return None
    geometry, layers, _ = planned
    if include_layers and layers is not None:
        geometry['layer_sizes'] = layers
    return geometry


@dataclass(frozen=True)
class TranspositionPathLayers:
    """Exact layers and state enumeration for disjoint adjacent-swap paths."""

    start: tuple
    paths: tuple
    sizes: tuple
    domain: int

    @classmethod
    @optional_proof
    def compile(cls, graph, *, check=None):
        if check is not None:
            check()
        planned = _transposition_geometry(graph, keep_paths=True, check=check)
        if planned is None:
            return None
        geometry, sizes, paths = planned
        if sizes is None:
            return None
        return cls(tuple(graph.start), paths, sizes, geometry["rank_domain"])

    def layer_sizes(self):
        return self.sizes

    def iter_layer_states(self, depth):
        if not 0 <= depth < len(self.sizes):
            return
        state = list(self.start)
        region_at = [0] * len(state)
        suffix_maxima = [0] * (len(self.paths) + 1)
        for i in range(len(self.paths) - 1, -1, -1):
            suffix_maxima[i] = self.paths[i].maximum + suffix_maxima[i + 1]

        def visit(path_index, remaining):
            if path_index == len(self.paths):
                yield tuple(state)
                return
            path = self.paths[path_index]
            positions = path.positions
            if path.region_parent is not None:
                parent, region = path.region_parent
                positions = tuple(position for position in self.paths[parent].positions
                                  if region_at[position] == region)
            if path.suffix_maxima:
                yield interleaved(path, path_index, positions, [0] * len(path.symbols), 0, 0, remaining)
            else:
                output = region_at if path.region_symbols else state
                yield contiguous(path, path_index, positions, output, list(path.counts), 0, remaining, path.maximum)

        def contiguous(path, path_index, positions, output, counts, index, remaining, capacity):
            size = len(positions)
            if index == size:
                if path.region_symbols:
                    for position in positions:
                        symbol = path.region_symbols[region_at[position]]
                        if symbol is not None:
                            state[position] = symbol
                yield visit(path_index + 1, remaining)
                return
            lower = 0
            later = suffix_maxima[path_index + 1]
            for symbol, count in enumerate(counts):
                if count:
                    following = capacity - (size - index - count)
                    if lower <= remaining <= lower + following + later:
                        counts[symbol] -= 1
                        output[positions[index]] = path.symbols[symbol]
                        yield contiguous(
                            path, path_index, positions, output, counts, index + 1, remaining - lower, following,
                        )
                        counts[symbol] += 1
                    lower += count

        def interleaved(path, path_index, positions, consumed, key, index, remaining):
            if index == len(positions):
                yield visit(path_index + 1, remaining)
                return
            later = suffix_maxima[path_index + 1]
            for symbol, count in enumerate(consumed):
                if count == path.counts[symbol]:
                    continue
                first = path.occurrences[symbol][count]
                shift = _unused_before(path.occurrences, consumed, first)
                child = key + path.strides[symbol]
                # Remaining multiset words are connected by adjacent swaps,
                # so all inversion counts between 0 and the maximum occur.
                if 0 <= remaining - shift <= path.suffix_maxima[child] + later:
                    state[positions[index]] = path.symbols[symbol]
                    consumed[symbol] += 1
                    yield interleaved(
                        path, path_index, positions, consumed, child, index + 1, remaining - shift,
                    )
                    consumed[symbol] -= 1

        yield from _rows(visit(0, depth))


def _star_outer_cycle_cost(length):
    return 0 if length == 1 else length + 1


def _star_layer_coefficients(maximum_leaves, check):
    # Outer cycles of length one cost zero, those of length j>=2 cost j+1.
    # Their exponential generating function A(z) satisfies
    # (1-tz) A'(z) = (1 + (t**3-t)z) A(z). A marked pivot adds a
    # sequence of leaves at unit cost, hence B(z) = A(z)/(1-tz).
    # Both arrays now take linear work per row, quadratic in total.
    storage = ProofStorage(check)
    storage.fits(maximum_leaves * (maximum_leaves+1) * storage.pointer)
    progress = ProofProgress(check)
    total = maximum_leaves * (maximum_leaves+1) // 2
    outer, with_pivot = [(1,)], [(1,)]
    for leaves in range(1, maximum_leaves + 1):
        check()
        m = leaves - 1
        counts = [0] * (leaves + leaves // 2 + 1)
        for degree, ways in enumerate(outer[m]):
            counts[degree] += ways
            counts[degree+1] += m*ways
        if m:
            for degree, ways in enumerate(outer[m-1]):
                counts[degree+1] -= m*ways
                counts[degree+3] += m*ways
        outer.append(tuple(counts))
        for degree, ways in enumerate(with_pivot[m]):
            counts[degree+1] += leaves*ways
        with_pivot.append(tuple(counts))
        storage.retain(getsizeof(outer[-1]) + getsizeof(with_pivot[-1]))
        progress.advance(leaves, total-leaves*(leaves+1)//2)
    return tuple(outer), tuple(with_pivot)


def _layer_coefficient(sizes, depth):
    return sizes[depth] if 0 <= depth < len(sizes) else 0


@dataclass(frozen=True)
class StarTranspositionLayers:
    """Cycle-count histogram and layer enumeration of certified stars."""

    start: tuple
    stars: tuple
    outer_sizes: tuple
    local_sizes: tuple
    suffix_sizes: tuple
    domain: int

    backend = "analytic_star_transpositions"

    @classmethod
    @optional_proof
    def compile(cls, graph, *, check=None):
        check = check if check is not None else lambda: None
        paths = StarTranspositionPaths.compile(graph, check)
        if paths is None:
            return None
        stars = tuple((pivot, tuple(sorted(labels))) for pivot, labels in paths.stars if labels)
        outer, local = _star_layer_coefficients(max(len(leaves) for _, leaves in stars), check)
        suffix = [(1,)] * (len(stars) + 1)
        for i in range(len(stars) - 1, -1, -1):
            suffix[i] = tuple(_convolve_layers(local[len(stars[i][1])], suffix[i + 1], check))
        domain = prod(factorial(len(leaves) + 1) for _, leaves in stars)
        if sum(suffix[0]) != domain:
            raise RuntimeError("STAR_TRANSPOSITION_LAYER_DOMAIN")
        return cls(paths.start, stars, outer, local, tuple(suffix), domain)

    def layer_sizes(self):
        return self.suffix_sizes[0]

    def iter_layer_states(self, depth):
        if not _layer_coefficient(self.layer_sizes(), depth):
            return
        state = list(self.start)

        def write_cycle(first, tail):
            previous = first
            for position in tail:
                state[previous] = self.start[position]
                previous = position
            state[previous] = self.start[first]

        def write_outer(unused, distance, index, later):
            if distance == 0:
                for position in unused:
                    state[position] = self.start[position]
                yield visit(index + 1, later)
                return
            first, *others = unused
            leaves = len(unused)
            for length in range(1, leaves + 1):
                child_distance = distance - _star_outer_cycle_cost(length)
                if not _layer_coefficient(self.outer_sizes[leaves - length], child_distance):
                    continue
                for tail in permutations(others, length - 1):
                    write_cycle(first, tail)
                    used = set(tail)
                    after = tuple(position for position in others if position not in used)
                    yield write_outer(after, child_distance, index, later)

        def visit(index, remaining):
            if index == len(self.stars):
                yield tuple(state)
                return
            pivot, positions = self.stars[index]
            leaves = len(positions)
            for distance, count in enumerate(self.local_sizes[leaves]):
                later = remaining - distance
                if not count or not _layer_coefficient(self.suffix_sizes[index + 1], later):
                    continue
                for used in range(min(distance, leaves) + 1):
                    if not _layer_coefficient(self.outer_sizes[leaves - used], distance - used):
                        continue
                    for tail in permutations(positions, used):
                        write_cycle(pivot, tail)
                        used_positions = set(tail)
                        unused = tuple(position for position in positions if position not in used_positions)
                        yield write_outer(unused, distance - used, index, later)

        yield from _rows(visit(0, depth))


@dataclass(frozen=True)
class _EnumeratedPermutationFactor:
    positions: tuple
    seed: tuple
    layers: tuple
    moves: tuple

    def layer_sizes(self):
        return tuple(map(len, self.layers))

    def iter_layer_states(self, depth):
        return iter(self.layers[depth])

    def start_distances(self, _check):
        return {state: depth for depth, layer in enumerate(self.layers) for state in layer}

    def target_distances(self, target, check):
        from .permutation_coordinates import _inverse_sources

        inverses = tuple(_inverse_sources(move) for move, _ in self.moves)
        # In this finite orbit every inverse is a positive power of its move.
        distances = {target: 0}
        pending = deque([target])
        period = 0
        while pending:
            check()
            state = pending.popleft()
            depth = distances[state] + 1
            for move in inverses:
                parent = tuple(state[index] for index in move)
                if parent not in distances:
                    distances[parent] = depth
                    pending.append(parent)
                elif period != 1:
                    # The distance differences telescope along any walk.
                    period = gcd(period, depth - distances[parent])
        if len(distances) != sum(map(len, self.layers)):
            raise RuntimeError("ANALYTIC_PRODUCT_REVERSE_DOMAIN_MISMATCH")
        return distances, period

    def shortest_word(self, state, lookup, check):
        from .permutation_coordinates import _inverse_sources

        inverses = tuple((_inverse_sources(move), label) for move, label in self.moves)
        reversed_word = []
        for previous_depth in range(lookup[state] - 1, -1, -1):
            check()
            for inverse, label in inverses:
                parent = tuple(state[index] for index in inverse)
                if lookup.get(parent) == previous_depth:
                    reversed_word.append(label)
                    state = parent
                    break
            else:
                raise RuntimeError("ANALYTIC_PRODUCT_PREDECESSOR_MISMATCH")
        yield from reversed(reversed_word)


@dataclass(frozen=True)
class _AnalyticPermutationDistances:
    plan: tuple | StarTranspositionPaths
    target: tuple
    check: Callable[[], None]

    def get(self, state):
        if isinstance(self.plan, StarTranspositionPaths):
            plan = replace(self.plan, start=state)
            relative = plan.project(self.target, self.check)
            return None if relative is None else plan.distance(relative, self.check)
        return transposition_path_distance(self.plan, state, self.target, self.check)

    def __getitem__(self, state):
        distance = self.get(state)
        if distance is None:
            raise RuntimeError("ANALYTIC_PRODUCT_REVERSE_DOMAIN_MISMATCH")
        return distance


@dataclass(frozen=True)
class _AnalyticPermutationFactor:
    positions: tuple
    seed: tuple
    layers: TranspositionPathLayers | StarTranspositionLayers
    distance_plan: tuple | StarTranspositionPaths
    labels: tuple

    @classmethod
    def compile(cls, positions, seed, moves, check):
        from .graph_definition import GraphDefinition

        check = check if check is not None else lambda: None
        check()
        graph = GraphDefinition.permutation([list(move) for move, _ in moves], list(seed))
        paths = transposition_path_components(graph, check=check)
        if paths is not None:
            layers = TranspositionPathLayers.compile(graph, check=check)
            plan = paths
        else:
            plan = StarTranspositionPaths.compile(graph, check)
            layers = None if plan is None else StarTranspositionLayers.compile(graph, check=check)
        check()
        if layers is None:
            return None
        return cls(positions, seed, layers, plan, tuple(label for _, label in moves))

    def layer_sizes(self):
        return self.layers.layer_sizes()

    def iter_layer_states(self, depth):
        return self.layers.iter_layer_states(depth)

    def start_distances(self, check):
        # Both certified action sets are undirected.
        return _AnalyticPermutationDistances(self.distance_plan, self.seed, check)

    def target_distances(self, target, check):
        # Distinct tokens give parity and every edge can be reversed in one
        # step. A path with repeated tokens has an adjacent-equal self-loop.
        period = 2 if len(set(self.seed)) == len(self.seed) else 1
        return _AnalyticPermutationDistances(self.distance_plan, target, check), period

    def shortest_word(self, state, _lookup, check):
        if isinstance(self.distance_plan, StarTranspositionPaths):
            relative = self.distance_plan.project(state, check)
            labels = self.distance_plan.shortest_word(relative, check)
        else:
            labels = transposition_path_witness(self.distance_plan, self.seed, state, check)
        yield from (self.labels[label] for label in labels)


@dataclass(frozen=True)
class _CompleteTranspositionDistances:
    position_of: dict
    check: Callable[[], None]

    def get(self, state):
        self.check()
        relative = [self.position_of.get(value) for value in state]
        if len(relative) != len(self.position_of) or None in relative or len(set(relative)) != len(relative):
            return None
        # Each transposition changes the cycle count by exactly one.
        visited = bytearray(len(relative))
        distance = len(relative)
        for position in range(len(relative)):
            if visited[position]:
                continue
            distance -= 1
            while not visited[position]:
                visited[position] = 1
                position = relative[position]
        return distance

    def __getitem__(self, state):
        distance = self.get(state)
        if distance is None:
            raise RuntimeError("ANALYTIC_PRODUCT_REVERSE_DOMAIN_MISMATCH")
        return distance


@dataclass(frozen=True)
class _BinaryTranspositionDistances:
    reference: tuple
    symbols: tuple
    check: Callable[[], None]

    def get(self, state):
        self.check()
        if len(state) != len(self.reference):
            return None
        first, second = self.symbols
        lost = gained = 0
        for current, desired in zip(state, self.reference):
            if current == first and desired == second:
                lost += 1
            elif current == second and desired == first:
                gained += 1
            elif current != desired or current not in self.symbols:
                return None
        # A non-loop swap corrects at most one mismatch of each kind. Any
        # unmatched position can be paired with one of the opposite kind.
        return lost if lost == gained else None

    def __getitem__(self, state):
        distance = self.get(state)
        if distance is None:
            raise RuntimeError("ANALYTIC_PRODUCT_REVERSE_DOMAIN_MISMATCH")
        return distance


@dataclass(frozen=True)
class _BinaryCompleteTranspositionFactor:
    positions: tuple
    seed: tuple
    symbols: tuple
    first_positions: tuple
    second_positions: tuple
    sizes: tuple
    labels: dict

    @classmethod
    def from_labels(cls, positions, seed, labels):
        first, second = dict.fromkeys(seed)
        first_positions = tuple(i for i, value in enumerate(seed) if value == first)
        second_positions = tuple(i for i, value in enumerate(seed) if value == second)
        a, b = len(first_positions), len(second_positions)
        sizes = tuple(comb(a, depth) * comb(b, depth) for depth in range(min(a, b) + 1))
        return cls(positions, seed, (first, second), first_positions, second_positions, sizes, labels)

    def layer_sizes(self):
        return self.sizes

    def iter_layer_states(self, depth):
        if not 0 <= depth < len(self.sizes):
            return
        first, second = self.symbols
        for removed in combinations(self.first_positions, depth):
            partial = list(self.seed)
            for position in removed:
                partial[position] = second
            for added in combinations(self.second_positions, depth):
                state = partial.copy()
                for position in added:
                    state[position] = first
                yield tuple(state)

    def start_distances(self, check):
        return self.target_distances(self.seed, check)[0]

    def target_distances(self, target, check):
        # Width is at least three, so every state has an equal-symbol pair.
        return _BinaryTranspositionDistances(target, self.symbols, check), 1

    def shortest_word(self, target, _lookup, check):
        first, second = self.symbols
        removed = (position for position in self.first_positions if target[position] == second)
        added = (position for position in self.second_positions if target[position] == first)
        for left, right in zip(removed, added, strict=True):
            check()
            yield self.labels[min(left, right), max(left, right)]


@dataclass(frozen=True)
class _BinaryTreeDistances:
    """Sum the unit transport required across each unique tree edge."""

    target: tuple
    symbols: tuple
    edges: tuple
    check: Callable[[], None]

    def balances(self, state):
        self.check()
        if len(state) != len(self.target):
            return None
        one = self.symbols[1]
        if any(value not in self.symbols for value in state):
            return None
        balances = [int(source == one) - int(target == one) for source, target in zip(state, self.target)]
        for child, parent, _ in self.edges:
            balances[parent] += balances[child]
        return balances if balances[0] == 0 else None

    def get(self, state):
        balances = self.balances(state)
        return None if balances is None else sum(map(abs, balances))

    def __getitem__(self, state):
        distance = self.get(state)
        if distance is None:
            raise RuntimeError("ANALYTIC_PRODUCT_REVERSE_DOMAIN_MISMATCH")
        return distance


@dataclass(frozen=True)
class _BinaryTreeTranspositionFactor:
    positions: tuple
    seed: tuple
    symbols: tuple
    edges: tuple
    children: tuple
    initial_counts: tuple

    @classmethod
    def compile(cls, positions, seed, moves, check):
        width = len(positions)
        symbols = Counter(seed)
        if width < 4 or len(symbols) != 2 or len(moves) != width - 1:
            return None
        neighbors = [[] for _ in positions]
        for move, label in moves:
            if check is not None:
                check()
            changed = [index for index, source in enumerate(move) if index != source]
            if len(changed) != 2:
                return None
            left, right = changed
            neighbors[left].append((right, label))
            neighbors[right].append((left, label))
        if max(map(len, neighbors)) <= 2:
            return None  # Paths have their own certificate.

        children = [[] for _ in positions]
        order = [0]
        seen = {0}
        edges = []
        for parent in order:
            for child, label in neighbors[parent]:
                if child not in seen:
                    seen.add(child)
                    order.append(child)
                    children[parent].append(child)
                    edges.append((child, parent, label))
        if len(order) != width:
            return None
        edges.reverse()
        # Track the less frequent symbol to reduce the count dimension.
        zero, one = sorted(symbols, key=lambda value: (-symbols[value], value))
        initial = [int(value == one) for value in seed]
        for child, parent, _ in edges:
            initial[parent] += initial[child]
        return cls(positions, seed, (zero, one), tuple(edges), tuple(map(tuple, children)), tuple(initial))

    def start_distances(self, check):
        return self.target_distances(self.seed, check)[0]

    def target_distances(self, target, check):
        # The connected orbit includes a state with an equal-edge loop,
        # even when every edge changes the particular start state.
        return _BinaryTreeDistances(target, self.symbols, self.edges, check), 1

    def shortest_word(self, target, _lookup, check):
        distances = self.target_distances(target, check)[0]
        balances = distances.balances(self.seed)
        if balances is None:
            raise RuntimeError("ANALYTIC_PRODUCT_REVERSE_DOMAIN_MISMATCH")
        state = list(self.seed)
        one = self.symbols[1]
        remaining = sum(map(abs, balances))
        while remaining:
            check()
            for child, parent, label in self.edges:
                balance = balances[child]
                if not balance:
                    continue
                source, destination = (child, parent) if balance > 0 else (parent, child)
                if state[source] == one and state[destination] != one:
                    state[source], state[destination] = state[destination], state[source]
                    balances[child] += -1 if balance > 0 else 1
                    remaining -= 1
                    yield label
                    break
            else:
                # A nonzero flow has an occupied source and an empty sink,
                # hence a legal forward swap on a path between them.
                raise RuntimeError("ANALYTIC_BINARY_TREE_FLOW_MISMATCH")


@dataclass(frozen=True)
class _BinaryTreeTranspositionLayers(_BinaryTreeTranspositionFactor):
    prefixes: tuple
    sizes: tuple

    @classmethod
    def from_tree(cls, tree, budget, check):
        # Prefix tables index (ones, internal edge cost) for each rooted
        # subtree. Charge each convolution pair before allocating outputs.
        ones = tree.initial_counts[0]
        prefixes = [None] * len(tree.positions)
        postorder = [child for child, _, _ in tree.edges]
        postorder.append(0)
        storage = ProofStorage(check)
        for node in postorder:
            if check is not None:
                check()
            tables = [{(0, 0): 1, (1, 0): 1}]
            for child in tree.children[node]:
                previous = tables[-1]
                child_totals = prefixes[child][-1]
                terms = len(previous) * len(child_totals)
                if terms > budget:
                    return None, budget
                budget -= terms
                following = Counter()
                progress = ProofProgress(check)
                pending = terms
                for (prior_count, prior_cost), prior_ways in previous.items():
                    for i, ((count, cost), ways) in enumerate(child_totals.items()):
                        if check is not None:
                            check()
                        total = prior_count + count
                        if total <= ones:
                            edge_cost = abs(count - tree.initial_counts[child])
                            following[total, prior_cost + cost + edge_cost] += prior_ways * ways
                    pending -= len(child_totals)
                    progress.advance(len(child_totals), pending)
                    storage.fits(getsizeof(following))
                storage.retain(getsizeof(following) + len(following)*storage.tuple_bytes(2))
                tables.append(following)
            prefixes[node] = tuple(tables)
        root = {cost: ways for (count, cost), ways in prefixes[0][-1].items() if count == ones}
        sizes = tuple(root.get(depth, 0) for depth in range(max(root) + 1))
        layers = cls(tree.positions, tree.seed, tree.symbols, tree.edges, tree.children, tree.initial_counts,
                     tuple(prefixes), sizes)
        return layers, budget

    def layer_sizes(self):
        return self.sizes

    def iter_layer_states(self, depth):
        if not 0 <= depth < len(self.sizes):
            return
        state = list(self.seed)

        def visit(tasks):
            if not tasks:
                yield tuple(state)
                return
            (node, child_count, ones, cost), rest_tasks = tasks
            if child_count == 0:
                state[node] = self.symbols[ones]
                yield visit(rest_tasks)
                return
            child = self.children[node][child_count - 1]
            previous = self.prefixes[node][child_count - 1]
            for count, internal in self.prefixes[child][-1]:
                rest = ones - count, cost - internal - abs(count - self.initial_counts[child])
                if rest not in previous:
                    continue
                tail = (node, child_count - 1, *rest), rest_tasks
                yield visit(((child, len(self.children[child]), count, internal), tail))

        root = 0, len(self.children[0]), self.initial_counts[0], depth
        yield from _rows(visit((root, ())))


def _minimum_transport_assignment(costs, check):
    """Minimum square assignment, returned as the source row for each sink."""
    size = len(costs)
    # Index zero is the dummy column at which each augmenting search starts.
    source_potential = [0] * (size + 1)
    sink_potential = [0] * (size + 1)
    source_for_sink = [0] * (size + 1)
    for source in range(1, size + 1):
        source_for_sink[0] = source
        predecessor = [0] * (size + 1)
        visited = bytearray(size + 1)
        slack = [None] * (size + 1)
        sink = 0
        while True:
            check()
            visited[sink] = 1
            row = source_for_sink[sink]
            delta = None
            for other in range(1, size + 1):
                if visited[other]:
                    continue
                reduced = costs[row - 1][other - 1] - source_potential[row] - sink_potential[other]
                if slack[other] is None or reduced < slack[other]:
                    slack[other] = reduced
                    predecessor[other] = sink
                if delta is None or slack[other] < delta:
                    delta, next_sink = slack[other], other
            # Update the dual labels until the cheapest unvisited column is tight.
            for other in range(size + 1):
                if visited[other]:
                    source_potential[source_for_sink[other]] += delta
                    sink_potential[other] -= delta
                else:
                    slack[other] -= delta
            sink = next_sink
            if source_for_sink[sink] == 0:
                break
        while sink:
            previous = predecessor[sink]
            source_for_sink[sink] = source_for_sink[previous]
            sink = previous
    return tuple(source - 1 for source in source_for_sink[1:])


@dataclass(frozen=True)
class _BinaryTransportDistances:
    factor: "_BinaryTransportFactor"
    check: Callable[[], None]

    def get(self, state):
        result = self.factor.transport(state, self.check)
        return None if result is None else result[0]


def _transposition_labels(moves, check):
    labels = {}
    for move, label in moves:
        if check is not None:
            check()
        changed = tuple(index for index, source in enumerate(move) if index != source)
        if not changed:
            continue
        if len(changed) != 2:
            return None
        labels.setdefault(changed, label)
    return labels


@dataclass(frozen=True)
class _BinaryBipartiteDistances:
    reference: tuple
    symbols: tuple
    sides: tuple
    check: Callable[[], None]

    def get(self, state):
        self.check()
        if len(state) != len(self.reference):
            return None
        token = self.symbols[0]
        mismatches = [0, 0]
        balance = 0
        for value, wanted, side in zip(state, self.reference, self.sides):
            if value not in self.symbols:
                return None
            if value != wanted:
                mismatches[side] += 1
                balance += 1 if value == token else -1
        # A cross swap corrects at most one mismatch on either side.
        # The factor's witness attains this bound for equal populations.
        return max(mismatches) if balance == 0 else None

    def __getitem__(self, state):
        distance = self.get(state)
        if distance is None:
            raise RuntimeError("ANALYTIC_PRODUCT_REVERSE_DOMAIN_MISMATCH")
        return distance


@dataclass(frozen=True)
class _BinaryBipartiteFactor:
    positions: tuple
    seed: tuple
    symbols: tuple
    sides: tuple
    representatives: tuple
    labels: dict

    @classmethod
    def compile(cls, positions, seed, moves, check):
        width = len(positions)
        if width < 4 or len(moves) < 2 * (width - 2):
            return None
        symbols = tuple(dict.fromkeys(seed))
        if len(symbols) != 2:
            return None
        labels = _transposition_labels(moves, check)
        if labels is None:
            return None
        # In a complete bipartite graph the neighbors of any vertex
        # constitute the entire other side. Check every possible cross edge.
        right = {b for a, b in labels if a == 0}
        if not 2 <= len(right) <= width - 2 or len(labels) != len(right) * (width - len(right)):
            return None
        sides = tuple(int(i in right) for i in range(width))
        if any(sides[a] == sides[b] for a, b in labels):
            return None
        return cls(positions, seed, symbols, sides, (0, min(right)), labels)

    def start_distances(self, check):
        return self.target_distances(self.seed, check)[0]

    def target_distances(self, target, check):
        # All placements of a fixed population are reachable. With at
        # least four positions an equal pair can occupy a cross edge.
        return _BinaryBipartiteDistances(target, self.symbols, self.sides, check), 1

    def shortest_word(self, target, _lookup, check):
        check()
        token = self.symbols[0]
        surplus, deficit = ([], []), ([], [])
        for position, (value, wanted, side) in enumerate(zip(self.seed, target, self.sides)):
            if value != wanted:
                (surplus if value == token else deficit)[side].append(position)

        def label(a, b):
            return self.labels[min(a, b), max(a, b)]

        for side in range(2):
            while surplus[side] and deficit[1 - side]:
                check()
                yield label(surplus[side].pop(), deficit[1 - side].pop())
        # Any remaining surplus and deficit lie on one side. Borrow a
        # correct slot on the other side and restore it after each pair.
        for side in range(2):
            bridge = self.representatives[1 - side]
            while surplus[side]:
                check()
                source, destination = surplus[side].pop(), deficit[side].pop()
                if target[bridge] == token:
                    source, destination = destination, source
                yield label(source, bridge)
                yield label(bridge, destination)


@dataclass(frozen=True)
class _BinaryBipartiteLayers(_BinaryBipartiteFactor):
    populations: tuple
    strata: tuple
    sizes: tuple

    @classmethod
    def from_factor(cls, factor, budget, check):
        populations = ([], [], [], [])
        for position, (symbol, side) in enumerate(zip(factor.seed, factor.sides)):
            populations[2 * side + int(symbol == factor.symbols[1])].append(position)
        a, b, c, d = map(len, populations)
        # Enumerate counts for three populations; conservation determines
        # the fourth. Charge all trials before allocating the coefficients.
        work = (a + 1) * (b + 1) * (c + 1)
        if work > budget:
            return None, budget
        choices = tuple(tuple(comb(size, k) for k in range(size + 1)) for size in (a, b, c, d))
        storage = ProofStorage(check)
        progress = ProofProgress(check)
        strata = [[] for _ in range(len(factor.seed) + 1)]
        sizes = [0] * len(strata)
        for lost_left in range(a + 1):
            for gained_left in range(b + 1):
                if check is not None:
                    check()
                balance = lost_left - gained_left
                for lost_right in range(max(0, -balance), min(c, d - balance) + 1):
                    gained_right = balance + lost_right
                    depth = max(lost_left + gained_left, lost_right + gained_right)
                    counts = (lost_left, gained_left, lost_right, gained_right)
                    storage.retain(getsizeof(counts) + storage.pointer)
                    strata[depth].append(counts)
                    sizes[depth] += prod(weights[count] for weights, count in zip(choices, counts))
                progress.advance(1, (a-lost_left)*(b+1) + b-gained_left)
        stop = max(i for i, size in enumerate(sizes) if size) + 1
        plan = cls(factor.positions, factor.seed, factor.symbols, factor.sides, factor.representatives,
                   factor.labels, tuple(map(tuple, populations)), tuple(map(tuple, strata[:stop])), tuple(sizes[:stop]))
        return plan, budget - work

    def layer_sizes(self):
        return self.sizes

    def iter_layer_states(self, depth):
        if not 0 <= depth < len(self.sizes):
            return
        state = list(self.seed)

        def emit(group, counts):
            if group == len(self.populations):
                yield tuple(state)
                return
            for changed in combinations(self.populations[group], counts[group]):
                for position in changed:
                    state[position] = self.symbols[1 - group % 2]
                yield from emit(group + 1, counts)
                for position in changed:
                    state[position] = self.seed[position]

        for counts in self.strata[depth]:
            yield from emit(0, counts)


@dataclass(frozen=True)
class _BinaryTransportFactor:
    """Exact nearest certificate for a connected position graph with two symbols."""

    positions: tuple
    seed: tuple
    symbols: tuple
    neighbors: tuple
    labels: dict

    @classmethod
    def compile(cls, positions, seed, moves, check):
        counts = Counter(seed)
        if len(counts) != 2:
            return None
        width = len(positions)
        minority = min(counts.values())
        labels = _transposition_labels(moves, check)
        if labels is None:
            return None
        neighbors = [[] for _ in positions]
        for left, right in labels:
            neighbors[left].append(right)
            neighbors[right].append(left)
        # Target tables are consumed one at a time. The winning matching
        # also holds predecessor rows to reconstruct the actual word.
        storage = ProofStorage(check)
        storage.fits(minority * (width + minority) * storage.pointer)
        seen = {0}
        order = [0]
        for vertex in order:
            for neighbor in neighbors[vertex]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    order.append(neighbor)
        if len(seen) != width:
            return None
        symbols = tuple(sorted(counts, key=lambda value: (-counts[value], value)))
        return cls(positions, seed, symbols, tuple(map(tuple, neighbors)), labels)

    def start_distances(self, check):
        return _BinaryTransportDistances(self, check)

    def transport(self, target, check, *, witness=False):
        check()
        if len(target) != len(self.seed):
            return None
        one = self.symbols[1]
        sources, sinks = [], []
        for i, (current, desired) in enumerate(zip(self.seed, target)):
            if desired not in self.symbols:
                return None
            if current != desired:
                (sources if current == one else sinks).append(i)
        if len(sources) != len(sinks):
            return None
        costs, predecessors = [], []
        width = len(self.seed)
        for source in sources:
            check()
            distances = [-1] * width
            previous = [-1] * width if witness else None
            order = [source]
            distances[source] = 0
            for vertex in order:
                for neighbor in self.neighbors[vertex]:
                    if distances[neighbor] < 0:
                        distances[neighbor] = distances[vertex] + 1
                        if previous is not None:
                            previous[neighbor] = vertex
                        order.append(neighbor)
            costs.append([distances[sink] for sink in sinks])
            if previous is not None:
                predecessors.append(previous)
        assignment = _minimum_transport_assignment(costs, check)
        distance = sum(costs[source][sink] for sink, source in enumerate(assignment))
        if not witness:
            return distance, None
        flow = Counter()
        for source, sink in zip(assignment, sinks, strict=True):
            check()
            previous = predecessors[source]
            while sink != sources[source]:
                parent = previous[sink]
                if parent < sink:
                    flow[parent, sink] += 1
                else:
                    flow[sink, parent] -= 1
                sink = parent
        # Every legal walk induces a flow and therefore a matching of cost at
        # most its length. The minimum assignment induces the reverse bound.
        # Canceling flow in both directions cannot strictly decrease its cost.
        if sum(map(abs, flow.values())) != distance:
            raise RuntimeError("ANALYTIC_BINARY_TRANSPORT_COST_MISMATCH")
        return distance, flow

    def shortest_word(self, target, _lookup, check):
        result = self.transport(target, check, witness=True)
        if result is None:
            raise RuntimeError("ANALYTIC_PRODUCT_REVERSE_DOMAIN_MISMATCH")
        distance, flow = result
        state = list(self.seed)
        one = self.symbols[1]
        for _ in range(distance):
            check()
            for (left, right), amount in flow.items():
                if not amount:
                    continue
                source, destination = (left, right) if amount > 0 else (right, left)
                if state[source] == one and state[destination] != one:
                    state[source], state[destination] = state[destination], state[source]
                    flow[left, right] -= 1 if amount > 0 else -1
                    yield self.labels[left, right]
                    break
            else:
                # Before reaching the target, the occupied set has positive net
                # supply, so at least one positive arc leads to an empty vertex.
                raise RuntimeError("ANALYTIC_BINARY_TRANSPORT_FLOW_MISMATCH")
        if tuple(state) != target:
            raise RuntimeError("ANALYTIC_BINARY_TRANSPORT_TARGET_MISMATCH")


@dataclass(frozen=True)
class _BinaryTranspositionWindowFactor:
    """Exact distances for an independently projected binary swap orbit."""

    positions: tuple
    seed: tuple
    symbols: tuple
    swap_masks: tuple
    domain: int
    table_limit: int
    tables: dict = field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def from_edges(cls, positions, seed, edges, target_count):
        counts = Counter(seed)
        symbols = tuple(sorted(counts, key=lambda value: (-counts[value], value)))
        domain = comb(len(seed), counts[symbols[1]])
        masks = tuple((1 << left) | (1 << right) for left, right in edges)
        return cls(positions, seed, symbols, masks, domain, min(target_count + 1, domain))

    def table_cost(self):
        # Charge one additional complete packed table during conversion to the
        # tuple keys used by the shared product writer.
        states = self.domain * (self.table_limit + 1)
        elements = self.domain * (self.table_limit * len(self.seed) + 1)
        return states, elements

    def _distances(self, target, check):
        check()
        cached = self.tables.get(target)
        if cached is not None:
            return cached
        if len(self.tables) >= self.table_limit:
            raise RuntimeError("ANALYTIC_BINARY_WINDOW_TARGET_BUDGET")
        seed = sum(1 << position for position, symbol in enumerate(target) if symbol == self.symbols[1])
        packed = {seed: 0}
        order = [seed]
        for state in order:
            check()
            depth = packed[state] + 1
            for mask in self.swap_masks:
                # Equal positions are labeled loops, which affect the word
                # iterator but cannot decrease a shortest distance.
                occupied = state & mask
                if occupied and occupied != mask:
                    child = state ^ mask
                    if child not in packed:
                        packed[child] = depth
                        order.append(child)
        if len(packed) != self.domain:
            raise RuntimeError("ANALYTIC_BINARY_WINDOW_DOMAIN_MISMATCH")
        distances = {}
        for state, depth in packed.items():
            check()
            key = tuple(self.symbols[(state >> position) & 1] for position in range(len(self.seed)))
            distances[key] = depth
        self.tables[target] = distances
        return distances

    def start_distances(self, check):
        return self._distances(self.seed, check)

    def target_distances(self, target, check):
        # Every swap is its own inverse. On a connected graph with at least
        # three positions two equal symbols can occupy the same edge, giving
        # a loop somewhere in the orbit. A two-position orbit alternates.
        return self._distances(target, check), 1 if len(self.seed) > 2 else 2


@dataclass(frozen=True)
class _TernaryTranspositionDistances:
    reference: tuple
    symbol_indices: dict
    check: Callable[[], None]

    def get(self, state):
        self.check()
        if len(state) != len(self.reference):
            return None
        outgoing = [0] * 9
        for actual, wanted in zip(state, self.reference):
            source = self.symbol_indices.get(actual)
            if source is None:
                return None
            outgoing[3 * source + wanted] += 1
        # A balanced three-symbol mismatch graph consists of reciprocal
        # pairs and directed triangles. Any matching of identical tokens
        # splits into such cycles, since a repeated symbol can split a walk.
        # Maximizing the number of cycles uses every available pair.
        net_triangle = outgoing[1] - outgoing[3]
        if net_triangle != outgoing[5] - outgoing[7] or net_triangle != outgoing[6] - outgoing[2]:
            return None
        pairs = min(outgoing[1], outgoing[3]) + min(outgoing[2], outgoing[6]) + min(outgoing[5], outgoing[7])
        return pairs + 2 * abs(net_triangle)

    def __getitem__(self, state):
        distance = self.get(state)
        if distance is None:
            raise RuntimeError("ANALYTIC_PRODUCT_REVERSE_DOMAIN_MISMATCH")
        return distance


def _ternary_transposition_tables(multiplicities, depth=None):
    """Unoriented counts of opposite pairs (01, 02, 12) and triangles."""
    limit = min(multiplicities)
    if depth is not None:
        limit = min(limit, depth // 2)
    for triangles in range(limit + 1):
        first, second, third = (count - triangles for count in multiplicities)
        for pair01 in range(min(first, second) + 1):
            for pair02 in range(min(first - pair01, third) + 1):
                maximum12 = min(second - pair01, third - pair02)
                if depth is None:
                    for pair12 in range(maximum12 + 1):
                        yield pair01, pair02, pair12, triangles
                else:
                    pair12 = depth - pair01 - pair02 - 2 * triangles
                    if 0 <= pair12 <= maximum12:
                        yield pair01, pair02, pair12, triangles


def _ternary_transposition_rows(pair01, pair02, pair12, forward, backward):
    return (
        (pair01 + forward, pair02 + backward),
        (pair01 + backward, pair12 + forward),
        (pair02 + forward, pair12 + backward),
    )


@dataclass(frozen=True)
class _TernaryCompleteTranspositionFactor:
    positions: tuple
    seed: tuple
    symbols: tuple
    groups: tuple
    labels: dict
    sizes: tuple = ()

    @classmethod
    def from_labels(cls, positions, seed, labels):
        groups = {}
        for position, symbol in enumerate(seed):
            groups.setdefault(symbol, []).append(position)
        return cls(positions, seed, tuple(groups), tuple(map(tuple, groups.values())), labels)

    def count_layers(self, work, check):
        multiplicities = tuple(map(len, self.groups))
        sizes = [0] * len(self.seed)
        for pair01, pair02, pair12, triangles in _ternary_transposition_tables(multiplicities):
            if check is not None:
                check()
            if work <= 0:
                return None, work
            work -= 1
            rows = _ternary_transposition_rows(pair01, pair02, pair12, triangles, 0)
            ways = prod(comb(count, first) * comb(count - first, second)
                        for count, (first, second) in zip(multiplicities, rows))
            # Reversing all triangle arcs preserves the diagonal and
            # permutes the off-diagonal entries of the multinomial.
            depth = pair01 + pair02 + pair12 + 2 * triangles
            sizes[depth] += ways * (2 if triangles else 1)
        while not sizes[-1]:
            sizes.pop()
        return replace(self, sizes=tuple(sizes)), work

    def layer_sizes(self):
        return self.sizes

    def iter_layer_states(self, depth):
        if not 0 <= depth < len(self.sizes):
            return
        state = list(self.seed)

        def place_rows(rows, color):
            if color == 3:
                yield tuple(state)
                return
            positions = self.groups[color]
            first_color, second_color = (value for slot, value in enumerate(self.symbols) if slot != color)
            first_count, second_count = rows[color]
            for first in combinations(positions, first_count):
                remaining = tuple(position for position in positions if position not in first)
                for position in first:
                    state[position] = first_color
                for second in combinations(remaining, second_count):
                    for position in second:
                        state[position] = second_color
                    yield from place_rows(rows, color + 1)
                    for position in second:
                        state[position] = self.symbols[color]
                for position in first:
                    state[position] = self.symbols[color]

        multiplicities = tuple(map(len, self.groups))
        for pair01, pair02, pair12, triangles in _ternary_transposition_tables(multiplicities, depth):
            yield from place_rows(_ternary_transposition_rows(pair01, pair02, pair12, triangles, 0), 0)
            if triangles:
                yield from place_rows(_ternary_transposition_rows(pair01, pair02, pair12, 0, triangles), 0)

    def start_distances(self, check):
        return self.target_distances(self.seed, check)[0]

    def target_distances(self, target, check):
        symbol_indices = {symbol: color for color, symbol in enumerate(self.symbols)}
        reference = tuple(symbol_indices[symbol] for symbol in target)
        # A ternary factor has a repeated symbol and every swap is allowed.
        return _TernaryTranspositionDistances(reference, symbol_indices, check), 1

    def shortest_word(self, target, _lookup, check):
        mismatches = {(left, right): [] for left in self.symbols for right in self.symbols if left != right}
        for position, (actual, wanted) in enumerate(zip(self.seed, target)):
            if actual != wanted:
                mismatches[actual, wanted].append(position)
        for left, right in combinations(self.symbols, 2):
            forward, backward = mismatches[left, right], mismatches[right, left]
            while forward and backward:
                check()
                a, b = forward.pop(), backward.pop()
                yield self.labels[min(a, b), max(a, b)]
        first, second, third = self.symbols
        if mismatches[first, third]:
            second, third = third, second
        cycle = (mismatches[first, second], mismatches[second, third], mismatches[third, first])
        for a, b, c in zip(*cycle, strict=True):
            check()
            yield self.labels[min(a, b), max(a, b)]
            yield self.labels[min(b, c), max(b, c)]


@dataclass(frozen=True)
class _CompleteTranspositionFactor:
    positions: tuple
    seed: tuple
    sizes: tuple
    labels: dict

    @classmethod
    def compile(cls, positions, seed, moves, check):
        width = len(positions)
        distinct = len(set(seed))
        if width < 3 or len(moves) != comb(width, 2) or distinct not in (2, 3, width):
            return None
        labels = {}
        for move, label in moves:
            if check is not None:
                check()
            changed = tuple(index for index, source in enumerate(move) if index != source)
            if len(changed) != 2:
                return None
            labels[changed] = label
        if len(labels) != len(moves):
            return None
        if distinct == 2:
            return _BinaryCompleteTranspositionFactor.from_labels(positions, seed, labels)
        if distinct == 3 and distinct != width:
            return _TernaryCompleteTranspositionFactor.from_labels(positions, seed, labels)
        sizes = [1]
        progress = ProofProgress(check)
        for previous_width in range(1, width):
            sizes.append(0)
            for depth in range(previous_width, 0, -1):
                sizes[depth] += previous_width * sizes[depth - 1]
            progress.advance(previous_width, comb(width, 2)-comb(previous_width+1, 2))
        return cls(positions, seed, tuple(sizes), labels)

    def layer_sizes(self):
        return self.sizes

    def iter_layer_states(self, depth):
        width = len(self.seed)
        relative = list(range(width))

        def insert(position, remaining):
            if position == width:
                yield tuple(self.seed[source] for source in relative)
                return
            if remaining < width - position:
                # A new singleton cycle preserves distance.
                yield insert(position + 1, remaining)
            if remaining:
                # Inserting into one existing cycle increases distance by one.
                for predecessor in range(position):
                    following = relative[predecessor]
                    relative[predecessor] = position
                    relative[position] = following
                    yield insert(position + 1, remaining - 1)
                    relative[predecessor] = following
                relative[position] = position

        if 0 <= depth < width:
            yield from _rows(insert(1, depth))

    def start_distances(self, check):
        return self.target_distances(self.seed, check)[0]

    def target_distances(self, target, check):
        return _CompleteTranspositionDistances({value: index for index, value in enumerate(target)}, check), 2

    def shortest_word(self, target, _lookup, check):
        values = list(self.seed)
        positions = {value: index for index, value in enumerate(values)}
        for left, wanted in enumerate(target):
            check()
            if values[left] == wanted:
                continue
            right = positions[wanted]
            positions[values[left]] = right
            positions[wanted] = left
            values[left], values[right] = values[right], values[left]
            yield self.labels[left, right]


@dataclass
class _CyclicCompileBudget:
    states: int
    coefficients: int


@dataclass(frozen=True)
class _CyclicPermutationDistances:
    layers: "CyclicTranslationLayers"
    target: tuple | None
    check: Callable[[], None]

    def get(self, state):
        self.check()
        phases = self.layers._coefficients(state)
        if phases is None:
            return None
        factors = self.layers.factors
        if self.target is None:
            return sum(factor.distances[phase] for factor, phase in zip(factors, phases))
        return sum(
            factor.distances[(target - phase) % len(factor.distances)]
            for factor, phase, target in zip(factors, phases, self.target)
        )

    def __getitem__(self, state):
        distance = self.get(state)
        if distance is None:
            raise RuntimeError("ANALYTIC_PRODUCT_REVERSE_DOMAIN_MISMATCH")
        return distance


@dataclass(frozen=True)
class _CyclicPermutationFactor:
    positions: tuple
    seed: tuple
    layers: "CyclicTranslationLayers"
    labels: tuple
    loops: frozenset

    @classmethod
    def compile(cls, positions, seed, moves, budget, check):
        from .graph_definition import GraphDefinition

        graph = GraphDefinition.permutation([list(move) for move, _ in moves], list(seed))
        layers = CyclicTranslationLayers.compile(graph, check=check, _budget=budget)
        if layers is None:
            return None
        loops = frozenset(move for (move, _), action in zip(moves, layers.moves_by_label) if action is None)
        return cls(positions, seed, layers, tuple(label for _, label in moves), loops)

    def layer_sizes(self):
        return self.layers.layer_sizes()

    def iter_layer_states(self, depth):
        return self.layers.iter_layer_states(depth)

    def start_distances(self, check):
        return _CyclicPermutationDistances(self.layers, None, check)

    def target_distances(self, target, check):
        check()
        phases = self.layers._coefficients(target)
        if phases is None:
            raise RuntimeError("ANALYTIC_PRODUCT_REVERSE_DOMAIN_MISMATCH")
        period = 1 if self.loops else gcd(*(factor.period for factor in self.layers.factors))
        return _CyclicPermutationDistances(self.layers, tuple(phases), check), period

    def shortest_word(self, state, _lookup, check):
        check()
        phases = self.layers._coefficients(state)
        if phases is None:
            raise RuntimeError("ANALYTIC_PRODUCT_PREDECESSOR_MISMATCH")
        for label in self.layers._shortest_word(phases, check):
            yield self.labels[label]


@dataclass(frozen=True)
class _EnumeratedTranslationFactor:
    positions: tuple
    seed: tuple
    modulus: int
    layers: tuple
    distances: dict
    parents: dict
    period: int

    @classmethod
    def compile(cls, positions, seed, modulus, moves, state_limit, check, *, known_count=None, keep_paths=True):
        if state_limit < 1:
            return None
        # Repeating one shift already reaches its exact additive order.
        minimum = max(modulus // gcd(modulus, *shift) for shift, _ in moves)
        if known_count is not None:
            if type(known_count) is not int or known_count < minimum:
                raise ValueError("TRANSLATION_FACTOR_CERTIFIED_COUNT")
            minimum=known_count
        if minimum > state_limit:
            return None
        table = LocalTable(check, total=minimum)
        minimum_bytes=minimum*table.storage.tuple_bytes(len(seed))
        if known_count is not None and keep_paths:
            minimum_bytes+=(minimum-1)*table.storage.tuple_bytes(2)
        table.storage.fits(minimum_bytes)
        distances, parents, layers = {seed: 0}, {}, [(seed,)]
        period = 0
        while True:
            depth = len(layers)
            following = []
            for state in layers[-1]:
                if check is not None:
                    check()
                for shift, label in moves:
                    child = _add_modular_shift(state, shift, modulus)
                    if child not in distances:
                        if len(distances) == state_limit:
                            if known_count==state_limit:
                                raise RuntimeError("TRANSLATION_FACTOR_CERTIFIED_COUNT")
                            return None
                        distances[child] = depth
                        if keep_paths:
                            parents[child] = state, label
                            table.add(child, parents[child])
                        else:table.add(child)
                        following.append(child)
                    elif keep_paths and period != 1:
                        period = gcd(period, depth - distances[child])
            table.advance(distances, len(layers[-1]))
            if not following:
                if known_count is not None and len(distances)!=known_count:
                    raise RuntimeError("TRANSLATION_FACTOR_CERTIFIED_COUNT")
                return cls(positions, seed, modulus, tuple(layers), distances, parents, period)
            layers.append(tuple(following))

    def layer_sizes(self):
        return tuple(map(len, self.layers))

    def iter_layer_states(self, depth):
        return iter(self.layers[depth])

    def start_distances(self, _check):
        return self.distances

    def target_distances(self, target, check):
        # Translating a labeled word by target - state gives a bijection
        # between walks from state to target and walks from seed to the delta.
        shifted_target = tuple(seed + value for seed, value in zip(self.seed, target))
        table = {}
        for state in self.distances:
            check()
            delta = tuple((value - phase) % self.modulus for value, phase in zip(shifted_target, state))
            table[state] = self.distances[delta]
        return table, self.period

    def shortest_word(self, state, _lookup, check):
        reversed_word = []
        while state != self.seed:
            check()
            state, label = self.parents[state]
            reversed_word.append(label)
        yield from reversed(reversed_word)


def _add_modular_shift(state, shift, modulus):
    return tuple((phase + delta) % modulus for phase, delta in zip(state, shift))


def _apply_matrix_block(state, move, modulus):
    result = list(state)
    for destination, constant, terms in move:
        result[destination] = wrap_i64(constant + sum(weight * state[source] for source, weight in terms)) % modulus
    return tuple(result)


def _project_matrix_block(updates, local_rows, fixed, start, cols):
    return tuple((
        local_rows[row] * cols + col,
        sum(weight * start[source * cols + col] for source, weight in terms if source in fixed),
        tuple((local_rows[source] * cols + col, weight)
              for source, weight in terms if source not in fixed),
    ) for row, terms in updates for col in range(cols))


def _matrix_block_box_shifts(moves, width, modulus, check):
    from .graph_definition import I64_MAX, I64_MIN

    first_label, identities = {}, set()
    wrap_preserves_residue = (1 << 64) % modulus == 0
    for move, label in moves.items():
        check()
        shift = [0] * width
        for destination, constant, terms in move:
            if terms != ((destination, 1),):
                return None
            # The live coordinate is always canonical. Outside this signed
            # interval, wrap can only be ignored when it preserves residues.
            if not wrap_preserves_residue and not (I64_MIN <= constant <= I64_MAX - (modulus - 1)):
                return None
            shift[destination] = constant % modulus
        if any(shift):
            first_label.setdefault(tuple(shift), label)
        else:
            identities.add(move)
    strides = tuple(gcd(modulus, *deltas) for deltas in zip(*first_label))
    if len(strides) != width or any(stride == modulus for stride in strides):
        return None
    return strides, tuple(first_label.items()), identities


@dataclass(frozen=True)
class _EnumeratedMatrixBlock:
    positions: tuple
    seed: tuple
    layers: tuple
    distances: dict
    parents: dict
    incoming: dict

    @classmethod
    def compile(cls, positions, seed, modulus, moves, limit, check):
        if limit < 1:
            return None
        table = LocalTable(check)
        parents, incoming = {}, {}
        layers, distances = [(seed,)], {seed: 0}
        while True:
            following = []
            for state in layers[-1]:
                check()
                for move, label in moves.items():
                    child = _apply_matrix_block(state, move, modulus)
                    if child not in distances:
                        if len(distances) == limit:
                            return None
                        distances[child] = len(layers)
                        parents[child] = state, label
                        table.add(child, parents[child])
                        following.append(child)
                    if child not in incoming:
                        incoming[child] = set()
                        table.add(incoming[child])
                    sources = incoming[child]
                    size = getsizeof(sources)
                    sources.add(state)
                    table.storage.retain(getsizeof(sources)-size)
            table.advance(distances, len(layers[-1]))
            if not following:
                return cls(positions, seed, tuple(layers), distances, parents, incoming)
            layers.append(tuple(following))

    def layer_sizes(self):
        return tuple(map(len, self.layers))

    def iter_layer_states(self, depth):
        return iter(self.layers[depth])

    def start_distances(self, _check):
        return self.distances

    def target_distances(self, target, check):
        pending = deque([target])
        ancestors = {target: 0}
        while pending:
            check()
            state = pending.popleft()
            for parent in self.incoming.get(state, ()):
                if parent not in ancestors:
                    ancestors[parent] = ancestors[state] + 1
                    pending.append(parent)
        # A singular action can have transient states. Use only the suffix
        # distance bound and impose no extra walk-length congruence.
        return ancestors, 1

    def shortest_word(self, state, _lookup, check):
        word = []
        while state != self.seed:
            check()
            state, label = self.parents[state]
            word.append(label)
        yield from reversed(word)


@dataclass(frozen=True)
class _SynchronousMatrixDistances:
    boundaries: tuple
    lookups: tuple

    def get(self, state):
        distance = 0
        for first, last, lookup in zip(self.boundaries, self.boundaries[1:], self.lookups):
            local = lookup.get(state[first:last])
            if local is None:
                return None
            distance = max(distance, local)
        return distance

    def __getitem__(self, state):
        distance = self.get(state)
        if distance is None:
            raise KeyError(state)
        return distance


@dataclass(frozen=True)
class _SynchronousMatrixBlock:
    positions: tuple
    seed: tuple
    factors: tuple
    boundaries: tuple
    labels: dict
    sizes: tuple

    def layer_sizes(self):
        return self.sizes

    def iter_layer_states(self, depth):
        # Partition the layer by the first factor attaining its maximum depth.
        for index, anchor in enumerate(self.factors):
            if depth >= len(anchor.layers):
                continue
            choices = [
                factor.layers[depth] if i == index
                else chain.from_iterable(factor.layers[:depth + (i > index)])
                for i, factor in enumerate(self.factors)
            ]
            for states in product(*choices):
                yield tuple(chain.from_iterable(states))

    def start_distances(self, check):
        return _SynchronousMatrixDistances(
            self.boundaries, tuple(factor.start_distances(check) for factor in self.factors),
        )

    def target_distances(self, target, check):
        lookups = tuple(
            factor.target_distances(target[first:last], check)[0]
            for first, last, factor in zip(self.boundaries, self.boundaries[1:], self.factors)
        )
        return _SynchronousMatrixDistances(self.boundaries, lookups), 1

    def shortest_word(self, state, lookup, check):
        words = (
            factor.shortest_word(state[first:last], local, check)
            for first, last, factor, local in
            zip(self.boundaries, self.boundaries[1:], self.factors, lookup.lookups)
        )
        for joint_move in zip_longest(*words, fillvalue=()):
            check()
            yield self.labels[joint_move]


@dataclass(frozen=True)
class _ModularDistances:
    origin: tuple
    modulus: int
    strides: tuple
    measure: Callable
    reverse: bool = False

    def phases(self, state):
        if len(state) != len(self.origin) or any(not 0 <= value < self.modulus for value in state):
            return None
        sign = -1 if self.reverse else 1
        phases = tuple(divmod((sign * (value - origin)) % self.modulus, stride)
                       for value, origin, stride in zip(state, self.origin, self.strides))
        if any(remainder for _, remainder in phases):
            return None
        return tuple(phase for phase, _ in phases)

    def get(self, state):
        phases = self.phases(state)
        return None if phases is None else self.measure(phases)

    def __getitem__(self, state):
        distance = self.get(state)
        if distance is None:
            raise RuntimeError("ANALYTIC_PRODUCT_REVERSE_DOMAIN_MISMATCH")
        return distance


@dataclass(frozen=True)
class _ModularBoxTranslationFactor:
    """Every combination of independent cyclic steps is a generator."""

    positions: tuple
    seed: tuple
    modulus: int
    strides: tuple
    periods: tuple
    labels: dict
    sizes: tuple
    axes: tuple

    @classmethod
    def compile(cls, positions, seed, modulus, strides, moves, layer_limit, state_limit, check):
        periods = tuple(modulus // stride for stride in strides)
        labels, steps = {}, [{0} for _ in positions]
        for shift, label in moves:
            if check is not None:
                check()
            vector = tuple(delta // stride for delta, stride in zip(shift, strides))
            labels[vector] = label
            for values, value in zip(steps, vector):
                values.add(value)
        # Every vector belongs to the product of its projections. Filling
        # its cardinality (except the optional identity) certifies equality.
        identity = (0,) * len(positions)
        if identity in labels or len(labels) + 1 != prod(map(len, steps)):
            return None
        axes, local_states = (), 0
        if all(values == {0, 1} for values in steps):
            # Forward unit cycles admit a formula without even local tables.
            layer_count = max(periods)
        else:
            local_states = sum(periods)
            if local_states > state_limit:
                return None
            # The gcd stride leaves steps that generate their entire cycle.
            axes = tuple(_CyclicFactor.compile(period, {step: step for step in sorted(values - {0})}, check)
                         for period, values in zip(periods, steps))
            layer_count = max(len(axis.layers) for axis in axes)
        if layer_count > layer_limit:
            return None

        # Projecting any word onto one axis gives a lower bound. Its local
        # shortest words can be advanced together, with zeros after each ends.
        storage = ProofStorage(check)
        storage.fits(storage.tuple_bytes(layer_count))
        progress = ProofProgress(check)
        sizes, previous = [], 0
        local_ball_sizes = [0] * len(axes)
        for depth in range(layer_count):
            if check is not None:
                check()
            if axes:
                for index, axis in enumerate(axes):
                    if depth < len(axis.layers):
                        local_ball_sizes[index] += len(axis.layers[depth])
                ball = prod(local_ball_sizes)
            else:
                ball = prod(min(period, depth + 1) for period in periods)
            sizes.append(ball - previous)
            previous = ball
            progress.advance(1, layer_count-depth-1)
        return cls(positions, seed, modulus, strides, periods, labels, tuple(sizes), axes), local_states, 0

    def layer_sizes(self):
        return self.sizes

    def _layer_phases(self, axis, depth, *, exact):
        if self.axes:
            layers = self.axes[axis].layers
            if exact:
                yield from layers[depth]
            else:
                for level in range(min(len(layers), depth + 1)):
                    yield from layers[level]
        elif exact:
            yield depth
        else:
            yield from range(min(self.periods[axis], depth + 1))

    def iter_layer_states(self, depth):
        state = list(self.seed)

        def visit(axis, first_maximum):
            if axis == len(state):
                yield tuple(state)
                return
            local_depth = depth - (axis < first_maximum)
            for phase in self._layer_phases(axis, local_depth, exact=axis == first_maximum):
                state[axis] = (self.seed[axis] + phase * self.strides[axis]) % self.modulus
                yield visit(axis + 1, first_maximum)

        # Split the shell into boxes by the first axis attaining depth.
        phase_layer_counts = tuple(len(axis.layers) for axis in self.axes) if self.axes else self.periods
        for axis, layer_count in enumerate(phase_layer_counts):
            if depth < layer_count:
                yield from _rows(visit(0, axis))

    def phase_distance(self, phases):
        if not self.axes:
            return max(phases)
        return max(axis.distances[phase] for axis, phase in zip(self.axes, phases))

    def start_distances(self, _check):
        return _ModularDistances(self.seed, self.modulus, self.strides, self.phase_distance)

    def target_distances(self, target, _check):
        # Two single-axis moves and their joint move give equal endpoints
        # with lengths differing by one. A singleton keeps its own period.
        period = 1
        if len(self.periods) == 1:
            period = self.axes[0].period if self.axes else self.periods[0]
        return _ModularDistances(target, self.modulus, self.strides, self.phase_distance, reverse=True), period

    def shortest_word(self, state, lookup, check):
        phases = lookup.phases(state)
        if not self.axes:
            for depth in range(max(phases)):
                check()
                yield self.labels[tuple(int(phase > depth) for phase in phases)]
            return
        words = []
        for axis, phase in zip(self.axes, phases):
            backward = []
            while phase:
                check()
                phase, step = axis.parents[phase]
                backward.append(step)
            words.append(reversed(backward))
        for vector in zip_longest(*words, fillvalue=0):
            check()
            yield self.labels[vector]


def _best_synchronized_shift(counts, options):
    return min((cost + sum(n * residual for n, residual in zip(counts, offsets)), shift)
               for shift, cost, offsets in options)


def _common_cyclic_shift(phases, periods):
    """Lift a move to one residue modulo lcm(periods), if consistent."""
    shift, combined_period = 0, 1
    for phase, period in zip(phases, periods):
        overlap = gcd(combined_period, period)
        quotient, remainder = divmod(phase - shift, overlap)
        if remainder:
            return None
        reduced_period = period // overlap
        if reduced_period > 1:
            inverse = pow(combined_period // overlap, -1, reduced_period)
            shift += combined_period * (quotient * inverse % reduced_period)
            combined_period *= reduced_period
    return shift


def _phase_histograms(width, period, check):
    factorials = tuple(factorial(n) for n in range(width + 1))
    end = width + period - 1
    for bars in combinations(range(end), period - 1):
        if check is not None:
            check()
        counts = tuple(right - left - 1 for left, right in zip((-1, *bars), (*bars, end)))
        yield counts, factorials[width] // prod(factorials[count] for count in counts)


@dataclass(frozen=True)
class _SynchronizedTranslationFactor:
    """One-step coordinate moves plus shifts by a common cyclic parameter."""

    positions: tuple
    seed: tuple
    modulus: int
    strides: tuple
    phase_ranges: tuple[range, ...]
    phase_count: int
    unit_labels: tuple
    shared: "_CyclicFactor"
    options: tuple
    histograms: tuple
    sizes: tuple

    @classmethod
    def compile(cls, positions, seed, modulus, strides, moves, state_limit,
                coefficient_limit, layer_cost, check):
        width = len(positions)
        periods = tuple(modulus // stride for stride in strides)
        common_period = lcm(*periods)
        if width < 2 or common_period > state_limit:
            return None
        labels, shared = {}, {}
        for shift, label in moves:
            if check is not None:
                check()
            vector = tuple(delta // stride for delta, stride in zip(shift, strides))
            active = [i for i, step in enumerate(vector) if step]
            if len(active) == 1 and vector[active[0]] == 1:
                labels[active[0]] = label
            else:
                parameter = _common_cyclic_shift(vector, periods)
                if parameter is None:
                    return None
                shared[parameter] = label
        if len(labels) != width or not shared:
            return None

        # Shared shifts commute with local steps. For a net shared shift k,
        # each phase needs (phase - k) modulo its own period local steps.
        # The shortest word uses the best attainable k. Its cost depends
        # only on the phase counts among coordinates of each period.
        by_period = Counter(periods)
        phase_count = sum(by_period)
        phase_options = common_period // gcd(common_period, *shared)
        histogram_count = prod(comb(count + period - 1, count) for period, count in by_period.items())
        coefficient_work = histogram_count * phase_count * (1 + phase_options)
        if coefficient_work > coefficient_limit:
            return None
        # One tuple of phase counts per histogram and one distance vector
        # per attainable shift. Their lengths follow from the period groups.
        storage = ProofStorage(check)
        storage.fits((histogram_count+phase_options)*storage.tuple_bytes(phase_count))
        cycle = _CyclicFactor.compile(common_period, shared, check)
        options = tuple(
            (shift, cost, tuple((phase - shift) % period for period in by_period for phase in range(period)))
            for shift, cost in enumerate(cycle.distances) if cost >= 0
        )

        histograms, sizes = {}, Counter()
        per_period = (_phase_histograms(count, period, check) for period, count in by_period.items())
        progress = ProofProgress(check)
        for i, local_histograms in enumerate(product(*per_period), 1):
            if check is not None:
                check()
            counts = tuple(count for local_counts, _ in local_histograms for count in local_counts)
            depth, _ = _best_synchronized_shift(counts, options)
            histograms.setdefault(depth, []).append(counts)
            sizes[depth] += prod(multiplicity for _, multiplicity in local_histograms)
            progress.advance(1, histogram_count-i)
        layer_count = max(sizes) + 1
        if coefficient_work + layer_count * layer_cost > coefficient_limit:
            return None
        histograms = tuple(tuple(histograms.get(depth, ())) for depth in range(layer_count))
        sizes = tuple(sizes[depth] for depth in range(layer_count))
        phase_ranges = {}
        offset = 0
        for period in by_period:
            phase_ranges[period] = range(offset, offset + period)
            offset += period
        factor = cls(positions, seed, modulus, strides, tuple(phase_ranges[period] for period in periods),
                     phase_count, tuple(labels[i] for i in range(width)), cycle, options, histograms, sizes)
        return factor, common_period, coefficient_work

    def layer_sizes(self):
        return self.sizes

    def iter_layer_states(self, depth):
        state = list(self.seed)

        def visit(axis, counts):
            if axis == len(state):
                yield tuple(state)
                return
            phase_range = self.phase_ranges[axis]
            for index in phase_range:
                if counts[index]:
                    counts[index] -= 1
                    phase = index - phase_range.start
                    state[axis] = (self.seed[axis] + self.strides[axis] * phase) % self.modulus
                    yield visit(axis + 1, counts)
                    counts[index] += 1

        for counts in self.histograms[depth]:
            yield from _rows(visit(0, list(counts)))

    def best_shift(self, phases):
        counts = [0] * self.phase_count
        for phase, phase_range in zip(phases, self.phase_ranges):
            counts[phase_range.start + phase] += 1
        return _best_synchronized_shift(counts, self.options)

    def phase_distance(self, phases):
        return self.best_shift(phases)[0]

    def start_distances(self, _check):
        return _ModularDistances(self.seed, self.modulus, self.strides, self.phase_distance)

    def target_distances(self, target, _check):
        return _ModularDistances(target, self.modulus, self.strides, self.phase_distance, reverse=True), 1

    def shortest_word(self, state, lookup, check):
        phases = lookup.phases(state)
        _, shift = self.best_shift(phases)
        backward = []
        current = shift
        while current:
            check()
            current, label = self.shared.parents[current]
            backward.append(label)
        yield from reversed(backward)
        for phase, label, phase_range in zip(phases, self.unit_labels, self.phase_ranges):
            for _ in range((phase - shift) % len(phase_range)):
                check()
                yield label


@dataclass(frozen=True)
class _IndependentProductPaths:
    backend = "analytic_independent_permutation"
    start: tuple
    components: tuple[
        _EnumeratedPermutationFactor | _AnalyticPermutationFactor | _CompleteTranspositionFactor
        | _BinaryCompleteTranspositionFactor | _TernaryCompleteTranspositionFactor
        | _BinaryTreeTranspositionFactor | _CyclicPermutationFactor
        | _BinaryBipartiteFactor | _BinaryTransportFactor | _BinaryTranspositionWindowFactor
        | _EnumeratedTranslationFactor | _ModularBoxTranslationFactor | _SynchronizedTranslationFactor
        | _EnumeratedMatrixBlock | _SynchronousMatrixBlock, ...
    ]
    moves_by_label: tuple

    def nearest(self, targets, check):
        depths = self._depths(check)
        best = min(self._path_targets(targets, depths, check), key=lambda item: item[:2], default=None)
        if best is None:
            return None
        distance, index, target, local_targets = best
        return distance, index, target, self._shortest_word(local_targets, depths, check)

    def _depths(self, check):
        return tuple(factor.start_distances(check) for factor in self.components)

    def _path_targets(self, targets, depths, check):
        active = {position for factor in self.components for position in factor.positions}
        fixed = tuple((i, value) for i, value in enumerate(self.start) if i not in active)
        for index, target in targets:
            check()
            if any(target[i] != value for i, value in fixed):
                continue
            local_targets = tuple(
                tuple(target[position] for position in factor.positions) for factor in self.components
            )
            local_depths = tuple(lookup.get(state) for lookup, state in zip(depths, local_targets))
            if None not in local_depths:
                yield sum(local_depths), index, target, local_targets

    def path_targets(self, targets, check):
        return self._path_targets(targets, self._depths(check), check)

    def window_start(self):
        return tuple(factor.seed for factor in self.components)

    def window_step(self, state, move):
        return tuple(state[index] for index in move)

    def window_reverse_distances(self, component, target, check):
        return self.components[component].target_distances(target, check)

    def _shortest_word(self, states, depths, check):
        for factor, state, lookup in zip(self.components, states, depths):
            check()
            yield from factor.shortest_word(state, lookup, check)


class _BinaryTransportPaths(_IndependentProductPaths):
    backend = "analytic_binary_transposition_transport"


class _BinaryTranspositionWindowPaths(_IndependentProductPaths):
    backend = "analytic_binary_transposition_window"


def _binary_window_edges(projected, start, check):
    by_component = {}
    for positions, labels_by_move, coupled in projected:
        if not labels_by_move:
            continue
        # Projected noncoupled orbits are connected under their generating swaps.
        if coupled or len({start[position] for position in positions}) != 2:
            return {}
        edges = _transposition_labels(((move, labels[0]) for move, labels in labels_by_move.items()), check)
        if not edges:
            return {}
        by_component[positions] = edges
    return by_component


@dataclass(frozen=True)
class _IndependentProductLayers(_IndependentProductPaths):
    sizes: tuple
    domain: int

    def layer_sizes(self):
        return self.sizes

    def iter_layer_states(self, depth):
        if not 0 <= depth < len(self.sizes):
            return
        state = list(self.start)
        component_depths = tuple(len(factor.layer_sizes()) - 1 for factor in self.components)
        suffix_depth = [0] * (len(self.components) + 1)
        for i in range(len(self.components) - 1, -1, -1):
            suffix_depth[i] = suffix_depth[i + 1] + component_depths[i]

        def visit(index, remaining):
            if index == len(self.components):
                yield tuple(state)
                return
            factor = self.components[index]
            lower = max(0, remaining - suffix_depth[index + 1])
            upper = min(remaining, component_depths[index])
            for local_depth in range(lower, upper + 1):
                for local_state in factor.iter_layer_states(local_depth):
                    for position, value in zip(factor.positions, local_state):
                        state[position] = value
                    yield visit(index + 1, remaining - local_depth)

        yield from _rows(visit(0, depth))


def _exchange_projection_bound(margins, capacities, check=None):
    """Lower bound on nonnegative integer tables with these margins.

    Merge rows into two bins. Every binary allocation across columns
    lifts: distribute each bin's column totals among its original rows
    greedily, since there are no forbidden cells. Truncate capacities
    to twice the smaller bin and put all surplus in the larger one.
    The central coefficient of prod(1 + ... + x**cap) is maximal
    (convolution of symmetric unimodal sequences), hence at least
    the average. No table enumeration or probability model is needed.
    """
    bins = [0, 0]
    for size in sorted(margins, reverse=True):
        if check:
            check()
        bins[0 if bins[0] <= bins[1] else 1] += size
    degree = remaining = 2 * min(bins)
    choices = 1
    # Equalize retained capacities subject to their original bounds.
    # Moving one unit from b to a increases (a+1)(b+1) if b > a+1.
    for count, cap in zip(range(len(capacities), 0, -1), sorted(capacities)):
        if check:
            check()
        used = min(cap, remaining // count)
        choices *= used + 1
        remaining -= used
    return (choices + degree) // (degree + 1)


@dataclass(frozen=True)
class _ExchangeClasses:
    """Root stabilizer quotient for connected swaps with optional directed moves.

    Equal open (respectively closed) neighborhoods give independent
    (respectively clique) twins. Permuting each equal-seed twin class
    fixes the root and conjugates the set of swaps to itself. Thus all
    lifts have equal distance. Between classes an edge implies a complete
    bipartite cut, so one representative per symbol pair suffices.
    Extra permutations must be closed under conjugation by generators
    of each retained class. Only unlabelled distance layers are exposed, never word counts.
    """
    groups: tuple
    layers: tuple
    sizes: tuple

    @classmethod
    def compile(cls, seed, moves, limit, check):
        from .permutation_coordinates import multiset_domain

        neighbors = [set() for _ in seed]
        extra = set()
        for move, _ in moves:
            if check:
                check()
            changed = [i for i, j in enumerate(move) if i != j]
            if not changed:
                continue
            if len(changed) != 2:
                extra.add(move)
                continue
            a, b = changed
            neighbors[a].add(b)
            neighbors[b].add(a)
        # A nontrivial true twin cannot have a false twin: the edge
        # distinguishing the latter would contradict closed equality.
        closed = Counter((seed[i], frozenset(row | {i})) for i, row in enumerate(neighbors))
        parts = {}
        for i, row in enumerate(neighbors):
            key = seed[i], frozenset(row | {i})
            parts.setdefault((True, key) if closed[key] > 1 else (False, seed[i], frozenset(row)), []).append(i)
        if extra:
            # Connectivity of the full action alone would not imply
            # the multinomial domain used below.
            reached, stack = {0}, [0]
            while stack:
                if check:
                    check()
                for j in neighbors[stack.pop()]:
                    if j not in reached:
                        reached.add(j)
                        stack.append(j)
            if len(reached) != len(seed):
                return None

            def preserves(i, j):
                # Test tau * move * tau. Inclusion is equality since
                # conjugation is injective on this finite support.
                for move in extra:
                    if check:
                        check()
                    if move[i] == i and move[j] == j:
                        continue
                    image = [j if x == i else i if x == j else x for x in move]
                    image[i], image[j] = image[j], image[i]
                    if tuple(image) not in extra:
                        return False
                return True

            refined = {}
            for key, part in parts.items():
                # If (i,j) and (j,k) preserve support, so does
                # (i,k) by conjugation. One anchor per subclass suffices.
                anchors = []
                for i in part:
                    anchor = next((a for a in anchors if preserves(a, i)), None)
                    if anchor is None:
                        anchors.append(i)
                        anchor = i
                    refined.setdefault(anchor, []).append(i)
            parts = refined
        groups = tuple(map(tuple, parts.values()))
        if len(groups) == len(seed) or limit < 1:
            return None
        owner = {i: k for k, group in enumerate(groups) for i in group}
        edges = sorted({(owner[i], owner[j]) for i, row in enumerate(neighbors)
                        for j in row if owner[i] < owner[j]})
        # Connected swaps generate the full multiset orbit. No fiber
        # contains more than the size of the acting stabilizer subgroup.
        symbols = tuple(Counter(seed).values())
        widths = tuple(map(len, groups))
        domain = multiset_domain(symbols, check=check)
        # Each orbit is exactly a class-by-symbol contingency table.
        # Transposition of this table preserves its number of solutions.
        # Both orientations therefore give valid independent lower bounds.
        bound = prod(map(factorial, widths))
        minimum = max((domain + bound - 1) // bound,
                      _exchange_projection_bound(symbols, widths, check),
                      _exchange_projection_bound(widths, symbols, check))
        if minimum > limit:
            return None
        table = LocalTable(check, total=minimum)
        table.storage.fits(minimum * table.storage.tuple_bytes(len(seed)))
        seen = {seed}
        layers, sizes = [(seed,)], []
        while True:
            following, count = [], 0

            def discover(child):
                if child not in seen:
                    if len(seen) >= limit:
                        raise ProofUnavailable("EXCHANGE_CLASS_TABLE_FULL")
                    table.add(child)
                    seen.add(child)
                    following.append(child)

            for state in layers[-1]:
                if check:
                    check()
                for move in extra:
                    if check:
                        check()
                    child = [state[i] for i in move]
                    for group in groups:
                        for p, x in zip(group, sorted(child[i] for i in group)):
                            child[p] = x
                    discover(tuple(child))
                reps, ways = [], 1
                for group in groups:
                    reps.append({state[i]: i for i in group})
                    ways *= multiset_domain(Counter(state[i] for i in group).values(), check=check)
                count += ways
                for a, b in edges:
                    if check:
                        check()
                    for x, i in reps[a].items():
                        for y, j in reps[b].items():
                            if x == y:
                                continue
                            if check:
                                check()
                            child = list(state)
                            child[i], child[j] = y, x
                            for k in (a, b):
                                group = groups[k]
                                for position, value in zip(group, sorted(child[p] for p in group)):
                                    child[position] = value
                            discover(tuple(child))
            sizes.append(count)
            table.advance(seen, len(layers[-1]))
            if not following:
                break
            layers.append(tuple(following))
        if sum(sizes) != domain:
            raise RuntimeError("EXCHANGE_CLASS_ORBIT_MISMATCH")
        return cls(groups, tuple(layers), tuple(sizes))

    def layer_sizes(self):
        return self.sizes

    def iter_layer_states(self, depth):
        if not 0 <= depth < len(self.layers):
            return
        for representative in self.layers[depth]:
            state = list(representative)
            # Lexicographic successor on each multiset, carrying into
            # the next class. No factorial list or recursion stack.
            while True:
                yield tuple(state)
                for group in self.groups:
                    values = [state[i] for i in group]
                    i = len(values) - 2
                    while i >= 0 and values[i] >= values[i+1]:
                        i -= 1
                    if i >= 0:
                        j = len(values) - 1
                        while values[j] <= values[i]:
                            j -= 1
                        values[i], values[j] = values[j], values[i]
                    values[i+1:] = reversed(values[i+1:])
                    for p, x in zip(group, values):
                        state[p] = x
                    if i >= 0:
                        break
                else:
                    break


@dataclass(frozen=True)
class _JointPlanes:
    """Encode synchronously permuted positions as joint symbols.

    For every source position j and plane projection p, p(g(j))=g(p(j)).
    Thus every word permutes whole columns. Repeated entries of a smaller
    plane agree on every fibre, so the decoder can use any one preimage.
    """
    plan: object
    decoder: tuple
    alphabet: tuple

    def layer_sizes(self):
        return self.plan.layer_sizes()

    def iter_layer_states(self, depth):
        for row in self.plan.iter_layer_states(depth):
            yield tuple(self.alphabet[row[j]][k] for j, k in self.decoder)

    @classmethod
    def compile(cls, seed, moves, check):
        from .graph_definition import GraphDefinition
        from .permutation_coordinates import position_components
        from .synchronized_coordinates import _cover

        tick = check if check is not None else lambda: None
        actions = [m for m, _ in moves]
        blocks = tuple(position_components(len(seed), actions, check=tick))
        if len(blocks) < 2:
            return None
        # Any two source-sized covers are isomorphisms. Composing
        # with the inverse transports all covers to either source.
        source = max(blocks, key=len)
        base = {i: j for j, i in enumerate(source)}
        # A bijectively labelled source already determines every
        # covered plane. Keep the ordinary synchronized projection
        # and its public coordinate/restore metadata in that case.
        if len({seed[i] for i in source}) == len(source):
            return None
        storage = ProofStorage(check)
        storage.fits(len(source) * storage.tuple_bytes(len(blocks)))
        columns = [[i] for i in source]
        blank = (0,) * len(seed)
        for block in blocks:
            tick()
            if block is source:
                continue
            cover = _cover(source, block, blank, actions, tick)
            if cover is None:
                return None
            for i, j in zip(cover["positions"], cover["sources"]):
                columns[base[j]].append(i)
        decoder = [None] * len(seed)
        codes, tokens = {}, []
        for j, column in enumerate(columns):
            tick()
            for k, i in enumerate(column):
                decoder[i] = j, k
            key = tuple(seed[i] for i in column)
            tokens.append(codes.setdefault(key, len(codes)))
        # A projection of the joint alphabet is injective exactly
        # when it has as many symbols as the joint alphabet itself.
        # Only a source-sized plane can act as a bijective base.
        for block in blocks:
            if len(block) == len(source) and len({seed[i] for i in block}) == len(codes):
                return None
        reduced = GraphDefinition.permutation(
            [[base[m[i]] for i in source] for m in actions], tokens
        )
        for compiler in (TranspositionPathLayers, StarTranspositionLayers, IndependentPermutationLayers):
            tick()
            plan = (compiler.compile(reduced, check=check, traversal=True)
                    if compiler is IndependentPermutationLayers else compiler.compile(reduced, check=check))
            if plan is not None:
                return cls(plan, tuple(decoder), tuple(codes))
        return None


@dataclass(frozen=True)
class _ProjectedCounts:
    """A local layer certificate. It makes no assertion about shortest words."""
    positions: tuple
    plan: object

    def layer_sizes(self):
        return self.plan.layer_sizes()

    def iter_layer_states(self, depth):
        return self.plan.iter_layer_states(depth)


@dataclass(frozen=True)
class _ComposedPermutationLayers:
    """Only expose the layer protocol if a factor cannot decode paths."""
    start: tuple
    components: tuple
    sizes: tuple
    domain: int

    backend = "analytic_independent_permutation"
    layer_sizes = _IndependentProductLayers.layer_sizes
    iter_layer_states = _IndependentProductLayers.iter_layer_states


@dataclass(frozen=True)
class IndependentPermutationLayers(_IndependentProductLayers):
    """Cartesian sums of enumerated and certified local distance layers."""

    @classmethod
    @optional_proof
    def compile(cls, graph, *, check=None, complete_transpositions_only=False, traversal=False):
        return cls._compile(graph, check, complete_transpositions_only,
                            paths_only=False, traversal=traversal)

    @classmethod
    @optional_proof
    def compile_paths(cls, graph, *, check=None, nearest_targets=None, window_targets=None):
        """Nearest streams targets. A window can retain reverse distance tables."""
        return cls._compile(
            graph, check, False, paths_only=True, nearest_targets=nearest_targets, window_targets=window_targets,
        )

    @classmethod
    def _compile(cls, graph, check, complete_transpositions_only, *, paths_only, nearest_targets=None,
                 window_targets=None, traversal=False):
        width = graph.state_elements
        action = graph.action
        if action["kind"] != "permutation":
            return None
        start = tuple(graph.start)
        projected = _independent_permutation_components(start, action["generators"], check)
        if projected is None:
            return None

        remaining_states, remaining_elements, remaining_coefficients = _local_limits(check)
        window_edges = (_binary_window_edges(projected, start, check)
                        if paths_only and window_targets else {})
        components = []
        moves_by_label = [None] * graph.generator_count
        sizes = [1]
        for positions, labels_by_move, coupled in projected:
            if check is not None:
                check()
            if not labels_by_move:
                continue
            moves = tuple((move, labels[0]) for move, labels in labels_by_move.items())
            width = len(positions)
            # Each discovered state must be expanded to prove exhaustion.
            state_limit = min(remaining_states, remaining_elements // width)
            seed = tuple(start[position] for position in positions)
            factor = _CompleteTranspositionFactor.compile(positions, seed, moves, check)
            if isinstance(factor, _TernaryCompleteTranspositionFactor) and not paths_only:
                factor, remaining_coefficients = factor.count_layers(remaining_coefficients, check)
            if factor is None and not complete_transpositions_only and not coupled:
                factor = _BinaryTreeTranspositionFactor.compile(positions, seed, moves, check)
                if factor is not None and not paths_only:
                    factor, remaining_coefficients = _BinaryTreeTranspositionLayers.from_tree(
                        factor, remaining_coefficients, check,
                    )
                if factor is None:
                    factor = _BinaryBipartiteFactor.compile(positions, seed, moves, check)
                    if factor is not None and not paths_only:
                        factor, remaining_coefficients = _BinaryBipartiteLayers.from_factor(
                            factor, remaining_coefficients, check,
                        )
                if factor is None and paths_only and nearest_targets:
                    factor = _BinaryTransportFactor.compile(positions, seed, moves, check)
                if factor is None and positions in window_edges:
                    factor = _BinaryTranspositionWindowFactor.from_edges(
                        positions, seed, window_edges[positions], window_targets,
                    )
                    states, elements = factor.table_cost()
                    # Reverse tables keep tuple keys concurrently. A large
                    # count of targets cannot imply more than domain keys.
                    storage = ProofStorage(check)
                    tuples = factor.domain * factor.table_limit
                    # One key and one depth reference per dictionary entry,
                    # plus the construction queue of packed keys.
                    required = (tuples*storage.tuple_bytes(len(seed))
                                + (2*states+factor.domain)*storage.pointer)
                    if storage.remaining is not None and required > storage.remaining:
                        return cls.compile_paths(graph, check=check)
                    if states > remaining_states or elements > remaining_elements:
                        return cls.compile_paths(graph, check=check)
                    remaining_states -= states
                    remaining_elements -= elements
            # For a lone component require a structural certificate. A bounded
            # local BFS on an arbitrary connected graph is still only a probe.
            if factor is None and complete_transpositions_only:
                return None
            if factor is None and len(projected) > 1:
                # Try proved distances regardless of whether a local table
                # might fit. A tiny orbit can still hide a cheap formula.
                if not coupled:
                    factor = _AnalyticPermutationFactor.compile(positions, seed, moves, check)
                if factor is None:
                    budget = _CyclicCompileBudget(remaining_states, remaining_coefficients)
                    candidate = _CyclicPermutationFactor.compile(positions, seed, moves, budget, check)
                    if candidate is not None:
                        # Positions, seed and prefix table are linear in the
                        # physical width, regardless of the rotation period.
                        elements = sum(len(axes) + len(rotations.seed) + len(rotations.prefix)
                                       for axes, rotations in candidate.layers.cycles)
                        if elements <= remaining_elements:
                            factor = candidate
                            remaining_states = budget.states
                            remaining_elements -= elements
                            remaining_coefficients = budget.coefficients
            if (factor is None and traversal and not paths_only and not coupled
                    and not complete_transpositions_only):
                quotient = _ExchangeClasses.compile(seed, moves, state_limit, check)
                # A single speculative host traversal competes with the
                # native route. Price its exact remaining orbit count only
                # against an available lease. Within a product the fallback
                # already builds a local table for this entire component.
                if quotient is None and (len(projected) > 1 or
                                         getattr(check, "remaining_seconds", None) is not None):
                    from .conjugate_layers import ConjugateLayers
                    quotient = ConjugateLayers.compile(
                        seed, tuple(m for m, _ in moves), state_limit, check,
                    )
                if quotient is not None:
                    rows = sum(map(len, quotient.layers))
                    remaining_states -= rows
                    remaining_elements -= width * rows
                    factor = _ProjectedCounts(positions, quotient)
            if factor is None and coupled and traversal and not paths_only:
                joint = _JointPlanes.compile(seed, moves, check)
                if joint is not None:
                    factor = _ProjectedCounts(positions, joint)
            if factor is None and len(projected) == 1:
                return None
            if factor is None and coupled and traversal:
                # One label can move several position orbits. An exact
                # profile closure inside that support can be convolved with
                # disjoint factors before materializing the joined orbit.
                from .coupled_layers import compile_coupled_layers
                from .graph_definition import GraphDefinition

                local = GraphDefinition.permutation([list(move) for move, _ in moves], list(seed))
                proof = compile_coupled_layers(local, check)
                if proof is not None:
                    factor = _ProjectedCounts(positions, proof)
            if factor is None:
                layers = _local_permutation_layers(seed, moves, state_limit, check)
                if layers is None:
                    return None
                local_states = sum(map(len, layers))
                remaining_states -= local_states
                remaining_elements -= width * local_states
                factor = _EnumeratedPermutationFactor(positions, seed, layers, moves)
            # These factors certify distances without providing a layer table.
            if not (paths_only and isinstance(factor, (
                _BinaryTreeTranspositionFactor, _BinaryBipartiteFactor, _BinaryTransportFactor,
                _BinaryTranspositionWindowFactor, _TernaryCompleteTranspositionFactor,
            ))):
                counts = factor.layer_sizes()
                if len(counts) < 2:
                    continue
                if not paths_only:
                    remaining_coefficients -= len(sizes) * len(counts)
                    if remaining_coefficients < 0:
                        return None
                    sizes = _convolve_layers(sizes, counts, check)
            for move, labels in labels_by_move.items():
                if isinstance(factor, _CyclicPermutationFactor) and move in factor.loops:
                    continue
                for label in labels:
                    moves_by_label[label] = len(components), move
            components.append(factor)

        standalone_factors = (_ProjectedCounts, _CompleteTranspositionFactor, _BinaryCompleteTranspositionFactor,
                              _TernaryCompleteTranspositionFactor,
                              _BinaryTreeTranspositionFactor, _BinaryBipartiteFactor, _BinaryTransportFactor,
                              _BinaryTranspositionWindowFactor)
        if not components or len(components) == 1 and not isinstance(components[0], standalone_factors):
            return None
        if any(isinstance(factor, _ProjectedCounts) for factor in components):
            return _ComposedPermutationLayers(start, tuple(components), tuple(sizes), sum(sizes))
        # For disjoint position orbits the local phases already are
        # independent coordinates in product order. A joint phase chart
        # adds information only when a label couples several orbits.
        if (any(coupled for _, _, coupled in projected)
                and all(isinstance(factor, _CyclicPermutationFactor) for factor in components)):
            # The standalone recognizer delegates coupled rotations to
            # CyclicTranslationLayers. Session dispatch admits either.
            if not (paths_only or traversal):
                return None
            # Prefer the joint direct rank when it can be proved. Its failure
            # must not discard a fully certified product of local charts.
            joint = CyclicTranslationLayers.compile(graph, check=check)
            if joint is not None:
                return joint
        # Projecting a path gives the sum lower bound. Concatenating local
        # words attains it because each original move affects only one factor.
        path_args = start, tuple(components), tuple(moves_by_label)
        if paths_only:
            if any(isinstance(factor, _BinaryTranspositionWindowFactor) for factor in components):
                return _BinaryTranspositionWindowPaths(*path_args)
            if any(isinstance(factor, _BinaryTransportFactor) for factor in components):
                return _BinaryTransportPaths(*path_args)
            return _IndependentProductPaths(*path_args)
        return cls(*path_args, tuple(sizes), sum(sizes))


def _independent_permutation_components(start, generators, check):
    from .permutation_coordinates import position_components

    def checked_generators():
        for generator in generators:
            check()
            yield generator

    blocks = position_components(len(start), generators if check is None else checked_generators())
    blocks = tuple(block for block in blocks if any(start[position] != start[block[0]] for position in block[1:]))
    if not blocks:
        return None
    owner = [-1] * len(start)
    for component, block in enumerate(blocks):
        for position in block:
            owner[position] = component
    # A label is one unit step. Join every active orbit it can change so
    # projecting onto factors never counts one step twice.
    supports = (
        sorted({owner[position] for position, source in enumerate(generator)
                if source != position and owner[position] >= 0})
        for generator in generators
    )
    projected = []
    for orbits, labels in _move_support_groups(len(blocks), supports, check):
        positions = tuple(sorted(position for orbit in orbits for position in blocks[orbit]))
        local_index = {position: index for index, position in enumerate(positions)}
        labels_by_move = {}
        for label in labels:
            if check is not None:
                check()
            generator = generators[label]
            move = tuple(local_index[generator[position]] for position in positions)
            labels_by_move.setdefault(move, []).append(label)
        projected.append((positions, labels_by_move, len(orbits) > 1))
    return tuple(projected)


def _local_permutation_layers(start, moves, state_limit, check):
    if state_limit < 1:
        return None
    from .permutation_coordinates import multiset_domain, position_components

    # Swaps alone generate the full symmetric group on each connected
    # subgraph. The resulting multinomial orbit is a lower bound even
    # when other generators couple the subgraphs.
    minimum = 1
    swaps = [m for m, _ in moves if sum(i != source for i, source in enumerate(m)) == 2]
    if swaps:
        for block in position_components(len(start), swaps, check=check):
            minimum *= multiset_domain(Counter(start[i] for i in block).values(), check=check)
            if minimum > state_limit:
                return None
    table = LocalTable(check, total=minimum)
    table.storage.fits(minimum * table.storage.tuple_bytes(len(start)))
    seen = {start}
    layers = [(start,)]
    while True:
        following = []
        for state in layers[-1]:
            if check is not None:
                check()
            for move, _ in moves:
                child = tuple(state[index] for index in move)
                if child in seen:
                    continue
                if len(seen) == state_limit:
                    return None
                table.add(child)
                seen.add(child)
                following.append(child)
        table.advance(seen, len(layers[-1]))
        if not following:
            return tuple(layers)
        layers.append(tuple(following))


def _xor_parts(orbit, check):
    """Partition redundant flips before deciding which quotient to build."""
    unit_labels, redundant = {}, {}
    for label, mask in enumerate(orbit.masks):
        check()
        if mask:
            labels = redundant if mask & (mask - 1) else unit_labels
            labels.setdefault(mask, label)
    if len(unit_labels) != len(orbit.basis) or not redundant:
        return None

    moves = tuple(redundant.items())
    def bits(mask):
        while mask:
            bit = mask & -mask
            yield bit.bit_length() - 1
            mask ^= bit

    blocks = []
    independent = orbit.domain - 1
    for axes, ids in _move_support_groups(len(orbit.basis), (tuple(bits(m)) for m in redundant), check):
        if ids:
            support = sum(1 << i for i in axes)
            independent ^= support
            blocks.append((support, tuple(moves[i] for i in ids)))
    return unit_labels, independent, tuple(blocks)


def _delta_order(moves, check):
    """The number of reachable XOR deltas is exactly 2**rank."""
    pivots = {}
    for mask, _ in moves:
        check()
        while mask:
            pivot = mask.bit_length()
            if pivot not in pivots:
                pivots[pivot] = mask
                break
            mask ^= pivots[pivot]
    return 1 << len(pivots)


@dataclass(frozen=True)
class XorGeneratorRelations:
    """Exact XOR distances in the span of the redundant moves."""

    backend = "analytic_xor_relations"
    orbit: XorOrbit
    unit_labels: dict
    independent_axes: int
    blocks: tuple

    @classmethod
    @optional_proof
    def compile(cls, orbit, check):
        parts = _xor_parts(orbit, check)
        if parts is None:
            return None
        unit_labels, independent, pieces = parts
        blocks = []
        for support, moves in pieces:
            order = _delta_order(moves, check)
            table = LocalTable(check, total=order)
            # At least one (delta, word) pair for every element of the span.
            table.storage.fits(order * table.storage.tuple_bytes(2))
            minimum, pending = {0: ()}, [0]
            for delta in pending:
                for mask, label in moves:
                    child = delta ^ mask
                    if child not in minimum:
                        word = (*minimum[delta], label)
                        table.add(child, word)
                        minimum[child] = word
                        pending.append(child)
                table.advance(minimum, 1)
            blocks.append((support, tuple(minimum.items())))
        return cls(orbit, unit_labels, independent, tuple(blocks))

    @property
    def masks(self):
        # Ranking can collapse aliases. Window must receive each original ID.
        return self.orbit.masks

    def encode(self, state):
        return self.orbit.encode(state)

    def distance(self, rank):
        distance = (rank & self.independent_axes).bit_count()
        for support, choices in self.blocks:
            local = rank & support
            distance += min(len(labels) + (local ^ delta).bit_count() for delta, labels in choices)
        return distance

    def shortest_word(self, rank):
        word = []
        for support, choices in self.blocks:
            local = rank & support
            delta, labels = min(choices, key=lambda move: len(move[1]) + (local ^ move[0]).bit_count())
            word.extend(labels)
            rank ^= delta
        while rank:
            bit = rank & -rank
            word.append(self.unit_labels[bit])
            rank ^= bit
        return tuple(word)


@dataclass(frozen=True)
class _XorWeightLayers:
    axes: tuple
    profiles: tuple
    counts: tuple

    @classmethod
    def compile(cls, support, moves, check):
        # The stabilizer of zero permutes axes with the same incidence
        # freely. A unit move changes one weight by one; a redundant move
        # complements the corresponding groups. Every quotient edge lifts
        # from every representative, so quotient distances are exact.
        groups = {}
        while support:
            check()
            bit = support & -support
            signature = tuple(bool(bit & delta) for delta, _ in moves)
            groups.setdefault(signature, []).append(bit)
            support ^= bit
        axes = tuple(map(tuple, groups.values()))
        widths = tuple(map(len, axes))
        if moves and all(w == 1 for w in widths):
            # All classes are singletons. A weight table would be the
            # original support BFS and can use the generic factor path.
            return None
        total = prod(w+1 for w in widths)
        table = LocalTable(check, total=total)
        table.storage.fits(total*table.storage.tuple_bytes(len(widths)))
        binomials = tuple(tuple(comb(w, k) for k in range(w+1)) for w in widths)
        flips = tuple(tuple(i for i, value in enumerate(signature) if value) for signature in zip(*groups))

        def neighbors(row):
            for i, (value, width) in enumerate(zip(row, widths)):
                if value:
                    yield row[:i] + (value-1,) + row[i+1:]
                if value < width:
                    yield row[:i] + (value+1,) + row[i+1:]
            for group in flips:
                child = list(row)
                for i in group:
                    child[i] = widths[i] - child[i]
                yield tuple(child)

        zero = (0,)*len(axes)
        seen, frontier = {zero}, (zero,)
        profiles, counts = [], []
        while frontier:
            profiles.append(frontier)
            following, count = [], 0
            for row in frontier:
                check()
                count += prod(b[k] for b, k in zip(binomials, row))
                for child in neighbors(row):
                    if child not in seen:
                        table.add(child)
                        seen.add(child)
                        following.append(child)
                table.advance(seen, 1)
            counts.append(count)
            frontier = tuple(following)
        return cls(axes, tuple(profiles), tuple(counts))

    def iter_ranks(self, depth):
        def expand(index, weights, rank):
            if index == len(self.axes):
                yield rank
                return
            for subset in combinations(self.axes[index], weights[index]):
                yield expand(index + 1, weights, rank | sum(subset))

        for weights in self.profiles[depth]:
            yield from _rows(expand(0, weights, 0))


@dataclass(frozen=True)
class XorRelationLayers:
    """Exact layer counts and streaming output on a bounded weight quotient."""

    backend = XorGeneratorRelations.backend
    orbit: XorOrbit
    factors: tuple
    sizes: tuple

    @classmethod
    @optional_proof
    def compile(cls, orbit, check):
        parts = _xor_parts(orbit, check)
        if parts is None:
            return None
        _, independent, blocks = parts
        if independent:
            blocks = (*blocks, (independent, ()))
        factors, sizes = [], [1]
        for support, moves in blocks:
            local = _XorWeightLayers.compile(support, moves, check)
            if local is None:
                return None
            factors.append(local)
            sizes = _convolve_layers(sizes, local.counts, check)
        return cls(orbit, tuple(factors), tuple(sizes))

    @property
    def domain(self):
        return self.orbit.domain

    def layer_sizes(self):
        return self.sizes

    def iter_layer_states(self, depth):
        if not 0 <= depth < len(self.sizes):
            return
        suffix = [0] * (len(self.factors) + 1)
        for i in range(len(self.factors) - 1, -1, -1):
            suffix[i] = suffix[i + 1] + len(self.factors[i].counts) - 1

        def visit(index, remaining, rank):
            if index == len(self.factors):
                yield self.orbit.decode(rank)
                return
            factor = self.factors[index]
            lower = max(0, remaining - suffix[index + 1])
            for local in range(lower, min(len(factor.counts), remaining + 1)):
                for item in factor.iter_ranks(local):
                    yield visit(index + 1, remaining - local, rank | item)

        yield from _rows(visit(0, depth, 0))


@dataclass(frozen=True)
class _CyclicFactor:
    layers: tuple
    distances: tuple
    parents: tuple
    period: int

    @classmethod
    def compile(cls, modulus, steps, check):
        storage = ProofStorage(check)
        reachable = modulus // gcd(modulus, *steps)
        # The two dense arrays coexist with their frozen tuple copies
        # while returning the result. Parent pairs survive conversion.
        storage.fits(4*modulus*storage.pointer + (reachable-1)*storage.tuple_bytes(2))
        progress = ProofProgress(check)
        distances = [-1] * modulus
        distances[0] = 0
        parents = [None] * modulus
        layers = [[0]]
        period = 0
        while True:
            following = []
            for phase in layers[-1]:
                if check is not None:
                    check()
                for step, label in steps.items():
                    child = (phase + step) % modulus
                    if distances[child] < 0:
                        distances[child] = len(layers)
                        parents[child] = phase, label
                        following.append(child)
                    elif period != 1:
                        period = gcd(period, distances[phase] + 1 - distances[child])
            reachable -= len(layers[-1])
            progress.advance(len(layers[-1]), reachable)
            if not following:
                return cls(tuple(map(tuple, layers)), tuple(distances), tuple(parents), period)
            layers.append(following)


@dataclass(frozen=True)
class _CyclicCoordinates:
    indices: tuple
    modulus: int
    directions: tuple
    bases: tuple

    def coefficients(self, phases):
        combined = [0] * len(self.directions)
        for modulus, lift, basis in self.bases:
            remainder, coefficients = _reduce_cyclic_vector(phases, basis, modulus)
            if any(remainder):
                return None
            # Undo the row reductions to recover the original action axes.
            for i in range(len(basis) - 1, -1, -1):
                _, _, inverse, previous = basis[i]
                scalar = coefficients[i] = coefficients[i] * inverse % modulus
                for j, value in enumerate(previous):
                    coefficients[j] = (coefficients[j] - scalar * value) % modulus
                combined[i] += lift * scalar
        return [value % self.modulus for value in combined]


@dataclass(frozen=True)
class CyclicTranslationLayers:
    """Exact ranks and directed layers for independent cyclic directions."""

    backend = "analytic_cyclic_translation"
    _prime_only = False
    start: tuple
    fixed: tuple
    modulus: int
    cycles: tuple
    coordinates: tuple
    factors: tuple
    sizes: tuple
    domain: int
    moves_by_label: tuple

    @classmethod
    @optional_proof
    def compile(cls, graph, *, check=None, _budget=None, _phase_memo=None):
        width = graph.state_elements
        action = graph._data["action"]
        start = tuple(graph.start)
        matrix = action["kind"] == "matrix"
        if action["kind"] == "permutation":
            phases = _cyclic_phase_actions(start, action["generators"], check)
        elif matrix and not cls._prime_only:
            phases = _matrix_translation_certificate(start, action, check, _phase_memo)
        else:
            return None
        if phases is None:
            return None
        cycles, vectors = phases
        periods = tuple(len(rotations) for _, rotations in cycles)
        modulus = lcm(*periods)
        if not matrix and modulus < 3:
            return None
        # A prime LCM must itself be a local period and fit within the width.
        prime = not matrix and modulus <= width and all(
            modulus % factor for factor in range(2, isqrt(modulus) + 1)
        )
        if cls._prime_only and not prime:
            return None

        coordinates, factors, sizes = [], [], [1]
        moves_by_label = [None] * graph.generator_count
        if _budget is None:
            states, _, coefficients = _local_limits(check)
            _budget = _CyclicCompileBudget(states, coefficients)
        budget = _budget
        domain = 1
        supports = ([axis for axis, shift in enumerate(vector) if shift] for vector in vectors)
        for indices, labels in _move_support_groups(len(cycles), supports, check):
            if check is not None:
                check()
            radix = lcm(*(periods[index] for index in indices))
            if radix > budget.states:
                return None
            spacing = tuple(radix // periods[index] for index in indices)
            # Each distinguishable local phase embeds in its cyclic group.
            # Multiplication by a CRT unit preserves these subgroups.
            projected = [(label, tuple(vectors[label][index] * scale for index, scale in zip(indices, spacing)))
                         for label in labels]
            moduli = _prime_power_projections(radix)
            lines = _cyclic_directions(projected, len(indices), radix, moduli, check)
            if lines is None:
                return None
            budget.states -= radix * len(lines)
            if budget.states < 0:
                return None
            bases = []
            for component, lift in moduli:
                basis = _cyclic_basis(lines, component, check)
                if basis is None:
                    return None
                bases.append((component, lift, basis))
            coordinates.append(_CyclicCoordinates(indices, radix, tuple(lines), tuple(bases)))
            domain *= radix ** len(lines)
            for steps in lines.values():
                factor = _CyclicFactor.compile(radix, {step: aliases[0] for step, aliases in steps.items()}, check)
                budget.coefficients -= len(sizes) * len(factor.layers)
                if budget.coefficients < 0:
                    return None
                sizes = _convolve_layers(sizes, tuple(map(len, factor.layers)), check)
                for step, aliases in steps.items():
                    for label in aliases:
                        moves_by_label[label] = len(factors), (step, radix)
                factors.append(factor)

        # The support partition and the change of basis place each original
        # label on one coordinate. Directed distances add and layers convolve.
        active = {position for positions, _ in cycles for position in positions}
        fixed = tuple((position, value) for position, value in enumerate(start) if position not in active)
        if matrix:
            plan = _MatrixTranslationLayers
        else:
            plan = PrimeTranslationLayers if prime else cls
        return plan(start, fixed, modulus, cycles, tuple(coordinates), tuple(factors), tuple(sizes),
                    domain, tuple(moves_by_label))

    def layer_sizes(self):
        return self.sizes

    def _coefficients(self, state):
        if len(state) != len(self.start) or any(state[i] != value for i, value in self.fixed):
            return None
        phases = []
        for positions, rotations in self.cycles:
            try:
                phases.append(rotations.index(tuple(state[i] for i in positions)))
            except ValueError:
                return None
        combined = []
        for coordinates in self.coordinates:
            embedded = [phases[index] * (coordinates.modulus // len(self.cycles[index][1]))
                        for index in coordinates.indices]
            coefficients = coordinates.coefficients(embedded)
            if coefficients is None:
                return None
            combined.extend(coefficients)
        return combined

    def encode(self, state):
        coefficients = self._coefficients(state)
        if coefficients is None:
            raise ValueError("STATE_OUTSIDE_CYCLIC_TRANSLATION_ORBIT")
        rank = 0
        for factor, coefficient in zip(self.factors, coefficients):
            rank = rank * len(factor.distances) + coefficient
        return rank

    def decode(self, rank):
        if not 0 <= rank < self.domain:
            raise ValueError("RANK_OUTSIDE_CYCLIC_TRANSLATION_ORBIT")
        state = list(self.start)
        for coordinates in reversed(self.coordinates):
            radix = coordinates.modulus
            phases = [0] * len(coordinates.indices)
            for direction in reversed(coordinates.directions):
                rank, coefficient = divmod(rank, radix)
                if coefficient:
                    phases = [(phase + coefficient * offset) % radix for phase, offset in zip(phases, direction)]
            for index, phase in zip(coordinates.indices, phases):
                positions, rotations = self.cycles[index]
                local_phase = phase // (radix // len(rotations))
                for position, value in zip(positions, rotations[local_phase]):
                    state[position] = value
        return tuple(state)

    def iter_layer_states(self, depth):
        if not 0 <= depth < len(self.sizes):
            return
        suffix = [0] * (len(self.factors) + 1)
        for i in range(len(self.factors) - 1, -1, -1):
            suffix[i] = suffix[i + 1] + len(self.factors[i].layers) - 1

        def visit(index, remaining, rank):
            if index == len(self.factors):
                yield self.decode(rank)
                return
            factor = self.factors[index]
            layers = factor.layers
            radix = len(factor.distances)
            lower = max(0, remaining - suffix[index + 1])
            for local in range(lower, min(remaining + 1, len(layers))):
                for digit in layers[local]:
                    yield visit(index + 1, remaining - local, rank * radix + digit)

        yield from _rows(visit(0, depth, 0))

    def nearest(self, targets, check):
        best = min(self.path_targets(targets, check), key=lambda item: item[:2], default=None)
        if best is None:
            return None
        distance, index, target, coefficients = best
        return distance, index, target, self._shortest_word(coefficients, check)

    def path_targets(self, targets, check):
        for index, target in targets:
            check()
            coefficients = self._coefficients(target)
            if coefficients is None:
                continue
            distance = sum(factor.distances[digit] for factor, digit in zip(self.factors, coefficients))
            yield distance, index, target, tuple(coefficients)

    def window_start(self):
        return (0,) * len(self.factors)

    def window_step(self, state, move):
        step, radix = move
        return (state + step) % radix

    def window_reverse_distances(self, component, target, check):
        check()
        factor = self.factors[component]
        radix = len(factor.distances)
        distances = tuple(factor.distances[(target - phase) % radix] for phase in range(radix))
        return distances, factor.period

    def _shortest_word(self, coefficients, check):
        for factor, phase in zip(self.factors, coefficients):
            labels = []
            while phase:
                check()
                phase, label = factor.parents[phase]
                labels.append(label)
            yield from reversed(labels)


class PrimeTranslationLayers(CyclicTranslationLayers):
    backend = "analytic_prime_translation"
    _prime_only = True


class _MatrixTranslationLayers(CyclicTranslationLayers):
    backend = "analytic_matrix_translation"


@dataclass(frozen=True)
class _ModularPhaseValues:
    """The one-entry state words on a modular coordinate's reachable coset."""

    start: int
    stride: int
    modulus: int

    def __len__(self):
        return self.modulus // self.stride

    def __getitem__(self, phase):
        return ((self.start + phase * self.stride) % self.modulus,)

    def index(self, word):
        value = word[0]
        if 0 <= value < self.modulus:
            phase, remainder = divmod((value - self.start) % self.modulus, self.stride)
            if remainder == 0:
                return phase
        raise ValueError("VALUE_OUTSIDE_MODULAR_PHASES")


@dataclass(frozen=True)
class MatrixTranslationProductLayers(_IndependentProductLayers):
    """Cartesian products of exact modular translation factors."""

    backend = "analytic_matrix_translation_product"
    modulus: int

    @classmethod
    @optional_proof
    def compile(cls, graph, *, check=None, _phase_memo=None):
        width = graph.state_elements
        action = graph._data["action"]
        if action["kind"] != "matrix" or action["generators"][0]["modulo"] <= 2:
            return None
        modulus = action["generators"][0]["modulo"]
        start = tuple(graph.start)
        phases = _matrix_translation_certificate(start, action, check, _phase_memo)
        if phases is None:
            return None
        cycles, vectors = phases
        supports = ([axis for axis, shift in enumerate(vector) if shift] for vector in vectors)
        groups = [(indices, labels) for indices, labels in _move_support_groups(len(cycles), supports, check) if labels]
        if not groups:
            return None

        components, sizes = [], [1]
        moves_by_label = [None] * graph.generator_count
        remaining_states, remaining_elements, remaining_coefficients = _local_limits(check)
        for indices, labels in groups:
            if check is not None:
                check()
            positions = tuple(cycles[axis][0][0] for axis in indices)
            strides = tuple(cycles[axis][1].stride for axis in indices)
            seed = tuple(start[position] for position in positions)
            first_label = {}
            for label in labels:
                shift = tuple(vectors[label][axis] * stride for axis, stride in zip(indices, strides))
                first_label.setdefault(shift, label)
                moves_by_label[label] = len(components), shift
            local_width = len(positions)
            moves = tuple(first_label.items())
            certified_factor = _ModularBoxTranslationFactor.compile(
                positions, seed, modulus, strides, moves,
                _coefficient_rows(remaining_coefficients, local_width + len(sizes)),
                min(remaining_states, remaining_elements), check,
            )
            if certified_factor is None:
                certified_factor = _SynchronizedTranslationFactor.compile(
                    positions, seed, modulus, strides, moves,
                    min(remaining_states, remaining_elements),
                    remaining_coefficients, local_width + len(sizes), check,
                )
            if certified_factor is not None:
                factor, local_states, coefficient_work = certified_factor
                remaining_coefficients -= local_width * len(factor.layer_sizes()) + coefficient_work
                remaining_states -= local_states
                remaining_elements -= local_states
            else:
                if len(groups) == 1:
                    return None
                state_limit = min(remaining_states, remaining_elements // local_width)
                factor = _EnumeratedTranslationFactor.compile(positions, seed, modulus, moves, state_limit, check)
                if factor is None:
                    return None
                states = len(factor.distances)
                remaining_states -= states
                remaining_elements -= states * local_width
            counts = factor.layer_sizes()
            remaining_coefficients -= len(sizes) * len(counts)
            if remaining_coefficients < 0:
                return None
            sizes = _convolve_layers(sizes, counts, check)
            components.append(factor)

        # Projecting any word onto the disjoint supports gives the sum of
        # their distance lower bounds. Concatenating witnesses attains it.
        return cls(start, tuple(components), tuple(moves_by_label), tuple(sizes), sum(sizes), modulus)

    def window_step(self, state, move):
        return _add_modular_shift(state, move, self.modulus)


def record_swap_bounds(seed, moves, evidence, check):
    """Prove the complete orbit even when no distance formula succeeded.

    Independent edge transpositions generate every permutation inside
    each connected block. Other moves cannot enlarge this orbit if
    they preserve all the blocks. Fixing one desired leaf at a time
    on a spanning tree costs at most k-1 moves with k vertices left.
    """
    from .permutation_coordinates import multiset_domain, position_components
    from .execution_selection import _merge_graph_bounds

    swaps = []
    for move in moves:
        check()
        if sum(i != j for i, j in enumerate(move)) == 2:
            swaps.append(move)
    if not swaps:
        return
    blocks = position_components(len(seed), swaps, check=check)
    if len(swaps) != len(moves) and len(blocks) > 1:
        owner = {i: b for b, block in enumerate(blocks) for i in block}
        for move in moves:
            check()
            if any(owner[i] != owner[j] for i, j in enumerate(move)):
                return
    count, diameter = 1, 0
    for block in blocks:
        check()
        counts = Counter(seed[i] for i in block)
        if len(counts) > 1:
            count *= multiset_domain(counts.values(), check=check)
            diameter += comb(len(block), 2)
    evidence.update(_merge_graph_bounds(evidence, dict(
        certified_reachable_states=count, certified_diameter_bound=diameter)))


@dataclass(frozen=True)
class MatrixRowCoordinates:
    """Diagonal conjugacy to a permutation action on whole row vectors.

    For every labelled edge j -> i require w_ij * d_j = d_i with
    invertible d. Then x_i = d_i * y_i intertwines the original
    operator with a gather on y, including every directed word.
    """
    plan: object
    scales: tuple
    alphabet: tuple
    modulus: int

    backend = "analytic_matrix_row_coordinates"

    @property
    def domain(self):
        return self.plan.domain

    def layer_sizes(self):
        return self.plan.layer_sizes()

    def iter_layer_states(self, depth):
        for row in self.plan.iter_layer_states(depth):
            yield tuple((d * v) % self.modulus if self.modulus else wrap_i64(d * v)
                        for d, token in zip(self.scales, row) for v in self.alphabet[token])

    @classmethod
    @optional_proof
    def compile(cls, graph, *, check=None, evidence=None):
        from .graph_definition import GraphDefinition, I64_MAX

        action = graph._data["action"]
        if action["kind"] != "matrix":
            return None
        n, cols = action["rows"], action["cols"]
        modulus = action["generators"][0]["modulo"]
        ring = modulus or (1 << 64)
        seed = graph.start
        if modulus and any(not 0 <= x < modulus for x in seed):
            return None
        tick = check if check is not None else lambda: None
        edges = [set() for _ in range(n)]
        moves = []
        for gen in action["generators"]:
            if gen["modulo"] != modulus:
                return None
            move = []
            for i in range(n):
                tick()
                row = gen["matrix"][i*n:(i+1)*n]
                # Signed wrap commutes with reduction only if the
                # modulus divides 2**64, or wrap cannot occur.
                if (modulus and (1 << 64) % modulus
                        and sum(map(abs, row)) * (modulus - 1) > I64_MAX):
                    return None
                terms = [(j, w % ring) for j, w in enumerate(row) if w % ring]
                if len(terms) != 1:
                    return None
                j, weight = terms[0]
                if gcd(weight, ring) != 1:
                    return None
                move.append(j)
                edges[j].add((i, weight))
            if len(set(move)) != n:
                return None
            moves.append(move)

        # Each forward component is strongly connected: the inverse
        # of each finite permutation is a nonnegative power of it.
        scales = [None] * n
        for root in range(n):
            if scales[root] is not None:
                continue
            scales[root] = 1
            pending = [root]
            while pending:
                tick()
                j = pending.pop()
                for i, weight in edges[j]:
                    d = weight * scales[j] % ring
                    if scales[i] is None:
                        scales[i] = d
                        pending.append(i)
                    elif scales[i] != d:
                        return None

        alphabet, tokens = {}, []
        for i, d in enumerate(scales):
            tick()
            inverse = pow(d, -1, ring)
            key = tuple(inverse * x % ring for x in seed[i*cols:(i+1)*cols])
            tokens.append(alphabet.setdefault(key, len(alphabet)))
        if evidence is not None:
            record_swap_bounds(tokens, moves, evidence, tick)
        reduced = GraphDefinition.permutation(moves, tokens)
        for compiler in (TranspositionPathLayers, StarTranspositionLayers, IndependentPermutationLayers,
                         CyclicTranslationLayers):
            tick()
            plan = (compiler.compile(reduced, check=check, traversal=True)
                    if compiler is IndependentPermutationLayers else compiler.compile(reduced, check=check))
            if plan is not None:
                return cls(plan, tuple(scales), tuple(alphabet), modulus)
        return None


@dataclass(frozen=True)
class MatrixBlockProductLayers(_IndependentProductLayers):
    """Independent and synchronized directed factors under the original int64 action."""

    backend = "analytic_matrix_block_product"
    modulus: int

    @classmethod
    @optional_proof
    def compile(cls, graph, *, check=None, traversal=False, coupled_probe=None, fitting_probe=None):
        width = graph.state_elements
        action = graph._data["action"]
        if action["kind"] != "matrix":
            return None
        generators = action["generators"]
        modulus = generators[0]["modulo"]
        start = tuple(graph.start)
        if (not modulus or any(gen["modulo"] != modulus for gen in generators)
                or any(not 0 <= value < modulus for value in start)):
            return None
        check = check if check is not None else lambda: None
        rows, cols = action["rows"], action["cols"]
        matrices = []
        for gen in generators:
            check()
            coefficients = gen["matrix"]
            matrices.append(tuple(tuple((source, weight) for source, weight in enumerate(
                coefficients[row * rows:(row + 1) * rows]) if weight) for row in range(rows)))
        fixed = set(range(rows))
        for matrix in matrices:
            check()
            fixed = {row for row in fixed if all(
                wrap_i64(sum(weight * start[source * cols + col] for source, weight in matrix[row]))
                % modulus == start[row * cols + col] for col in range(cols)
            )}
        # Keep a row frozen only if every generator reads other frozen rows.
        # Reverse dependencies propagate changes out of the tentative set.
        readers = [set() for _ in range(rows)]
        for matrix in matrices:
            check()
            for row in fixed:
                for source, _ in matrix[row]:
                    readers[source].add(row)
        pending = deque(row for row in range(rows) if row not in fixed)
        while pending:
            for reader in readers[pending.popleft()]:
                if reader in fixed:
                    fixed.remove(reader)
                    pending.append(reader)

        updates, supports = [], []
        for matrix in matrices:
            check()
            changed = tuple((row, terms) for row, terms in enumerate(matrix)
                            if row not in fixed and terms != ((row, 1),))
            updates.append(changed)
            support = {row for row, _ in changed}
            support.update(source for _, terms in changed for source, _ in terms if source not in fixed)
            supports.append(sorted(support))
        groups = [(block, labels) for block, labels in _move_support_groups(rows, supports, check) if labels]
        if not groups:
            return None
        from .affine_product import compile_affine_product

        # A block spanning several coordinates and labels could split after
        # a basis change. Check formula-only decompositions before growing
        # any unrestricted local BFS. One coordinate or one label cannot
        # split into two independent active summands.
        can_split = any(len(block)*cols > 1 and len(labels) > 1 for block, labels in groups)
        if can_split:
            plan = cls._compile_blocks(start, rows, cols, modulus, fixed, updates, groups, check,
                                       formulas_only=True)
            if plan is not None:
                return plan
            if traversal and fitting_probe is not None:
                # Labels visibly shared across independent physical
                # dependency blocks can become private in an invariant
                # basis. Discover those coordinates before buying a
                # potentially much larger synchronized physical closure.
                dependencies = (
                    (row, *(source for source, _ in terms if source not in fixed))
                    for label in updates for row, terms in label
                )
                dependency_groups = [(block, ids) for block, ids in
                    _move_support_groups(rows, dependencies, check) if ids]
                if len(dependency_groups)>1:
                    group_for={row:i for i,(block,_) in enumerate(dependency_groups) for row in block}
                    witnessed=[]
                    for label,matrix in enumerate(matrices):
                        check();changed=set()
                        for row,terms in enumerate(matrix):
                            if row in group_for and any(
                                wrap_i64(sum(w*start[j*cols+c] for j,w in terms))%modulus!=start[row*cols+c]
                                for c in range(cols)):
                                changed.add(group_for[row])
                                if len(changed)>1:
                                    witnessed.append(label);break
                    if witnessed:
                        plan=fitting_probe(tuple(witnessed))
                        if plan is not None:return plan
            if traversal and coupled_probe is not None:
                # An incomplete synchronization catalogue can hide a
                # huge joined orbit even before the affine product's
                # materialized fallback. The proof itself first checks
                # for genuinely separate dependency blocks.
                plan = coupled_probe()
                if plan is not None:
                    return plan
            check()
            plan = compile_affine_product(graph, check, traversal=traversal)
            if plan is not None:
                return plan
            # Reuse the inexpensive field/column certificate first. A
            # remaining physical support block may split over a residue
            # module even when a field basis is unavailable. Require a
            # strictly finer separation before local materialization.
            from .affine_action_product import AffineActionProductLayers
            plan = AffineActionProductLayers.compile(graph, check=check,
                paths=not traversal, minimum_factors=len(groups)+1)
            if plan is not None or len(groups) == 1:
                # A single unsplit block has no independent local fallback.
                return plan
        if not can_split and any(len(labels) > 1 for _, labels in groups):
            # Even one physical residue coordinate can split into
            # independent coprime-torsion subgroups. Dimension alone is
            # not an obstruction over a composite ring.
            plan = cls._compile_blocks(start, rows, cols, modulus, fixed, updates, groups, check,
                                       formulas_only=True)
            if plan is not None:
                return plan
            from .affine_action_product import AffineActionProductLayers
            plan = AffineActionProductLayers.compile(graph, check=check,
                paths=not traversal, minimum_factors=len(groups)+1)
            if plan is not None:
                return plan
        plan = cls._compile_blocks(start, rows, cols, modulus, fixed, updates, groups, check)
        if plan is None and not can_split:
            return compile_affine_product(graph, check, traversal=traversal)
        return plan

    @classmethod
    @optional_proof
    def _compile_blocks(cls, start, rows, cols, modulus, fixed, updates, groups, check, *, formulas_only=False):
        independent = len(groups) > 1
        components, sizes = [], [1]
        moves_by_label = [None] * len(updates)
        remaining_states, remaining_elements, remaining_coefficients = _local_limits(check)
        for block, labels in groups:
            check()
            local_rows = {row: index for index, row in enumerate(block)}
            positions = tuple(row * cols + col for row in block for col in range(cols))
            local_width = len(positions)
            seed = tuple(start[position] for position in positions)
            moves = {}
            for label in labels:
                check()
                move = _project_matrix_block(updates[label], local_rows, fixed, start, cols)
                moves.setdefault(move, label)
                moves_by_label[label] = len(components), move
            limit = min(remaining_states, remaining_elements // local_width)
            translation = _matrix_block_box_shifts(moves, local_width, modulus, check) if independent else None
            certified = None
            if translation is not None:
                strides, shifts, identities = translation
                certified = _ModularBoxTranslationFactor.compile(
                    positions, seed, modulus, strides, shifts,
                    _coefficient_rows(remaining_coefficients, local_width + len(sizes)),
                    min(remaining_states, remaining_elements), check,
                )
            if certified is not None:
                factor, states, coefficient_work = certified
                remaining_states -= states
                remaining_elements -= states
                remaining_coefficients -= local_width * len(factor.layer_sizes()) + coefficient_work
                for label in labels:
                    if moves_by_label[label][1] in identities:
                        moves_by_label[label] = None
            else:
                synchronous = cls._compile_synchronous(
                    rows, cols, start, modulus, fixed, updates, labels,
                    (remaining_states, remaining_elements, remaining_coefficients), check,
                )
                if synchronous is not None:
                    factor, remaining = synchronous
                    remaining_states, remaining_elements, remaining_coefficients = remaining
                    if factor.positions != positions:
                        # Window updates index the flattened order of the synchronous factors.
                        flat_rows = {position // cols: i for i, position in enumerate(factor.positions[::cols])}
                        for label in labels:
                            check()
                            move = _project_matrix_block(updates[label], flat_rows, fixed, start, cols)
                            moves_by_label[label] = len(components), move
                else:
                    if not independent or formulas_only:
                        return None
                    factor = _EnumeratedMatrixBlock.compile(positions, seed, modulus, moves, limit, check)
                    if factor is None:
                        return None
                    states = len(factor.distances)
                    remaining_states -= states
                    remaining_elements -= states * local_width
            counts = factor.layer_sizes()
            remaining_coefficients -= len(sizes) * len(counts)
            if remaining_coefficients < 0:
                return None
            sizes = _convolve_layers(sizes, counts, check)
            components.append(factor)
        return cls(start, tuple(components), tuple(moves_by_label), tuple(sizes), sum(sizes), modulus)

    @staticmethod
    def _compile_synchronous(rows, cols, start, modulus, fixed, updates, labels, budget, check):
        if len(labels) < 3:
            return None
        # A simultaneous label can touch several factors. Only a variable
        # dependency in one output row forces those coordinates together.
        supports = (
            (row, *(source for source, _ in terms if source not in fixed))
            for label in labels for row, terms in updates[label]
        )
        blocks = [block for block, labels in _move_support_groups(rows, supports, check) if labels]
        if len(blocks) < 2 or (1 << len(blocks)) > len(labels) + 1:
            return None
        local_rows = [{row: i for i, row in enumerate(block)} for block in blocks]
        owner = {row: i for i, block in enumerate(blocks) for row in block}
        moves = [{} for _ in blocks]
        joint_labels = {}
        for label in labels:
            check()
            projections = [[] for _ in blocks]
            for row, terms in updates[label]:
                projections[owner[row]].append((row, terms))
            projected = tuple(
                _project_matrix_block(entries, indices, fixed, start, cols)
                for entries, indices in zip(projections, local_rows)
            )
            for move, local_moves in zip(projected, moves):
                if move:
                    local_moves[move] = move
            if any(projected):
                joint_labels.setdefault(projected, label)
        # The catalogue is a subset of this Cartesian product by construction.
        # Cardinality proves every nontrivial combination exists without constructing it.
        if len(joint_labels) != prod(len(local) + 1 for local in moves) - 1:
            return None

        factors, boundaries = [], [0]
        remaining_states, remaining_elements, remaining_coefficients = budget
        for block, local_moves in zip(blocks, moves):
            check()
            positions = tuple(row * cols + col for row in block for col in range(cols))
            seed = tuple(start[position] for position in positions)
            limit = min(remaining_states, remaining_elements // len(seed))
            factor = _EnumeratedMatrixBlock.compile(positions, seed, modulus, local_moves, limit, check)
            if factor is None:
                return None
            states = len(factor.distances)
            remaining_states -= states
            remaining_elements -= states * len(seed)
            factors.append(factor)
            boundaries.append(boundaries[-1] + len(seed))

        counts = tuple(factor.layer_sizes() for factor in factors)
        layers = max(map(len, counts))
        remaining_coefficients -= layers * len(factors)
        if remaining_coefficients < 0:
            return None
        # A shortest word of length d projects to local words of length <= d.
        # Conversely identity padding lets any local words of length <= d run together.
        sizes, balls, previous = [], [0] * len(factors), 0
        for depth in range(layers):
            check()
            for i, local_counts in enumerate(counts):
                if depth < len(local_counts):
                    balls[i] += local_counts[depth]
            ball = prod(balls)
            sizes.append(ball - previous)
            previous = ball
        component = _SynchronousMatrixBlock(
            tuple(chain.from_iterable(factor.positions for factor in factors)),
            tuple(chain.from_iterable(factor.seed for factor in factors)),
            tuple(factors), tuple(boundaries), joint_labels, tuple(sizes),
        )
        return component, (remaining_states, remaining_elements, remaining_coefficients)

    def window_step(self, state, move):
        return _apply_matrix_block(state, move, self.modulus)


def _move_support_groups(width, supports, check):
    parent = list(range(width))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    active = []
    for label, support in enumerate(supports):
        if check is not None:
            check()
        if support:
            first, *others = support
            for axis in others:
                parent[root(axis)] = root(first)
            active.append((label, first))

    groups = {}
    for axis in range(width):
        groups.setdefault(root(axis), ([], []))[0].append(axis)
    for label, axis in active:
        groups[root(axis)][1].append(label)
    return groups.values()


def _prime_power_projections(modulus):
    remaining = modulus
    components = []
    for divisor in range(2, isqrt(modulus) + 1):
        power = 1
        while remaining % divisor == 0:
            power *= divisor
            remaining //= divisor
        if power > 1:
            components.append(power)
    if remaining > 1:
        components.append(remaining)
    # Each lift is one in its prime-power component and zero in all others.
    return tuple((part, (modulus // part) * pow(modulus // part, -1, part)) for part in components)


def _single_cyclic_direction(partial, width, modulus, moduli, check):
    if not partial:
        return None
    direction = [0] * width
    scalars = [0] * len(partial)
    for component, lift in moduli:
        if check is not None:
            check()
        primitive = next(((position, vector) for _, vector in partial
                          for position, shift in enumerate(vector) if gcd(shift, component) == 1), None)
        if primitive is None:
            return None
        anchor, vector = primitive
        inverse = pow(vector[anchor], -1, component)
        part = tuple(shift * inverse % component for shift in vector)
        # This projection has a primitive move. Verify other moves, even
        # those with nonunit steps, on exactly the same projected axis.
        for i, (_, vector) in enumerate(partial):
            if check is not None:
                check()
            scalar = vector[anchor] % component
            if any(shift % component != scalar * entry % component for shift, entry in zip(vector, part)):
                return None
            scalars[i] += lift * scalar
        direction = [value + lift * entry for value, entry in zip(direction, part)]
    steps = {}
    for (label, _), scalar in zip(partial, scalars):
        steps.setdefault(scalar % modulus, []).append(label)
    return {tuple(value % modulus for value in direction): steps}


def _cyclic_directions(vectors, width, modulus, moduli, check):
    lines, partial = {}, []
    for label, vector in vectors:
        if check is not None:
            check()
        if not any(vector):
            continue
        normalized = [0] * width
        anchors = []
        scalar = 0
        for component, lift in moduli:
            anchor = next((i for i, value in enumerate(vector) if gcd(value, component) == 1), None)
            if anchor is None:
                partial.append((label, vector))
                break
            unit = vector[anchor]
            scaled = lift * pow(unit, -1, component)
            normalized = [value + scaled * shift for value, shift in zip(normalized, vector)]
            scalar += lift * unit
            anchors.append(anchor)
        else:
            # Unit multiples have the same normalized ray, even when the
            # invertible anchor differs between prime-power components.
            direction = tuple(value % modulus for value in normalized)
            _, steps = lines.setdefault(direction, (tuple(anchors), {}))
            steps.setdefault(scalar % modulus, []).append(label)
            if len(lines) > width:
                return None

    if not lines:
        return _single_cyclic_direction(partial, width, modulus, moduli, check)
    for label, vector in partial:
        if check is not None:
            check()
        for direction, (anchors, steps) in lines.items():
            scalar = sum(lift * vector[anchor] for anchor, (_, lift) in zip(anchors, moduli)) % modulus
            if all(value == scalar * shift % modulus for value, shift in zip(vector, direction)):
                steps.setdefault(scalar, []).append(label)
                break
        else:
            return None
    return {direction: steps for direction, (_, steps) in lines.items()}


def _cyclic_basis(directions, modulus, check):
    basis = []
    for direction in directions:
        if check is not None:
            check()
        remainder, previous = _reduce_cyclic_vector(direction, basis, modulus)
        pivot = next((i for i, value in enumerate(remainder) if gcd(value, modulus) == 1), None)
        if pivot is None:
            return None
        inverse = pow(remainder[pivot], -1, modulus)
        basis.append((pivot, tuple(value * inverse % modulus for value in remainder), inverse, previous))
    return tuple(basis)


def _reduce_cyclic_vector(vector, basis, modulus):
    remainder = [value % modulus for value in vector]
    coefficients = []
    for pivot, row, _, _ in basis:
        scalar = remainder[pivot]
        coefficients.append(scalar)
        if scalar:
            remainder = [(value - scalar * bias) % modulus for value, bias in zip(remainder, row)]
    return remainder, coefficients


def _position_cycle(move, origin):
    positions = [origin]
    while move[positions[-1]] != origin:
        positions.append(move[positions[-1]])
    return positions


def _recover_cyclic_order(block, generators, check):
    origin = block[0]
    width = len(block)
    prime_orders = tuple(part for part, _ in _prime_power_projections(width))
    powers = {}
    for move in generators:
        if check is not None:
            check()
        positions = _position_cycle(move, origin)
        order = len(positions)
        if order == width:
            return positions
        for part in prime_orders:
            if part not in powers and order % part == 0:
                powers[part] = move, order // part
    if len(powers) != len(prime_orders):
        return None

    # For rotations these powers have pairwise coprime orders and their
    # product is a full rotation. The caller still checks each original
    # action on the candidate order before certifying any state.
    sources = list(block)
    for part in prime_orders:
        move, exponent = powers[part]
        for _ in range(exponent):
            if check is not None:
                check()
            sources = [move[position] for position in sources]
    positions = _position_cycle(dict(zip(block, sources)), origin)
    return positions if len(positions) == width else None


@dataclass(frozen=True)
class _RotationValues:
    """All distinct rotations, with linear storage and linear exact lookup."""
    seed: tuple
    prefix: tuple
    period: int

    @classmethod
    def compile(cls, seed, storage):
        width = len(seed)
        check = storage.check
        storage.retain(storage.tuple_bytes(width))
        storage.fits(width * storage.pointer)
        prefix = [0] * width
        for i in range(1, width):
            if check is not None:
                check()
            matched = prefix[i - 1]
            while matched and seed[i] != seed[matched]:
                matched = prefix[matched - 1]
            prefix[i] = matched + (seed[i] == seed[matched])
        # A proper period of the circle must divide its physical length.
        stride = width - prefix[-1]
        return cls(seed, tuple(prefix), width if width % stride else stride)

    def __len__(self):
        return self.period

    def __getitem__(self, phase):
        if not 0 <= phase < self.period:
            raise IndexError(phase)
        return self.seed[phase:] + self.seed[:phase]

    def index(self, word):
        width = len(self.seed)
        if len(word) == width:
            # Search for the seed in the circular query. A match starting
            # at offset s makes the query a rotation by -s, modulo period.
            matched = 0
            for i in range(width + self.period - 1):
                symbol = word[i % width]
                while matched and symbol != self.seed[matched]:
                    matched = self.prefix[matched - 1]
                matched += symbol == self.seed[matched]
                if matched == width:
                    return (width - 1 - i) % self.period
        raise ValueError("STATE_OUTSIDE_ROTATION_ORBIT")


def _cyclic_phase_actions(start, generators, check):
    from .permutation_coordinates import position_components

    def checked_generators():
        for generator in generators:
            if check is not None:
                check()
            yield generator

    blocks = position_components(len(start), checked_generators())
    blocks = [block for block in blocks if any(start[i] != start[block[0]] for i in block[1:])]
    if not blocks:
        return None
    storage = ProofStorage(check)
    cycles, vectors = [], [[] for _ in generators]
    for block in blocks:
        origin = block[0]
        width = len(block)
        positions = _recover_cyclic_order(block, checked_generators(), check)
        if positions is None:
            return None
        index = {position: i for i, position in enumerate(positions)}
        seed = tuple(start[i] for i in positions)
        # A periodic starting word has fewer distinguishable rotations than
        # its physical block. Distinct rotations are exactly its first period.
        rotations = _RotationValues.compile(seed, storage)
        period = len(rotations)
        for label, generator in enumerate(checked_generators()):
            shift = index[generator[origin]]
            if any(generator[position] != positions[(i + shift) % width] for i, position in enumerate(positions)):
                return None
            vectors[label].append(shift % period)
        cycles.append((tuple(positions), rotations))
    return tuple(cycles), tuple(map(tuple, vectors))


def _matrix_translation_certificate(start, action, check, memo):
    """Reuse only a finished physical phase proof in one analytic call."""
    if memo is None:
        return _matrix_translation_phases(start, action, check)
    # Bind even an accidentally reused memo to the exact physical action
    # object and root. A partial or interrupted result is never stored.
    entry = memo.get("matrix_translation_phases")
    if entry is None or entry[0] is not action or entry[1] != start:
        result = _matrix_translation_phases(start, action, check)
        memo["matrix_translation_phases"] = action, start, result
        return result
    return entry[2]


def _matrix_translation_phases(start, action, check):
    from .graph_definition import I64_MAX

    generators = action["generators"]
    rows, cols = action["rows"], action["cols"]
    modulus = generators[0]["modulo"]
    if not modulus or any(g["modulo"] != modulus for g in generators) or any(
        not 0 <= value < modulus for value in start
    ):
        return None
    wrap_preserves_residue = (modulus & (modulus - 1)) == 0
    dependents = [set() for _ in range(rows)]
    variable = set()
    storage = ProofStorage(check)
    storage.fits(len(generators)*len(start)*storage.pointer)
    progress = ProofProgress(check)
    shifts = []
    for generator in generators:
        coefficients = generator["matrix"]
        vector = []
        for row in range(rows):
            if check is not None:
                check()
            raw = coefficients[row * rows:(row + 1) * rows]
            if not wrap_preserves_residue and sum(map(abs, raw)) * (modulus - 1) > I64_MAX:
                return None
            reduced = [value % modulus for value in raw]
            for source, value in enumerate(reduced):
                if value:
                    dependents[source].add(row)
            delta = tuple(
                (sum(value * start[source * cols + col] for source, value in enumerate(reduced))
                 - start[row * cols + col]) % modulus
                for col in range(cols)
            )
            if any(delta):
                variable.add(row)
            vector.extend(delta)
        shifts.append(vector)
        progress.advance(1, len(generators)-len(shifts))

    # Rows outside this closure have no inputs from variable rows and each
    # generator fixes their seed. They therefore stay fixed throughout the orbit.
    pending = list(variable)
    while pending:
        for row in dependents[pending.pop()] - variable:
            variable.add(row)
            pending.append(row)
    variable = sorted(variable)
    for generator in generators:
        if check is not None:
            check()
        coefficients = generator["matrix"]
        if any(coefficients[row * rows + source] % modulus != int(row == source)
               for row in variable for source in variable):
            # Binary matrices already have a separate affine-span compiler.
            if modulus <= 2 or not _matrix_fixes_shift_span(generators, shifts, rows, cols, modulus, check):
                return None
            break

    # The seed deltas are constant shifts on the certified invariant set.
    phases = []
    for position, start_value in enumerate(start):
        stride = gcd(modulus, *(vector[position] for vector in shifts))
        if stride < modulus:
            phases.append((position, _ModularPhaseValues(start_value, stride, modulus)))
    cycles = tuple(((position,), values) for position, values in phases)
    vectors = tuple(tuple(vector[position] // values.stride for position, values in phases) for vector in shifts)
    return cycles, vectors


def _matrix_fixes_shift_span(generators, shifts, rows, cols, modulus, check):
    from .radix_certificate import Span

    # Check a generating module, keeping torsion instead of discarding
    # every vector with a nonunit leading coefficient.
    span = Span(modulus, ProofStorage(check))
    for shift in shifts:
        span.insert(tuple(shift))
    distinct = span.generators
    # If A_g fixes every seed delta, it fixes their entire modular span.
    # On start + delta, A_g then adds its own seed delta, even when its
    # action away from that coset is singular.
    for generator in generators:
        matrix = generator["matrix"]
        for row in range(rows):
            coefficients = matrix[row * rows:(row + 1) * rows]
            for shift in distinct:
                if check is not None:
                    check()
                for col in range(cols):
                    updated = sum(value * shift[source * cols + col] for source, value in enumerate(coefficients))
                    if (updated - shift[row * cols + col]) % modulus:
                        return False
    return True


def certified_frontier_bound(graph):
 bound=coxeter_frontier_bound(graph)
 if bound is not None:return bound
 a=graph.action
 if a['kind']!='matrix':return None
 moduli={g['modulo'] for g in a['generators']}
 if len(moduli)!=1:return None
 modulo=next(iter(moduli))
 if modulo<=0 or any(not 0<=v<modulo for v in graph.start):return None
 # Every canonical entry remains in [0,m). This bounds the full orbit,
 # hence every layer, without identifying a particular matrix group.
 order=1
 for _ in graph.start:
  order*=modulo
  if order>0x7ffffffe:return None
 return {'kind':'CERTIFIED_MODULAR_MATRIX_ORBIT','maximum_frontier':order,'order_upper_bound':order,'scope':'canonical same-modulus entry-space bound; not exact group order'}
