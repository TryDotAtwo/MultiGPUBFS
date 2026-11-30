"""Certified workload bounds; no CPU successor generation in the GPU path."""

from collections import Counter
from math import comb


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
 if a['kind']!='permutation' or not 2<=n<=32 or len(set(graph.start))!=n:return None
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


def transposition_geometry(graph):
    """Certify the rank domain and global frontier lower bound of swap actions.

    Edges of a connected position component generate every transposition in
    that component. Components can be rearranged independently, giving the
    product of their exact multinomial orders. A spanning-tree leaf can be
    filled with its target symbol in at most m-1 swaps among m remaining
    positions. Remove it and repeat, also when symbols repeat.

    On a path with distinct symbols, label tokens in their initial path
    order. Distance is the number of inversions. Independent components have
    additive distances, so their q-factorials multiply. Skip the exact peak
    when that calculation would make this geometry query expensive.
    """
    action = graph.action
    if action['kind'] != 'permutation':
        return None
    start = graph.start
    neighbors = [set() for _ in start]
    for generator in action['generators']:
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
    path_sizes = []
    exact_paths = True
    while unseen:
        component = [unseen.pop()]
        for position in component:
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
        if len(counts) == size and max(degrees) <= 2 and sum(degrees) == 2 * (size - 1):
            path_sizes.append(size)
        else:
            exact_paths = False

    diameter = min(diameter, domain - 1)
    peak = None
    if exact_paths and diameter * sum(path_sizes) <= 250_000:
        peak = max(_unit_interval_product(width for size in path_sizes for width in range(2, size + 1)))
    # Apart from the one seed, the remaining states occupy at most diameter layers.
    minimum = peak if peak is not None else (domain - 2) // diameter + 1
    return {'kind': 'CERTIFIED_TRANSPOSITION_COMPONENTS', 'rank_domain': domain,
            'diameter_upper_bound': diameter, 'minimum_peak_frontier': minimum, 'maximum_frontier': peak}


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
