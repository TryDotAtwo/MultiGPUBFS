"""Local CUDA traversal for the TopSpin frontier codecs."""

import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


_MODES = {"dense": 0, "ring": 1}
_LEGACY_DEGREES = (9, 12, 13)
_ARENA_MODES = {"three-plane": 4, "two-bit": 8}
_ORBIT_MODES = {2: 16, 3: 0, 4: 32, 8: 64, "packed3": 128, 5: 256, 6: 512, 7: 1024}
_ORBIT_WIDTH_OPTIONS = {str(width): width for width in _ORBIT_MODES}
_DIHEDRAL_BITS_ENV = "MGBFS_DIHEDRAL_BITS"
_ORBIT_BITS_ENV = "MGBFS_ORBIT_BITS"


def _parity_ring_count(n):
    half = n // 2
    return math.factorial(half - 1) * math.factorial(half) // 4


def _parity_degree_limit():
    # An odd half is necessary for the two-place rotation to be even.
    n = 2
    while _parity_ring_count(n + 4) <= ct.c_uint32(-1).value:
        n += 4
    return n


def _parity_arena_supported(n, k):
    # A two-place rotation is even on each odd-length colour class.
    # The reversal must also be even within BOTH classes. Exclude
    # cyclic/dihedral actions and respect the uint32 ring index.
    if n % 4 != 2 or not 1 < k < n - 1 or k % 8 != 1:
        return False
    return n <= _MAX_PARITY_DEGREE


_MAX_PARITY_DEGREE = _parity_degree_limit()
_MAX_DEGREE = 16
_MAX_ROTATION_DEGREE = 13
_MAX_OFF_RING_MOVES = 16
_MAX_DEVICES = 128
_LAYER_CAPACITY = 4096
_TERMINAL_CAPACITY = 4096
_SAMPLE_CAPACITY = 1000
_ABSENT = (1 << 32) - 1
_DENSE_CONTEXT_GUARD = 64 << 20


class FrontierUnavailable(RuntimeError):
    """The native rank codec could not be admitted before expansion."""


def _rotation_reversal(graph):
    if graph.action["kind"] != "permutation":
        return None
    degree = graph.state_elements
    identity = tuple(range(degree))
    generators = set(map(tuple, graph.action["generators"]))
    moves = generators - {identity}
    if len(moves) > 3:
        return None
    active = tuple(index for index in identity if any(move[index] != index for move in moves))
    n = len(active)
    if not n:
        return (0,), 1
    if n > max(_MAX_DEGREE, _MAX_PARITY_DEGREE):
        return None
    if len({graph.start[index] for index in active}) != n:
        return None
    for rotation in sorted(moves):
        order = [active[0]]
        for _ in range(1, n):
            order.append(rotation[order[-1]])
        if set(order) != set(active) or rotation[order[-1]] != order[0]:
            continue
        inverse = list(identity)
        for source, target in zip(order, order[-1:] + order[:-1]):
            inverse[source] = target
        inverse = tuple(inverse)
        if inverse not in moves:
            continue
        other = moves - {rotation, inverse}
        if not other:
            # On two coordinates a reversal may be the same move as both rotations.
            return tuple(order), 2 if n == 2 and identity not in generators else 1
        if len(other) != 1:
            continue
        reversal = next(iter(other))
        for anchor in range(n):
            positions = order[anchor:] + order[:anchor]
            k = positions.index(reversal[positions[0]]) + 1
            if all(reversal[source] == target for source, target in
                   zip(positions, positions[:k][::-1] + positions[k:])):
                return tuple(positions), k
    return None


def _rank_layout(n, k, arena=None):
    if arena is not None:
        return "alternating_even", _parity_ring_count(n)
    if n <= 2 or k == 1:
        return "cyclic", 1
    if k >= n - 1:
        return "dihedral", 2
    if n % 2 == 0 and k % 2 == 1:
        half = n // 2
        return "alternating_parity", math.factorial(half - 1) * math.factorial(half)
    if n % 2 == 1 and (k // 2) % 2 == 0:
        return "even_permutations", math.factorial(n - 1) // 2
    return "permutations", math.factorial(n - 1)


def _rotation_coordinate_plans(graph, max_seconds):
    """Translate an explicit positional cycle and other exact permutation moves."""
    if graph.action["kind"] != "permutation":
        return ()
    identity = tuple(range(graph.state_elements))
    moves = sorted(set(map(tuple, graph.action["generators"])) - {identity})
    active = tuple(index for index in identity if any(move[index] != index for move in moves))
    n = len(active)
    if (not 3 <= n <= _MAX_ROTATION_DEGREE or len(moves) > n - 1 + _MAX_OFF_RING_MOVES
            or len({graph.start[i] for i in active}) != n):
        return ()
    plans = []
    seen = set()
    for cycle in moves:
        coordinates = [active[0]]
        for _ in range(n - 1):
            coordinates.append(cycle[coordinates[-1]])
        if set(coordinates) != set(active) or cycle[coordinates[-1]] != coordinates[0]:
            continue
        position = {key: index for index, key in enumerate(coordinates)}
        rows = [tuple(position[move[key]] for key in coordinates) for move in moves]
        shifts = sum(all(source == (i + row[0]) % n for i, source in enumerate(row)) for row in rows)
        if len(rows) - shifts > _MAX_OFF_RING_MOVES:
            continue
        even = n % 2 and not any(
            sum(a > b for i, a in enumerate(row) for b in row[i + 1:]) % 2 for row in rows
        )
        rings = math.factorial(n - 1)
        layout = "permutations"
        if shifts == len(rows):
            rings, layout = 1, "cyclic"
        elif even:
            rings, layout = rings // 2, "even_permutations"
        # Conjugating all transpositions by the cycle gives a circulant
        # graph of positions. Its edges generate S_n when it is connected.
        supports = [tuple(i for i, source in enumerate(row) if i != source) for row in rows]
        separation_gcd = n
        for support in supports:
            if len(support) == 2:
                separation_gcd = math.gcd(separation_gcd, support[1] - support[0])
        key = tuple(sorted(rows))
        if key in seen:
            continue
        seen.add(key)
        adjacent = sum(
            len(support) == 2 and (support[1] - support[0]) in (1, n - 1)
            for support in supports
        )
        plans.append({"n": n, "rank_layout": layout, "rank_domain": rings * n, "mode": "dense",
                      "coordinates": coordinates, "rotation_moves": key, "rotation_shifts": shifts,
                      "ring_capacity": 0, "max_seconds": max_seconds,
                      "rotation_full_domain": separation_gcd == 1 or layout == "cyclic",
                      "rotation_adjacent_moves": adjacent})
    return tuple(sorted(plans, key=lambda plan: (-plan["rotation_shifts"], -plan["rotation_adjacent_moves"])))


def _rotation_actions(graph, max_seconds):
    return next(iter(_rotation_coordinate_plans(graph, max_seconds)), None)


def dihedral_request(graph, max_seconds):
    from .orbit_actions import discover_dihedral_orbit
    from .work_limits import normalize

    orbit = discover_dihedral_orbit(graph)
    if orbit is None:
        return None
    request = {"n": len(orbit.coordinates), "rank_layout": "dihedral_permutations",
               "rank_domain": orbit.rank_domain, "allocated_rank_domain": orbit.allocated_rank_domain,
               "orbit_reachable_states": orbit.reachable_states,
               "mode": "dense", "coordinates": orbit.coordinates,
               "rotation_moves": orbit.moves, "orbit_kind": "dihedral",
               "orbit_local_generators": orbit.local_generators, "rotation_full_domain": orbit.full_domain,
               "ring_capacity": 0, "max_seconds": normalize(max_seconds)}
    # Complete actual rows certify cyclic adjacent support. Do not use
    # the graph name or the expected number of affected layers.
    n=request["n"]
    adjacent=0
    for row in orbit.moves:
        support=tuple(i for i,x in enumerate(row) if i!=x)
        if len(support)==2 and support[1]-support[0] in (1,n-1):
            adjacent+=1
    request["rotation_adjacent_moves"]=adjacent
    if orbit.start_tokens is not None:
        request.update(rank_layout="dihedral_multiset", start_tokens=orbit.start_tokens, token_labels=orbit.labels)
    blocks = orbit.block_codec(graph.start)
    if blocks is not None:
        request["block_candidate"] = blocks
    return request


def prepare(graph, max_seconds, options):
    from .work_limits import normalize

    mode = options.get("topspin_frontier")
    if not isinstance(mode, str) or mode not in _MODES:
        raise ValueError("INVALID_TOPSPIN_FRONTIER: expected dense or ring")
    if options.keys() - {"topspin_frontier", "topspin_ring_capacity", "topspin_arena"}:
        raise ValueError("TOPSPIN_FRONTIER_INCOMPATIBLE_NATIVE_OPTIONS")
    arena = options.get("topspin_arena")
    if "topspin_arena" in options:
        if not isinstance(arena, str) or arena not in _ARENA_MODES:
            raise ValueError("INVALID_TOPSPIN_ARENA: expected three-plane or two-bit")
        if mode != "dense":
            raise ValueError("TOPSPIN_ARENA_REQUIRES_DENSE_FRONTIER")
    ring_capacity = options.get("topspin_ring_capacity", 0)
    if "topspin_ring_capacity" in options and (
            mode != "ring" or type(ring_capacity) is not int or not 1 <= ring_capacity <= _ABSENT):
        raise ValueError("TOPSPIN_RING_CAPACITY_REQUIRES_RING_AND_UINT32")

    unsupported = ("TOPSPIN_FRONTIER_UNSUPPORTED_GRAPH: expected a supported rotation, reversal "
                   "or dihedral permutation action")
    relation = _rotation_reversal(graph)
    if relation is None:
        if mode == "dense" and arena is None:
            rotation = _rotation_actions(graph, normalize(max_seconds))
            dihedral = dihedral_request(graph, max_seconds)
            if dihedral is not None and (rotation is None or
                    dihedral["orbit_local_generators"] > rotation["rotation_shifts"]):
                return dihedral
            if rotation is not None:
                return rotation
        raise ValueError(unsupported)
    coordinates, k = relation
    n = len(coordinates)
    if n > _MAX_DEGREE and not (arena is not None and _parity_arena_supported(n, k)):
        raise ValueError(unsupported)
    if arena is not None and not _parity_arena_supported(n, k):
        raise ValueError("TOPSPIN_ARENA_UNSUPPORTED_GRAPH: requires two even actions and uint32 ring index")
    layout, rings = _rank_layout(n, k, arena)
    if n > 13 and layout in {"permutations", "even_permutations"}:
        raise ValueError("TOPSPIN_FRONTIER_RANK_DOMAIN_TOO_LARGE: factorial layouts require n <= 13")
    request = {"n": n, "k": k, "rank_layout": layout, "rank_domain": rings * n, "mode": mode,
               "coordinates": coordinates,
               "ring_capacity": ring_capacity, "max_seconds": normalize(max_seconds)}
    if arena is not None:
        request["arena"] = arena
    return request


def automatic_requests(graph, max_seconds, env, *, explore_coordinates=False):
    from .memory_admission import explicit_frontier_environment
    from .work_limits import normalize

    # Explicit backend, transport, placement and capacity choices must survive tuning.
    if explicit_frontier_environment(env):
        return ()
    relation = _rotation_reversal(graph)
    specific = ()
    if relation is not None:
        coordinates, k = relation
        n = len(coordinates)
        if n <= _MAX_DEGREE:
            layout, _ = _rank_layout(n, k)
            if n <= _MAX_ROTATION_DEGREE or layout not in {"permutations", "even_permutations"}:
                specific = (prepare(graph, max_seconds, {"topspin_frontier": "dense"}),)
                if not explore_coordinates:
                    return specific
    # A reversal certificate qualifies its own implementation. It says
    # nothing about the cost of the independent permutation-move kernel.
    general = tuple(plan for plan in _rotation_coordinate_plans(graph, normalize(max_seconds))
                    if plan["rotation_full_domain"] and plan["rank_layout"] != "cyclic")
    return specific + general if explore_coordinates else general[:1]


class _Result(ct.Structure):
    _fields_ = [
        ("states", ct.c_uint64), ("wall_ns", ct.c_uint64), ("warmup_ns", ct.c_uint64),
        ("frontier_peak_bytes", ct.c_uint64), ("allocated_bytes", ct.c_uint64 * 2),
        ("sampled_used_bytes", ct.c_uint64 * 2), ("sent_bytes", ct.c_uint64),
        ("sent_messages", ct.c_uint64), ("layer_count", ct.c_uint32),
        ("penultimate_count", ct.c_uint32), ("terminal_count", ct.c_uint32),
        ("status", ct.c_uint32),
    ]


class _OrbitRank(ct.Structure):
    _fields_ = [
        ("owner_end", ct.c_uint64), ("addressable_states", ct.c_uint64),
        ("arena_bytes", ct.c_uint64), ("bits_per_state", ct.c_uint32), ("planes", ct.c_uint32),
    ]


_Cancel = ct.CFUNCTYPE(ct.c_int, ct.c_void_p)


def _dihedral_function(library, request):
    if request.get("block_codec"):
        function = getattr(library, "mgbfs_dihedral_blocks_v1", None)
        if function is None:
            raise FrontierUnavailable("DIHEDRAL_FRONTIER_NATIVE_ABI_UNAVAILABLE: missing residue block codec")
        return function, 2
    if (request.get("start_tokens") is not None and request["n"] % 2 == 0
            and not hasattr(library, "mgbfs_dihedral_antipodal_v1")):
        raise FrontierUnavailable("DIHEDRAL_FRONTIER_NATIVE_ABI_UNAVAILABLE: missing antipodal codec")
    function = getattr(library, "mgbfs_dihedral_traverse_v2", None)
    if function is not None:
        return function, 2
    multiset = request.get("start_tokens") is not None
    name = "mgbfs_dihedral_multiset_traverse_v1" if multiset else "mgbfs_dihedral_traverse_v1"
    function = getattr(library, name, None)
    maximum = getattr(library, "mgbfs_dihedral_max_degree_v1", None)
    limit = 13
    if maximum is not None:
        maximum.argtypes = []
        maximum.restype = ct.c_uint32
        limit = maximum()
    if function is None or request["n"] > limit:
        raise FrontierUnavailable("DIHEDRAL_FRONTIER_NATIVE_ABI_UNAVAILABLE: rebuild the CUDA library")
    return function, 1


def _frontier_dependency(native, env):
    from .autotune import _dependency_identity

    dependency = _dependency_identity(native, env)
    library = next((item[1] for item in (dependency or {}).get("resolved_dependencies", [])
                    if item[0] == "libmgbfs_cuda.so"), None)
    if library is None:
        raise FrontierUnavailable("TOPSPIN_FRONTIER_NATIVE_ABI_UNAVAILABLE: failed to resolve libmgbfs_cuda.so")
    return dependency, library


def _arena_requirement(phases, rings, edges, payload_bytes, world, bits):
    """Minimum dense slot in native run(), before rounding and live admission."""
    slot = phases * edges

    def guarded_bytes(count):
        states = count * phases
        slots = 32 // (3 if bits == "packed3" else bits)
        bitmap = (3 * ((states + 31) // 32) if bits == 3 else (states + slots - 1) // slots) * 4
        gpu = _resident_floor(bitmap, states)
        if count and world > 1:
            send = min(states * edges, slot)
            receive = min((rings - count) * phases * edges, slot)
            gpu += (send * (2 if world > 2 else 1) + receive) * payload_bytes
            if world > 2:
                gpu += 3 * _MAX_DEVICES * 4
        return gpu + _DENSE_CONTEXT_GUARD

    return guarded_bytes


def rotation_placement_bytes(spec, world):
    """A placement proposal for the native uniform full rotation domain."""
    if (world < 1 or spec.get("mode") != "dense" or not spec.get("rotation_full_domain")
            or spec.get("rank_layout") not in ("permutations", "even_permutations")
            or "owner_ends" in spec or "arena" in spec):
        return None
    phases = spec["n"]
    domain = spec["rank_domain"]
    rings, tail = divmod(domain, phases)
    edges = len(spec["rotation_moves"]) - spec["rotation_shifts"]
    if tail or edges <= 0 or rings < world:
        return None
    need = _arena_requirement(phases, rings, edges, 8 if domain > _ABSENT else 4,
                              world, spec.get("orbit_storage_bits", 3))
    return tuple(need((rank + 1) * rings // world - rank * rings // world) for rank in range(world))


def arena_count_proposals(spec, devices, inventory, *, expired=None, peer_snapshot=None):
    """Propose smaller groups and controlled membership changes in the admitted image.

    Keep the exact action and storage program. Uniform intervals need a
    sorted matching of capacity to rank demand. Weighted dihedral intervals
    are rebuilt from scratch. These are cold proposals, never timing priors.
    """
    if len(devices) < 2 or len(inventory) != len(devices):
        return
    budgets = {}
    for row in inventory:
        device = row.get("device")
        free, reserve = row.get("free_bytes"), row.get("additional_reserve_bytes", 0)
        if (type(device) is not int or type(free) is not int or type(reserve) is not int
                or reserve < 0 or free < 0):
            return
        budgets[device] = max(0, free - reserve)
    if set(budgets) != set(devices):
        return
    ranked = sorted(devices, key=budgets.get, reverse=True)
    dihedral = spec.get("orbit_kind") == "dihedral"
    if dihedral and spec.get("dihedral_abi") != 2:
        return
    def memberships():
        # Expose every count before adding contrasts at fixed cardinality.
        # A slack-maximizing witness is not a throughput prediction.
        for width in range(1, len(ranked)):
            yield ranked[:width]
        for width in range(1, len(ranked)):
            for incoming in ranked[width:]:
                for index in range(width):
                    yield ranked[:index] + [incoming] + ranked[index + 1:width]

        if peer_snapshot is None:
            return
        from .gpu_memory import _connected_placement
        # A new membership requires at least two retained slots and two
        # possible replacements. Every other subset was already offered.
        edges = None
        seen = set()
        for width in range(2, len(ranked) - 1):
            if expired is not None and expired():
                return
            pool = ranked
            if not dihedral:
                demand = rotation_placement_bytes(spec, width)
                if not demand:
                    continue
                pool = [d for d in ranked if budgets[d] >= min(demand)]
                if len(pool) < width + 2:
                    continue
            if edges is None:
                edges = peer_snapshot()
                if not edges or len(set(edges.values())) == 1:
                    return
            # Include successively stricter capacity pools. Connectivity
            # supplies proposals only. Measured launches decide speed.
            for end in range(len(pool), width + 1, -1):
                if end < len(pool) and budgets[pool[end]] == budgets[pool[end-1]]:
                    continue
                if expired is not None and expired():
                    return
                group = _connected_placement(budgets, width, pool[:end], edges)
                if group not in seen and len(set(group).difference(ranked[:width])) >= 2:
                    seen.add(group)
                    yield sorted(group, key=budgets.get, reverse=True)

    for group in memberships():
        if expired is not None and expired():
            return
        world = len(group)
        if dihedral:
            rows = [dict(free_bytes=budgets[d]) for d in group]
            try:
                ends, need = _dihedral_owner_plan(spec, rows, weighted=True)
            except FrontierUnavailable:
                continue
            if any(end <= start for start, end in zip((0, *ends), ends)):
                continue  # This placement would have idle ranks.
            plan = dict(spec, owner_ends=ends, guarded_minimum_bytes_by_rank=need)
        else:
            need = rotation_placement_bytes(spec, world)
            if not need:
                continue
            assignment = [None] * world
            for rank, device in zip(sorted(range(world), key=need.__getitem__, reverse=True), group):
                assignment[rank] = device
            group = assignment
            if any(budgets[d] < n for d, n in zip(group, need)):
                # A replacement can displace a high-demand rank. Match
                # sorted capacities before rejecting the membership.
                ranks = sorted(range(world), key=need.__getitem__)
                for rank, d in zip(ranks, sorted(group, key=budgets.get)):
                    group[rank] = d
                if any(budgets[d] < n for d, n in zip(group, need)):
                    continue
            plan = spec
        yield tuple(group), plan


# Fixed immutable device descriptor ABI, checked by native static_assert.
_DIHEDRAL_CONJUGATE_BYTES=1096
_DIHEDRAL_CONJUGATE_ENV="MGBFS_ORBIT_CONJUGATE_BATCH"


def dihedral_conjugate_geometry(request,*,require_coactive=False):
    """Exact full equality of normalized off-orbit source-map rows."""
    if request.get("rank_layout") not in ("dihedral_permutations","dihedral_multiset"):
        return None
    n=request.get("n",0)
    if not 1<=n<=17:return None
    rows=request.get("rotation_moves",())
    off=[]
    for row in rows:
        if len(row)!=n or set(row)!=set(range(n)):return None
        if all(x==(i+row[0])%n for i,x in enumerate(row)):continue
        if all(x==(n+row[0]-i)%n for i,x in enumerate(row)):continue
        off.append(row)
    if not 0<len(off)<=16:return None
    def parity(row):return sum(x>y for i,x in enumerate(row) for y in row[i+1:])%2
    # For a distinct-symbol orbit with every nonidentity label odd,
    # BFS depth has fixed permutation parity. Equal normalized maps
    # whose source frames have opposite parity can never co-occur.
    # This only declines an optional probe, not any exact graph path.
    graded=(request["rank_layout"]=="dihedral_permutations" and
            all(parity(row)==1 for row in rows if any(x!=i for i,x in enumerate(row))))
    groups=set();graded_groups=set()
    for phase in range(2*n):
        anchor=phase%n;sign=-1 if phase>=n else 1
        frame=parity(tuple((anchor+sign*s)%n for s in range(n))) if graded else 0
        for row in off:
            normalized=tuple(sign*(row[(anchor+sign*s)%n]-anchor)%n for s in range(n))
            groups.add(normalized)
            if graded:graded_groups.add((normalized,frame))
    pairs=2*n*len(off)
    if len(groups)>=pairs or require_coactive and graded and len(graded_groups)==pairs:return None
    return dict(pair_count=pairs,unique_groups=len(groups),device_bytes=_DIHEDRAL_CONJUGATE_BYTES)


def dihedral_conjugate_candidate(request,capabilities,env,inventory):
    # One matched proposal on the admitted arena and same owner cuts.
    # The base stays available. A large latent group does not predict
    # active-phase overlap or physical throughput.
    if (_DIHEDRAL_CONJUGATE_ENV in env or
            capabilities.get("dihedral_conjugate_batch_v1") is not True):
        return None
    geometry=dihedral_conjugate_geometry(request,require_coactive=True)
    if geometry is None:return None
    old=request.get("guarded_minimum_bytes_by_rank",())
    if not old or len(old)!=len(inventory):return None
    need=tuple(x+geometry["device_bytes"] for x in old)
    if any(x>r["free_bytes"]-r.get("additional_reserve_bytes",0) for x,r in zip(need,inventory)):
        return None
    return dict(request,dihedral_conjugate_batch=True,
                dihedral_conjugate_geometry=geometry,guarded_minimum_bytes_by_rank=need)


def graded_permutation_capacity_request(graph, max_seconds, capabilities, env, devices, inventory,
                                        *, reachable, deadline, witnessed_capacity_stop=False):
    """Capacity-only option: no speculative speed order or replacement of a
    fitting conventional exact arena. A finite reachable count is separate
    from the grade and must already be independently established.
    """
    from .graded_permutation import GradedPermutation
    from .memory_admission import explicit_frontier_environment
    from .work_limits import normalize
    if (capabilities.get("graded_permutation_pull_v1") is not True
            or explicit_frontier_environment(env) or _ORBIT_BITS_ENV in env or _DIHEDRAL_BITS_ENV in env
            or not inventory or len(devices) != len(inventory)):
        return None
    proof = GradedPermutation.compile(graph)
    if proof is None or not (proof.full_domain or reachable == proof.domain):
        return None
    reachable = proof.domain
    if any(type(row.get("free_bytes")) is not int or row["free_bytes"]<0
           or type(row.get("additional_reserve_bytes",0)) is not int
           or row.get("additional_reserve_bytes",0)<0 for row in inventory):
        return None
    budgets = [max(0, row["free_bytes"] - row.get("additional_reserve_bytes", 0)) for row in inventory]
    # Necessary impossibility for a two-bit full-domain arena, irrespective of
    # owner cuts. This is not an exclusion of other exact representations.
    if not witnessed_capacity_stop and sum(budgets) >= (2*proof.domain+7)//8:
        return None
    if sum(budgets) < 8*proof.words:
        return None
    # No extra peer probe is needed for a single fitting rank.
    unknown = [[i == j for j in range(len(devices))] for i in range(len(devices))]
    plan = proof.estimate(inventory, unknown, terminal_capacity=_TERMINAL_CAPACITY,
                          context_guard=_DENSE_CONTEXT_GUARD)
    if plan is None and len(devices)>1:
        from .gpu_memory import discover_arena_peers
        edges = discover_arena_peers(devices, env, deadline)
        if edges is None:
            return None
        peer = [[i==j or edges.get((devices[i],devices[j]))==1 for j in range(len(devices))]
                for i in range(len(devices))]
        plan = proof.estimate(inventory,peer,terminal_capacity=_TERMINAL_CAPACITY,
                               context_guard=_DENSE_CONTEXT_GUARD,deadline=deadline)
    if plan is None:
        return None
    from .graded_plane_push import lease
    push=lease(plan,inventory,capabilities.get("graded_permutation_push_metadata_bytes",0),0,
               _DENSE_CONTEXT_GUARD,capabilities.get("graded_permutation_compact_push_metadata_bytes",0)) if normalize(max_seconds) is None else {}
    return dict(graded_permutation=True, low_bit_bounded_finite=max_seconds is not None,n=len(proof.coordinates), mode="dense",
                rank_layout="graded_lex", rank_domain=proof.domain,
                allocated_rank_domain=proof.domain, rotation_moves=proof.moves,
                rotation_shifts=0, rotation_full_domain=True,
                orbit_reachable_states=reachable, orbit_kind="graded_permutation",
                coordinates=proof.coordinates, ring_capacity=0,
                max_seconds=normalize(max_seconds), owner_word_ends=plan["owner_word_ends"],
                graded_plan=plan,**push)


def rolling_graded_permutation_capacity_request(graph, max_seconds, capabilities, env, devices, inventory,
                                        *, reachable, deadline, witnessed_capacity_stop=False):
    """Capacity-only option: no speculative speed order or replacement of a
    fitting conventional exact arena. A finite reachable count is separate
    from the grade and must already be independently established.
    """
    from .rolling_graded_permutation import RollingGradedPermutation
    from .memory_admission import explicit_frontier_environment
    from .work_limits import normalize
    if (capabilities.get("rolling_graded_permutation_pull_v1") is not True
            or explicit_frontier_environment(env) or _ORBIT_BITS_ENV in env or _DIHEDRAL_BITS_ENV in env
            or not inventory or len(devices) != len(inventory)):
        return None
    proof = RollingGradedPermutation.compile(graph)
    if proof is None or not (proof.full_domain or reachable == proof.domain or witnessed_capacity_stop):
        return None
    full = proof.full_domain or reachable == proof.domain
    if full:reachable=proof.domain
    if any(type(row.get("free_bytes")) is not int or row["free_bytes"]<0
           or type(row.get("additional_reserve_bytes",0)) is not int
           or row.get("additional_reserve_bytes",0)<0 for row in inventory):
        return None
    budgets = [max(0, row["free_bytes"] - row.get("additional_reserve_bytes", 0)) for row in inventory]
    # Necessary impossibility for a two-bit full-domain arena, irrespective of
    # owner cuts. This is not an exclusion of other exact representations.
    if not witnessed_capacity_stop and sum(budgets) >= (2*proof.domain+7)//8:
        return None
    # Reuse actual topology if a larger plan needed it. A smaller plan
    # may need no peer probe at all.
    unknown=[[i==j for j in range(len(devices))] for i in range(len(devices))]
    peer=None
    def estimate(p):
        nonlocal peer
        if sum(budgets)<8*p.words:return None
        plan=p.estimate(inventory,unknown,terminal_capacity=_TERMINAL_CAPACITY,context_guard=_DENSE_CONTEXT_GUARD)
        if plan is None and len(devices)>1:
            if peer is None:
                from .gpu_memory import discover_arena_peers
                edges=discover_arena_peers(devices,env,deadline)
                if edges is None:return None
                peer=[[i==j or edges.get((devices[i],devices[j]))==1 for j in range(len(devices))]
                        for i in range(len(devices))]
            plan=p.estimate(inventory,peer,terminal_capacity=_TERMINAL_CAPACITY,context_guard=_DENSE_CONTEXT_GUARD,deadline=deadline)
        return plan
    plan=estimate(proof)
    if plan is None and deadline is not None and capabilities.get("rolling_graded_permutation_word_v1") is True:
        from .rooted_cyclic_grade import rolling_history_limit
        from .structural_storage import ProofUnavailable
        fixed=len(proof.coordinates)*len(proof.moves)+8+8*_TERMINAL_CAPACITY+_DENSE_CONTEXT_GUARD
        words=sum(max(0,(b-fixed)//8) for b in budgets)
        limit=min(proof.history-1,rolling_history_limit(proof,words,min_slots=proof.slots+1))
        def check():
            if time.monotonic()>=deadline:raise ProofUnavailable("PERMUTATION_RETURN_DEADLINE")
        check.remaining_seconds=lambda:deadline-time.monotonic()
        shortened=proof.shorten_to_capacity(limit,check)
        if shortened is not None:
            proof=shortened;plan=estimate(proof)
    if plan is None:return None
    word_fields={}
    if proof.positive_words:
        word_fields=dict(permutation_word_witnesses=tuple(v for word in proof.positive_words for v in (len(word),*word)))
    from .graded_plane_push import lease
    marker=capabilities.get("rolling_graded_permutation_word_push_metadata_bytes" if word_fields else "rolling_graded_permutation_push_metadata_bytes",0)
    push=lease(plan,inventory,marker,len(proof.coordinates)*len(proof.moves),_DENSE_CONTEXT_GUARD,marker) if normalize(max_seconds) is None and len(proof.moves)<proof.domain//2 else {}
    return dict(graded_permutation=True,rolling_graded=True,rolling_history=proof.history,rolling_slots=proof.slots, low_bit_bounded_finite=max_seconds is not None,n=len(proof.coordinates), mode="dense",
                rank_layout="graded_lex", rank_domain=proof.domain,
                allocated_rank_domain=proof.domain, rotation_moves=proof.moves,
                rotation_shifts=0, rotation_full_domain=full,
                orbit_reachable_states=reachable, orbit_kind="rolling_graded_permutation",
                coordinates=proof.coordinates, ring_capacity=0,
                max_seconds=normalize(max_seconds), owner_word_ends=plan["owner_word_ends"],
                graded_plan=plan,**push,**word_fields)


def graded_affine_capacity_request(graph,max_seconds,capabilities,env,devices,inventory,
                                   *,deadline,witnessed_capacity_stop=False,proof=None):
    """Exact capacity arm for rooted affine cyclic-grade certificates."""
    from .memory_admission import explicit_frontier_environment
    from .work_limits import normalize
    from .rooted_sparse_packed import compile_rooted_sparse_certificate
    from .rooted_ideal_key import idealize_rooted_certificate
    from .rooted_cyclic_grade import packed_grade,native_payload,rolling_history_limit
    from .rolling_graded_permutation import radix_geometry
    from .graded_permutation import estimate_word_arena
    from .affine_coordinates import AffineBudgetExceeded
    from .structural_storage import ProofUnavailable
    if (not (capabilities.get("graded_affine_pull_v1") is True or capabilities.get("rolling_graded_affine_pull_v1") is True) or graph.action_kind!="matrix"
            or explicit_frontier_environment(env) or _ORBIT_BITS_ENV in env or _DIHEDRAL_BITS_ENV in env
            or not inventory or len(devices)!=len(inventory)):
        return None
    if any(type(row.get("free_bytes")) is not int or row["free_bytes"]<0
           or type(row.get("additional_reserve_bytes",0)) is not int
           or row.get("additional_reserve_bytes",0)<0 for row in inventory):return None
    available=sum(max(0,row["free_bytes"]-row.get("additional_reserve_bytes",0)) for row in inventory)

    def history_limit(g,*,allow_one=False):
        # Native nonfixed chart plus immutable rows, counters, sample
        # storage and context guard. This aggregate bound is necessary;
        # actual owner cuts and links are checked after the witness.
        if g.domain>=2**64 or g.ring>=2**31:return 0
        if not witnessed_capacity_stop and available>=(2*g.domain+7)//8:return 0
        n=sum(d<g.ring for d in g.divisors)
        fixed=4*len(g.labels)*n*(n+1)+8+8*_TERMINAL_CAPACITY+_DENSE_CONTEXT_GUARD
        words=sum(max(0,(row["free_bytes"]-row.get("additional_reserve_bytes",0)-fixed)//(4*g.period)) for row in inventory)
        return rolling_history_limit(g,words,allow_one=allow_one)
    try:
        if proof is None:
            proof=compile_rooted_sparse_certificate(graph,deadline)
            if proof is not None:proof=idealize_rooted_certificate(proof,deadline) or proof
        if proof is None or proof.get("source_graph_digest")!=graph.digest():return None
        cert=packed_grade(proof,deadline,rolling_limit=history_limit if capabilities.get("rolling_graded_affine_pull_v1") is True else None,
                          positive_limit=(lambda g:history_limit(g,allow_one=True)) if capabilities.get("rolling_graded_affine_word_v1") is True else None)
        if cert is None:return None
        extra=native_payload(cert,proof)
        if extra is None:return None
    except (AffineBudgetExceeded,ProofUnavailable,MemoryError):return None
    g=cert.grade;domain=g.domain;positive=bool(extra.get("affine_word_witnesses"));rolling=cert.history>1 or positive
    if positive and capabilities.get("rolling_graded_affine_word_v1") is not True:return None
    if not rolling and capabilities.get("graded_affine_pull_v1") is not True:return None
    slots=radix_geometry(cert.history+1) if rolling else 32
    words=(g.class_size+slots-1)//slots
    if available<4*g.period*words or (not witnessed_capacity_stop and available>=(2*domain+7)//8):return None
    n=extra["n"];row_bytes=4*len(extra["rotation_moves"])*n*(n+1)
    def estimate(peers,search_deadline=None):
        return estimate_word_arena(words,4*g.period,row_bytes,domain,32/slots if rolling else 1,inventory,peers,
                                   _TERMINAL_CAPACITY,_DENSE_CONTEXT_GUARD,deadline=search_deadline)
    plan=estimate([[i==j for j in range(len(devices))] for i in range(len(devices))])
    if plan is None and len(devices)>1:
        from .gpu_memory import discover_arena_peers
        edges=discover_arena_peers(devices,env,deadline)
        if edges is None:return None
        plan=estimate([[i==j or edges.get((devices[i],devices[j]))==1 for j in range(len(devices))]
                       for i in range(len(devices))],deadline)
    if plan is None:return None
    from .graded_plane_push import lease
    push=lease(plan,inventory,capabilities.get("graded_affine_push_metadata_bytes",0),row_bytes,
               _DENSE_CONTEXT_GUARD,capabilities.get("graded_affine_compact_push_metadata_bytes",0)) if not rolling and normalize(max_seconds) is None else {}
    if rolling and cert.history>1 and normalize(max_seconds) is None and len(extra["rotation_moves"])<g.class_size:
        marker=capabilities.get("rolling_graded_affine_word_push_metadata_bytes" if positive else "rolling_graded_affine_push_metadata_bytes",0)
        push=lease(plan,inventory,marker,row_bytes,_DENSE_CONTEXT_GUARD,marker)
    rolling_fields=dict(rolling_graded=True,rolling_history=cert.history,rolling_slots=slots) if rolling else {}
    return dict(graded_affine=True,low_bit_bounded_finite=max_seconds is not None,mode="dense",rank_layout="graded_affine_ideal",
                rank_domain=domain,allocated_rank_domain=domain,rotation_shifts=0,
                rotation_full_domain=False,orbit_reachable_states=None,orbit_kind="rolling_graded_affine" if rolling else "graded_affine",
                coordinates=tuple(range(graph.state_elements)),ring_capacity=0,
                max_seconds=normalize(max_seconds),owner_word_ends=plan["owner_word_ends"],graded_plan=plan,**extra,**push,**rolling_fields)


def lifted_tuple_grade_capacity_request(graph,max_seconds,capabilities,env,devices,inventory,
                                        *,deadline,witnessed_capacity_stop=False):
    """A proof-priced capacity arm for actual finite permutation orbits."""
    from dataclasses import replace
    from .rooted_cyclic_grade import rolling_history_limit
    from .memory_admission import explicit_frontier_environment
    from .work_limits import normalize
    from .structural_storage import ProofStorage,ProofUnavailable
    from .lifted_tuple_grade import compile_permutation_grade,compile_graded_digit_machine,machine_witnesses
    from .graded_digit_return import verify_machine_returns
    from .rolling_graded_permutation import radix_geometry
    from .graded_permutation import estimate_word_arena
    if (capabilities.get("lifted_tuple_grade_pull_v1") is not True or graph.action_kind!="permutation"
            or deadline is None or explicit_frontier_environment(env) or _ORBIT_BITS_ENV in env or _DIHEDRAL_BITS_ENV in env
            or not inventory or len(devices)!=len(inventory)):
        return None
    if any(type(row.get("free_bytes")) is not int or row["free_bytes"]<0
           or type(row.get("additional_reserve_bytes",0)) is not int or row.get("additional_reserve_bytes",0)<0
           for row in inventory):return None
    available=sum(max(0,row["free_bytes"]-row.get("additional_reserve_bytes",0)) for row in inventory)
    if not available:return None
    def check():
        if time.monotonic()>=deadline:raise ProofUnavailable("LIFTED_GRADE_DEADLINE")
    check.remaining_seconds=lambda:deadline-time.monotonic()
    prepared_at=time.monotonic()
    can_word=capabilities.get("lifted_tuple_grade_word_v1") is True
    def shorten(g,fixed):
        if not can_word:return None
        old_slots=radix_geometry(g.history+1) or 0
        reserve=fixed+8+8*_TERMINAL_CAPACITY+_DENSE_CONTEXT_GUARD
        words=sum(max(0,(row["free_bytes"]-row.get("additional_reserve_bytes",0)-reserve)//(4*g.period)) for row in inventory)
        limit=min(g.history-1,rolling_history_limit(g,words,allow_one=True,min_slots=old_slots+1))
        return g.shorten_to_capacity(limit,check)
    try:
        # Ordinary arms have refused or a committed run exhausted memory.
        # The existing absolute selection deadline and live host storage
        # are the proof lease; no additional guessed operation threshold.
        storage=ProofStorage(check);chart_receipt={}
        chart=compile_permutation_grade(graph,storage,lease=None,receipt=chart_receipt)
        if chart is None:return None
        g=chart.grade;domain=g.domain
        if domain>=2**64 or g.period>=2**32 or not g.history or len(g.radices)>63:return None
        if not witnessed_capacity_stop and available>=(2*domain+7)//8:return None
        slots=radix_geometry(g.history+1);words=(g.class_size+slots-1)//slots if slots else 0
        # A necessary capacity refusal can justify a smaller positive
        # return certificate before buying the digit transducer.
        base_guard=8+8*_TERMINAL_CAPACITY+_DENSE_CONTEXT_GUARD
        word_capacity=sum(max(0,(row["free_bytes"]-row.get("additional_reserve_bytes",0)-base_guard)//(4*g.period)) for row in inventory)
        if not slots or g.history>=2**32-1 or words>word_capacity:
            shorter=shorten(g,0)
            if shorter is None:return None
            g=shorter;chart=replace(chart,grade=g);slots=radix_geometry(g.history+1)
            words=(g.class_size+slots-1)//slots
        if available<4*g.period*words:return None
        storage.refresh();machine_receipt={}
        machine=compile_graded_digit_machine(g,storage,lease=None,receipt=machine_receipt)
        if machine is None:return None
        storage.refresh()
        storage.fits(storage.tuple_bytes(sum(g.radices)+sum(map(len,g.suffix_counts))+2*len(machine.edges))
                     +storage.tuple_bytes(3*len(machine.levels)+len(machine.starts)+2*len(g.radices)+1))
        payload=machine.native_payload()
        if payload is None:return None
        storage.refresh();return_receipt={}
        if not verify_machine_returns(machine,storage,lease=None,receipt=return_receipt):return None
        check()
        program=tuple(v for key in ("radices","phase_offsets","phases","starts","offsets","levels","shifts","edges")
                      for v in payload[key])
        suffix=payload["suffix"];witnesses=machine_witnesses(machine)
        fixed=4*len(program)+8*len(suffix)
        decoder=chart.decoder_payload();check()
        digest=hashlib.sha256(json.dumps([program,suffix,witnesses],separators=(",",":")).encode()).hexdigest()
        check()
    except (ProofUnavailable,MemoryError,OverflowError):return None
    def estimate(peers,search_deadline=None):
        return estimate_word_arena(words,4*g.period,fixed,domain,32/slots,inventory,peers,
                                   _TERMINAL_CAPACITY,_DENSE_CONTEXT_GUARD,deadline=search_deadline)
    plan=estimate([[i==j for j in range(len(devices))] for i in range(len(devices))])
    peers=None
    if plan is None and len(devices)>1:
        from .gpu_memory import discover_arena_peers
        peers=discover_arena_peers(devices,env,deadline)
        if peers is not None:plan=estimate([[i==j or peers.get((devices[i],devices[j]))==1 for j in range(len(devices))]
                       for i in range(len(devices))],deadline)
    if plan is None and not g.positive_words:
        try:
            shorter=shorten(g,fixed)
            if shorter is not None:
                g=shorter;chart=replace(chart,grade=g);machine=replace(machine,grade=g)
                slots=radix_geometry(g.history+1);words=(g.class_size+slots-1)//slots
                storage.refresh();return_receipt={}
                if not verify_machine_returns(machine,storage,lease=None,receipt=return_receipt):return None
                witnesses=machine_witnesses(machine)
                digest=hashlib.sha256(json.dumps([program,suffix,witnesses],separators=(",",":")).encode()).hexdigest()
                decoder=chart.decoder_payload();plan=estimate([[i==j for j in range(len(devices))] for i in range(len(devices))])
                if plan is None and peers is not None:
                    plan=estimate([[i==j or peers.get((devices[i],devices[j]))==1 for j in range(len(devices))]
                        for i in range(len(devices))],deadline)
        except (ProofUnavailable,MemoryError,OverflowError):return None
    if plan is None or time.monotonic()>=deadline:return None
    push={}
    # Root's expansion has one actual source. If even its edge count
    # is not smaller than neutral-state work, do not purchase a forward
    # proof solely because spare memory exists.
    marker=capabilities.get("lifted_tuple_grade_word_push_metadata_bytes" if g.positive_words else "lifted_tuple_grade_compact_push_metadata_bytes" if g.history==1 else "lifted_tuple_grade_rolling_push_metadata_bytes",0)
    if normalize(max_seconds) is None and type(marker) is int and marker>0 and len(g.labels)<g.class_size:
        from .graded_plane_push import lease
        minimum_forward=4*(len(g.labels)+3*(len(g.radices)+1)+2*sum(g.radices))
        if lease(plan,inventory,marker,minimum_forward,_DENSE_CONTEXT_GUARD,marker):
            try:
                storage.refresh()
                fwd=compile_graded_digit_machine(g,storage,lease=None,direction="forward")
                if fwd is not None:
                    fp=fwd.native_payload()
                    if fp is not None:
                        forward_program=tuple(v for key in ("starts","offsets","levels","shifts","edges") for v in fp[key])
                        offered=lease(plan,inventory,marker,4*len(forward_program),_DENSE_CONTEXT_GUARD,marker)
                        if offered:
                            storage.refresh();pair={}
                            if verify_machine_returns(machine,storage,lease=None,receipt=pair,forward=fwd):
                                push=dict(offered,lifted_forward_program=forward_program,
                                    lifted_forward_states=len(fp["levels"]),lifted_forward_edges=len(fp["edges"])//2,
                                    lifted_pair_work=pair["work"],lifted_pair_nodes=pair["nodes"],
                                    lifted_forward_digest=hashlib.sha256(json.dumps(forward_program,separators=(",",":")).encode()).hexdigest())
            except (ProofUnavailable,MemoryError,OverflowError):
                pass # The independent pure arm has already passed exact admission.
    return dict(lifted_tuple_grade=True,rolling_graded=True,rolling_history=g.history,rolling_slots=slots,
                lifted_period=g.period,lifted_program=program,lifted_suffix=suffix,lifted_witnesses=witnesses,lifted_word_witnesses=bool(g.positive_words),
                lifted_labels=len(payload["starts"]),lifted_states=len(payload["levels"]),
                lifted_edges=len(payload["edges"])//2,lifted_phases=len(payload["phases"]),
                lifted_return_work=return_receipt["work"],lifted_return_nodes=return_receipt["nodes"],
                lifted_compiler_work=chart_receipt["work"]+machine_receipt["work"],
                lifted_metadata_bytes=fixed,lifted_decoder=decoder,lifted_program_digest=digest,
                lifted_prepare_seconds=time.monotonic()-prepared_at,
                low_bit_bounded_finite=max_seconds is not None,mode="dense",rank_layout="lifted_tuple_ordinal",
                rank_domain=domain,allocated_rank_domain=domain,rotation_shifts=0,
                rotation_moves=tuple(() for _ in payload["starts"]),rotation_full_domain=True,
                orbit_reachable_states=domain,orbit_kind="lifted_tuple_grade",n=len(g.radices),
                coordinates=tuple(range(graph.state_elements)),ring_capacity=0,
                max_seconds=normalize(max_seconds),owner_word_ends=plan["owner_word_ends"],graded_plan=plan,**push)


def ternary_sparse_lease(plan,inventory,domain,capabilities,serial):
    """Exact optional owner-local ring lease for an already admitted arena."""
    sparse={}
    if not serial and capabilities.get("ternary_permutation_hybrid_v1") is True:
        active=[i for i,size in enumerate(plan["allocation_bytes"]) if size]
        if len(active)==1:
            i=active[0];id_bytes=8 if domain>2**32 else 4
            reserve=inventory[i].get("additional_reserve_bytes",0)
            slack=max(0,inventory[i]["free_bytes"]-reserve-plan["guarded_bytes"][i])
            entries=max(0,min(domain,(slack-16)//id_bytes))
            if entries:
                sparse=dict(ternary_sparse_entries=entries,ternary_sparse_rank=i,
                            ternary_sparse_id_bytes=id_bytes,ternary_sparse_headroom=reserve+_DENSE_CONTEXT_GUARD)
    # Multiple arena owners use independently bounded, owner-local
    # lists. The native ABI reports its per-peer metadata size.
    metadata=capabilities.get("ternary_permutation_owned_hybrid_metadata_bytes",0)
    active=[i for i,size in enumerate(plan["allocation_bytes"]) if size]
    if not serial and len(active)>1 and type(metadata) is int and metadata>0:
        id_bytes=8 if domain>2**32 else 4
        entries=[0]*len(inventory);headroom=[0]*len(inventory)
        fixed=16+metadata*len(inventory)
        previous=0
        for i,end in enumerate(plan["owner_word_ends"]):
            owned=max(0,min(domain,20*end)-20*previous)
            previous=end
            if i not in active:continue
            reserve=inventory[i].get("additional_reserve_bytes",0)
            slack=max(0,inventory[i]["free_bytes"]-reserve-plan["guarded_bytes"][i])
            entries[i]=max(0,min(owned,(slack-fixed)//id_bytes))
            headroom[i]=reserve+_DENSE_CONTEXT_GUARD
        if any(entries):
            sparse=dict(ternary_sparse_entries_by_rank=entries,ternary_sparse_headroom_by_rank=headroom,
                        ternary_sparse_id_bytes=id_bytes,ternary_sparse_metadata_bytes=metadata)
    return sparse


def ternary_permutation_capacity_request(graph, max_seconds, capabilities, env, devices, inventory,
                                         *, reachable, deadline, native, witnessed_capacity_stop=False):
    """The same capacity-only alternative for inverse-closed multiset actions."""
    from .ternary_permutation import TernaryPermutation
    from .memory_admission import explicit_frontier_environment
    from .process_control import ProfileBudgetExpired
    from .work_limits import normalize
    if (capabilities.get("ternary_permutation_pull_v1") is not True
            or explicit_frontier_environment(env) or _ORBIT_BITS_ENV in env or _DIHEDRAL_BITS_ENV in env
            or not inventory or len(devices)!=len(inventory)):
        return None
    proof=TernaryPermutation.compile(graph)
    if proof is None or not (proof.full_domain or reachable==proof.domain):
        return None
    if any(type(row.get("free_bytes")) is not int or row["free_bytes"]<0
           or type(row.get("additional_reserve_bytes",0)) is not int
           or row.get("additional_reserve_bytes",0)<0 for row in inventory):
        return None
    available=sum(max(0,row["free_bytes"]-row.get("additional_reserve_bytes",0)) for row in inventory)
    if available<4*proof.words or (not witnessed_capacity_stop and available>=(2*proof.domain+7)//8):
        return None
    serial=False
    unknown=[[i==j for j in range(len(devices))] for i in range(len(devices))]
    plan=proof.estimate(inventory,unknown,terminal_capacity=_TERMINAL_CAPACITY,context_guard=_DENSE_CONTEXT_GUARD)
    if plan is None and len(devices)>1:
        try:
            _,library=_frontier_dependency(native,env)
            modes=capabilities.get("ternary_permutation_peer_modes_v1") is True
            probe={"probe_ternary_modes":True} if modes else {"probe_ternary_peers":True}
            peer=_invoke(dict(**probe,probe_abi=True,library=library,devices=devices,max_seconds=None),env,deadline)
        except (FrontierUnavailable,ProfileBudgetExpired,subprocess.TimeoutExpired):
            return None
        atomic=peer.get("atomic_peer_access") or ()
        direct=peer.get("direct_peer_access") or ()
        def estimate(edges,search_deadline=None):
            return proof.estimate(inventory,edges,terminal_capacity=_TERMINAL_CAPACITY,
                                  context_guard=_DENSE_CONTEXT_GUARD,deadline=search_deadline)
        plan=estimate(atomic)
        if plan is None and modes:
            plan=estimate(direct)
        if plan is None and deadline is not None:
            # Search the broader feasible direct-read graph once. Avoid
            # spending the whole proof lease on a narrower atomic graph
            # before checking the exact serial alternative.
            plan=estimate(direct if modes else atomic,deadline)
        if plan is not None:
            active=[i for i,size in enumerate(plan["allocation_bytes"]) if size]
            serial=any(i!=j and (len(atomic)!=len(devices) or len(atomic[i])!=len(devices)
                        or atomic[i][j] is not True) for i in active for j in active)
    if plan is None:return None
    rank_layout="ternary_lex";coordinates=proof.coordinates;moves=proof.moves
    tokens=proof.start_tokens;labels=proof.labels;dihedral={}
    # Reuse an independently found free cyclic/reflection frame. Actual
    # local actions become phase arithmetic; the generic full multiset
    # chart stays available if even the small descriptor does not fit.
    move_bytes=capabilities.get("ternary_permutation_dihedral_move_bytes",0)
    if type(move_bytes) is int and move_bytes>0:
        from .orbit_actions import discover_dihedral_orbit
        orbit=discover_dihedral_orbit(graph)
        if (orbit is not None and orbit.rank_domain==proof.domain
                and orbit.allocated_rank_domain==proof.domain and orbit.local_generators>0
                and len(orbit.coordinates)==len(proof.coordinates) and len(orbit.moves)==len(proof.moves)):
            extra=move_bytes*len(orbit.moves)
            allocation=tuple(size+extra if size else 0 for size in plan["allocation_bytes"])
            guarded=tuple(size+extra if size else 0 for size in plan["guarded_bytes"])
            if all(size<=max(0,row["free_bytes"]-row.get("additional_reserve_bytes",0))
                   for size,row in zip(guarded,inventory)):
                coordinates,moves=orbit.coordinates,orbit.moves
                tokens=orbit.start_tokens if orbit.start_tokens is not None else tuple(range(len(coordinates)))
                labels=orbit.labels if orbit.labels is not None else tuple(graph.start[i] for i in coordinates)
                rank_layout="ternary_dihedral"
                plan=dict(plan,allocation_bytes=allocation,guarded_bytes=guarded)
                dihedral=dict(ternary_dihedral=True,ternary_dihedral_move_bytes=move_bytes,
                              ternary_dihedral_local_generators=orbit.local_generators)
    sparse=ternary_sparse_lease(plan,inventory,proof.domain,capabilities,serial)
    return dict(ternary_permutation=True,low_bit_bounded_finite=max_seconds is not None,n=len(proof.coordinates),mode="dense",
                rank_layout=rank_layout,rank_domain=proof.domain,allocated_rank_domain=proof.domain,
                rotation_moves=moves,rotation_shifts=0,rotation_full_domain=True,
                orbit_reachable_states=proof.domain,orbit_kind="ternary_permutation",
                coordinates=coordinates,start_tokens=tokens,token_labels=labels,
                ring_capacity=0,max_seconds=normalize(max_seconds),owner_word_ends=plan["owner_word_ends"],
                graded_plan=plan,ternary_serial_peer=serial,**sparse,**dihedral)


def _dihedral_owner_plan(request, inventory, *, weighted):
    phases = 2 * request["n"]
    rings = request["allocated_rank_domain"] // phases
    world = len(inventory)
    edges = max(1, len(request["rotation_moves"]) - request["orbit_local_generators"])
    payload_bytes = 8 if math.factorial(request["n"]) > _ABSENT else 4
    budgets = tuple(max(0, item["free_bytes"] - item.get("additional_reserve_bytes", 0)) for item in inventory)
    base_guard = _arena_requirement(phases, rings, edges, payload_bytes, world, request.get("dihedral_bits", 3))
    group_bytes=(request.get("dihedral_conjugate_geometry") or {}).get("device_bytes",0) if request.get("dihedral_conjugate_batch") else 0
    def guarded_bytes(count):return base_guard(count)+group_bytes
    boundaries = tuple(index * rings // world for index in range(world + 1))
    counts = tuple(end - begin for begin, end in zip(boundaries, boundaries[1:]))
    if any(guarded_bytes(count) > budget for count, budget in zip(counts, budgets)):
        if not weighted:
            raise FrontierUnavailable("DIHEDRAL_FRONTIER_VRAM: equal owner intervals exceed a rank's usable VRAM")
        capacities = []
        for budget in budgets:
            if budget < guarded_bytes(0):
                raise FrontierUnavailable("DIHEDRAL_FRONTIER_VRAM: a rank cannot reserve the CUDA context guard")
            # A partial owner needs a receive slot. The unique full
            # owner needs none, so feasibility may jump at the endpoint.
            low, high = 0, rings - 1
            while low < high:
                middle = (low + high + 1) // 2
                if guarded_bytes(middle) <= budget:
                    low = middle
                else:
                    high = middle - 1
            capacities.append(low)
        if sum(capacities) < rings:
            # No split works. Only the all-on-one endpoint remains.
            owner = max(range(world), key=budgets.__getitem__)
            if guarded_bytes(rings) > budgets[owner]:
                raise FrontierUnavailable("DIHEDRAL_FRONTIER_VRAM: insufficient aggregate capacity for all exact orbit intervals")
            capacities = [rings if rank == owner else 0 for rank in range(world)]
        low, high = 0, max(capacities)
        while low < high:
            middle = (low + high) // 2
            if sum(min(capacity, middle) for capacity in capacities) >= rings:
                high = middle
            else:
                low = middle + 1
        # Fill up to the preceding water level, then give one more
        # ring to each eligible rank until the exact remainder is gone.
        # Minimality of low guarantees enough such ranks.
        base = [min(capacity, low - 1) for capacity in capacities]
        remaining = rings - sum(base)
        ends = [0]
        for count, capacity in zip(base, capacities):
            extra = int(remaining > 0 and count < capacity)
            ends.append(ends[-1] + count + extra)
            remaining -= extra
        counts = tuple(end - begin for begin, end in zip(ends, ends[1:]))
        boundaries = tuple(ends)
    return boundaries[1:], tuple(guarded_bytes(count) for count in counts)


def admit_frontier(graph, native, env, devices, request, inventory, *, deadline=None, v2_available=False,
                   memory_preset="balanced", dihedral_modes=0):
    """Admit an exact local orbit ABI and its full per-rank memory geometry."""
    if (not 1 <= len(devices) <= _MAX_DEVICES or len(set(devices)) != len(devices)
            or any(type(device) is not int or not 0 <= device < _ABSENT for device in devices)):
        raise FrontierUnavailable("DIHEDRAL_FRONTIER_TOPOLOGY: expected distinct CUDA devices visible in one process")
    if not inventory or len(inventory) != len(devices) or any(type(row.get("free_bytes")) is not int for row in inventory):
        raise FrontierUnavailable("DIHEDRAL_FRONTIER_INVENTORY_UNAVAILABLE: missing live per-device VRAM")
    explicit = env.get(_DIHEDRAL_BITS_ENV, env.get(_ORBIT_BITS_ENV))
    if explicit is not None and explicit not in _ORBIT_WIDTH_OPTIONS:
        raise FrontierUnavailable("Orbit status width must be 2 through 8 or packed3")
    widths = ((_ORBIT_WIDTH_OPTIONS[explicit],) if explicit is not None else
              (2, 3) if memory_preset == "maxmemory" else (3, 2))
    needs_antipodal = request.get("start_tokens") is not None and request["n"] % 2 == 0
    if v2_available and not needs_antipodal and not request.get("block_candidate"):
        # key-info already loaded and queried this CUDA library. The actual
        # traversal verifies the selected ABI again before it allocates.
        abi = 2
    else:
        _, library = _frontier_dependency(native, env)
        probe = _invoke(dict(request, library=library, devices=devices, probe_abi=True), env, deadline)
        abi, dihedral_modes = probe["dihedral_abi"], probe.get("dihedral_modes", 0)
        blocks = request.get("block_candidate")
        if blocks and probe.get("block_codec") and abi == 2:
            domain = request["orbit_reachable_states"]
            request = dict(request, rank_layout="dihedral_blocks", block_codec=blocks,
                           start_tokens=blocks["start_tokens"], token_labels=blocks["token_labels"],
                           ambient_rank_domain=request["rank_domain"], rank_domain=domain,
                           allocated_rank_domain=domain, rotation_full_domain=True)
    # Preserve the modes from the exact library used for admission.
    # A shape-specific ABI probe supersedes the general capability summary.
    if env.get(_DIHEDRAL_CONJUGATE_ENV,"")[:1]=="1":
        geometry=dihedral_conjugate_geometry(request)
        if geometry is not None:
            request=dict(request,dihedral_conjugate_batch=True,dihedral_conjugate_geometry=geometry)
    return _admit_widths(dict(request, dihedral_modes=dihedral_modes), inventory, widths, abi, dihedral_modes)


def _admit_widths(request, inventory, widths, abi, dihedral_modes):
    last_refusal = None
    for bits in widths:
        if bits != 3 and (abi < 2 or not ((dihedral_modes or 0) & _ORBIT_MODES[bits])):
            last_refusal = last_refusal or FrontierUnavailable(
                f"DIHEDRAL_FRONTIER_NATIVE_ABI_UNAVAILABLE: {bits}-bit arena is unavailable")
            continue
        candidate = dict(request, dihedral_bits=bits)
        try:
            ends, required = _dihedral_owner_plan(candidate, inventory, weighted=abi >= 2)
        except FrontierUnavailable as error:
            last_refusal = error
            continue
        return dict(candidate, owner_ends=ends, guarded_minimum_bytes_by_rank=required, dihedral_abi=abi)
    raise last_refusal


def admitted_live_domains(candidates, requests):
    """Certify eligibility for live continuation without scheduling a probe."""
    domains = {}
    for key in candidates:
        spec = requests.get(key, {})
        domain = spec.get("rank_domain")
        reachable = domain if spec.get("rotation_full_domain") is True else spec.get("orbit_reachable_states")
        if (type(reachable) is int and type(domain) is int and 0 < reachable <= domain
                and spec.get("allocated_rank_domain") == domain and spec.get("dihedral_abi") == 2
                and spec.get("owner_ends") and spec.get("guarded_minimum_bytes_by_rank")):
            domains[key] = reachable
    return domains


def order_live_arenas(domains, requests):
    """Stable Pareto opening for alternative encodings on the same ranks.

    A smaller guarded footprint does not imply a faster kernel. Keep every
    admitted choice for measurement, including dominated storage points.
    Compare only starts with the same rank space and owner units.
    """
    if len(domains) < 2:
        return domains
    costs = {}
    reference = requests[next(iter(domains))]
    for key in domains:
        spec = requests[key]
        if any(spec.get(field) != reference.get(field) for field in (
                "rank_domain", "rank_layout", "coordinates", "n", "orbit_kind")):
            return domains
        ends = spec["owner_ends"]
        need = spec["guarded_minimum_bytes_by_rank"]
        if not ends or len(ends) != len(need) or len(ends) != len(reference["owner_ends"]):
            return domains
        sizes = [end - begin for begin, end in zip((0, *ends), ends)]
        if min(sizes) < 0 or ends[-1] != reference["owner_ends"][-1]:
            return domains
        costs[key] = (max(sizes), *need)

    def dominated(key):
        current = costs[key]
        return any(other != current and all(a <= b for a, b in zip(other, current))
                   for other in costs.values())

    return {key: domains[key] for key in sorted(domains, key=dominated)}


def prioritize_dihedral_capacity(candidates, requests, preset, env):
    """Screen the admitted packed arena and its ordinary peer before tuning variants."""
    if preset != "maxmemory" or _DIHEDRAL_BITS_ENV in env or _ORBIT_BITS_ENV in env:
        return candidates
    # The first slot anchors the timing and memory comparison. Keep it even
    # if it is neither orbit plan. Only reorder plans that passed live admission.
    arenas = [key for key in candidates if "dihedral_bits" in requests.get(key, {})
              and requests[key].get("guarded_minimum_bytes_by_rank")]
    if not arenas:
        return candidates

    def footprint(key):
        required = requests[key]["guarded_minimum_bytes_by_rank"]
        return max(required), sum(required)

    packed = min(arenas, key=footprint)
    early = [candidates[0], packed]
    # The separate three-plane representation is the throughput control.
    control = next((key for key in arenas if requests[key]["dihedral_bits"] == 3
                    and requests[key].get("coordinates") == requests[packed].get("coordinates")), None)
    if control is not None:
        early.append(control)
    return list(dict.fromkeys((*early, *candidates)))


def dihedral_storage_candidates(graph, native, env, devices, orbit, inventory, modes, deadline):
    if _DIHEDRAL_BITS_ENV in env or _ORBIT_BITS_ENV in env or orbit.get("dihedral_abi") != 2:
        return
    modes = orbit.get("dihedral_modes", modes)
    for width, flag in _ORBIT_MODES.items():
        if width == orbit["dihedral_bits"] or flag and not (modes & flag):
            continue
        try:
            # Same ABI, codec and inventory as the admitted parent. Storage
            # changes require a new per-rank fit, not another loader process.
            yield _admit_widths(orbit, inventory, (width,), orbit["dihedral_abi"], modes)
        except FrontierUnavailable:
            continue


def _dihedral_rank_edit_capability(request):
    layout=request.get("rank_layout")
    # At least two middle digits for distinct rank edits, or two
    # nonanchor tokens for a multiset edit (equal tokens are a no-op).
    if layout=="dihedral_permutations" and request.get("n",0)>=5:
        return "dihedral_adjacent_rank_v1"
    if layout=="dihedral_multiset" and request.get("n",0)>=4:
        return "dihedral_multiset_adjacent_rank_v1"
    return None


def dihedral_rank_edit_requests(request,capabilities,env):
    """One matched decoded contrast; other arena widths keep their
    ordinary default. The common prefix selector prices the actual pilot.
    """
    capability=_dihedral_rank_edit_capability(request)
    if (not capability or not request.get("rotation_adjacent_moves")
            or capabilities.get(capability) is not True):
        return request,None
    override=env.get("MGBFS_ORBIT_DIRECT_STEPS")
    primary=dict(request,dihedral_rank_edit_supported=True,
                 dihedral_rank_edit_capability=capability,
                 rotation_direct_steps=override is None or not override.startswith("0"))
    # Only the distinct chart has fixed geometric eligibility across
    # every ring. Multiset frame/anchor and cost conditions depend on
    # the particular word; do not report a fictitious uniform coverage.
    if capability=="dihedral_adjacent_rank_v1":
        primary["dihedral_rank_edit_phases_per_adjacent_label"]=2*(request["n"]-4)
    contrast=None if override is not None else dict(primary,rotation_direct_steps=False)
    return primary,contrast


def storage_candidates(requests, preset, env, *, explore=False):
    for request in requests:
        if (_ORBIT_BITS_ENV in env or "arena" in request or
                request.get("orbit_kind") == "dihedral" or request["mode"] != "dense"):
            yield request
            continue
        packed = dict(request, orbit_storage_bits=2)
        yield from (packed, request) if preset == "maxmemory" else (request, packed)
        if explore:
            for bits in ("packed3", 4, 5, 6, 7, 8):
                yield dict(request, orbit_storage_bits=bits)


def rotation_execution_candidates(graph, max_seconds, preset, env):
    requests = automatic_requests(graph, max_seconds, env, explore_coordinates=True)
    candidates = {}
    from itertools import zip_longest
    streams = [storage_candidates((item,), preset, env, explore=True) for item in requests]
    for ordinal, variants in enumerate(zip_longest(*streams)):
        for index, request in enumerate(variants):
            if request is None:
                continue
            decode = request.get("rotation_adjacent_moves") and "MGBFS_ORBIT_DIRECT_STEPS" not in env
            # Keep the original key for the preset’s default decoded variant.
            width = request.get("orbit_storage_bits", 3)
            key = f"rotation_dense_{index}_{width}bit"
            candidates[key] = request
            if decode:
                alias = f"{key}_decoded" if ordinal else f"rotation_dense_{index}_decoded"
                candidates[alias] = dict(request, rotation_direct_steps=False)
    return candidates


def _arena_flags(library, symbol="mgbfs_topspin_arena_modes_v1"):
    modes = getattr(library, symbol, None)
    if modes is None:
        return 0
    modes.argtypes = []
    modes.restype = ct.c_uint32
    return modes()


def _certified_reachability(request):
    """Only a separately established orbit size can price a live completion."""
    reachable = request.get("orbit_reachable_states")
    if request.get("rotation_full_domain") is True:
        if reachable is not None and reachable != request["rank_domain"]:
            raise RuntimeError("ORBIT_REACHABILITY_MISMATCH")
        reachable = request["rank_domain"]
    if reachable is not None and (type(reachable) is not int or not 0 < reachable <= request["rank_domain"]):
        raise RuntimeError("ORBIT_REACHABILITY_MISMATCH")
    return reachable


def _pilot_progress(raw):
    """Decode only complete worker markers, never promote partial results."""
    if isinstance(raw, bytes):
        raw = raw.decode("ascii", errors="ignore")
    result = {"pilot_last_event": "DISPATCH"}
    for line in (raw or "").split("\n")[:-1]:
        fields = line.split()
        if len(fields) != 4 or fields[0] != "MGBFS_PROGRESS":
            continue
        _, event, elapsed, count = fields
        if event not in ("READY", "LAYER", "RETURNED"):
            continue
        try:
            elapsed, count = float(elapsed), int(count)
        except ValueError:
            continue
        if not math.isfinite(elapsed) or elapsed < 0 or count < 0:
            continue
        result["pilot_last_event"] = event
        result["pilot_" + event.lower() + "_seconds"] = elapsed
        if event == "LAYER" and count:
            result["pilot_observed_depth"] = count - 1
            result.setdefault("pilot_first_commit_seconds", elapsed)
    return result


def _native_call(request):
    try:
        library = ct.CDLL(request["library"])
    except OSError as error:
        raise FrontierUnavailable("TOPSPIN_FRONTIER_NATIVE_ABI_UNAVAILABLE: rebuild the CUDA library") from error
    if request.get("lifted_tuple_grade") or request.get("graded_permutation") or request.get("graded_affine") or request.get("ternary_permutation") or request.get("probe_ternary_peers") or request.get("probe_ternary_modes"):
        if __package__:
            from .graded_permutation_native import native_call
        else:
            from graded_permutation_native import native_call
        return native_call(request,library,_Result,_Cancel,_TERMINAL_CAPACITY,_LAYER_CAPACITY)
    u32, u64 = ct.c_uint32, ct.c_uint64
    moves = request.get("rotation_moves")
    action_types = [u32]
    action = [request["n"]]
    rotation_types, rotation_args = [], []
    profiled = getattr(library, "mgbfs_orbit_traverse_profile_v1", None)
    committed = rank_storage = permutations = start_tokens = owner_ends = None
    rank_edit=False
    stop_at_commit = profiled is not None and "pilot_layers" in request
    # Only the profiled ABI exposes committed counts, clocks and placement.
    # Retain the original stop for older libraries and explicit depth calls.
    checkpoint = (request.get("live_budget") or {}).get("commit_layers")
    if checkpoint is not None:
        if (not stop_at_commit or request.get("pilot_soft_deadline") is None
                or checkpoint != request["pilot_layers"] or not 0 < checkpoint < _LAYER_CAPACITY):
            request = dict(request, live_budget=None)
            checkpoint = None
        else:
            request = dict(request, pilot_layers=_LAYER_CAPACITY)
    stopped_at_checkpoint = False
    if moves is None:
        function = getattr(library, "mgbfs_topspin_traverse_v3", None)
        action_types.append(u32)
        action.append(request["k"])
    else:
        orbit = request.get("orbit_kind", "rotation")
        if orbit == "dihedral":
            function, abi = _dihedral_function(library, request)
            rank_capability=_dihedral_rank_edit_capability(request)
            rank_edit=getattr(library,"mgbfs_"+rank_capability,None) if rank_capability else None
            if rank_edit is not None:
                rank_edit.argtypes=[];rank_edit.restype=u32
                rank_edit=rank_edit()==1
            else:rank_edit=False
            if request.get("dihedral_rank_edit_supported") and (
                    not rank_edit or request.get("dihedral_rank_edit_capability",rank_capability)!=rank_capability):
                raise FrontierUnavailable("DIHEDRAL_ADJACENT_RANK_ABI_CHANGED")
            if request.get("dihedral_conjugate_batch"):
                marker=getattr(library,"mgbfs_dihedral_conjugate_batch_v1",None)
                if marker is None or not hasattr(library,"mgbfs_dihedral_conjugate_groups_stats_v1"):
                    raise FrontierUnavailable("DIHEDRAL_CONJUGATE_BATCH_ABI_CHANGED")
                marker.argtypes=[];marker.restype=u32
                if marker()!=1:raise FrontierUnavailable("DIHEDRAL_CONJUGATE_BATCH_ABI_CHANGED")
            if request.get("probe_abi"):
                return {"dihedral_abi": abi, "dihedral_modes": _arena_flags(library) if abi >= 2 else 0,
                        "block_codec": hasattr(library, "mgbfs_dihedral_blocks_v1")}
            if abi < request.get("dihedral_abi", 1):
                raise FrontierUnavailable("DIHEDRAL_FRONTIER_NATIVE_ABI_UNAVAILABLE: live library changed after planning")
        else:
            function = getattr(library, "mgbfs_rotation_traverse_v1", None)
        if function is None and profiled is None:
            raise FrontierUnavailable(f"{orbit.upper()}_FRONTIER_NATIVE_ABI_UNAVAILABLE: rebuild the CUDA library")
        permutations = (u32 * (len(moves) * request["n"]))(*(source for row in moves for source in row))
        rotation_types = [ct.POINTER(u32), u32]
        rotation_args = [permutations, len(moves)]
        if orbit == "dihedral":
            tokens = request.get("start_tokens")
            if tokens is not None or abi >= 2:
                rotation_types.append(ct.POINTER(u32))
                start_tokens = None if tokens is None else (u32 * len(tokens))(*tokens)
                rotation_args.append(start_tokens)
            if abi >= 2:
                ends = request.get("owner_ends")
                owner_ends = None if ends is None else (u64 * len(ends))(*ends)
                if profiled is None:
                    committed = (u64 * request.get("pilot_layers", _LAYER_CAPACITY))()
                    rotation_types.extend((ct.POINTER(u64), ct.POINTER(u64)))
                    rotation_args.extend((owner_ends, committed))
                    if request.get("block_codec"):
                        rotation_types.append(u32)
                        rotation_args.append(request["block_codec"]["stride"])
    if profiled is not None:
        # The common ABI retains the existing action validation and metrics.
        # Its clocks cover all codecs and stop at the same published prefix.
        function = profiled
        action_types, action = [u32, u32], [request["n"], request.get("k", 1)]
        committed = (u64 * request.get("pilot_layers", _LAYER_CAPACITY))()
        rank_storage = (_OrbitRank * len(request["devices"]))()
        rotation_types = [ct.POINTER(u32), u32, u32, ct.POINTER(u32), ct.POINTER(u64), u32,
                          ct.POINTER(u64), ct.POINTER(_OrbitRank), u32]
        rotation_args = [permutations, len(moves) if moves is not None else 0,
                         int(request.get("orbit_kind") == "dihedral"), start_tokens, owner_ends,
                         (request.get("block_codec") or {}).get("stride", 0),
                         committed, rank_storage, int(stop_at_commit)]
    v3 = function is not None
    if not v3:
        function = getattr(library, "mgbfs_topspin_traverse_v2", None)
    arena = request.get("arena")
    mode = _MODES[request["mode"]] if arena is None else _ARENA_MODES[arena]
    if request.get("orbit_kind") == "dihedral":
        bits = request.get("dihedral_bits", 3)
        mode = _ORBIT_MODES[bits]
        if mode and (abi < 2 or not (_arena_flags(library) & mode)):
            raise FrontierUnavailable(f"DIHEDRAL_FRONTIER_NATIVE_ABI_UNAVAILABLE: {bits}-bit arena is unavailable")
    elif request.get("orbit_storage_bits", 3) != 3:
        bits = request["orbit_storage_bits"]
        mode = _ORBIT_MODES[bits]
        if function is None or not (_arena_flags(library, "mgbfs_orbit_packed_modes_v1") & mode):
            raise FrontierUnavailable(f"ORBIT_FRONTIER_NATIVE_ABI_UNAVAILABLE: {bits}-bit arena is unavailable")
    if arena is not None:
        if function is None or not (_arena_flags(library) & mode):
            raise FrontierUnavailable(f"TOPSPIN_FRONTIER_NATIVE_ABI_UNAVAILABLE: rebuild CUDA library for {arena}")
    terminal_id = u64
    if function is None:
        if request["n"] in _LEGACY_DEGREES and request["k"] == 4:
            function = getattr(library, "mgbfs_topspin_traverse_v1", None)
        if function is None:
            raise FrontierUnavailable("TOPSPIN_FRONTIER_NATIVE_ABI_UNAVAILABLE: rebuild the CUDA library")
        terminal_id = u32
    devices = (u32 * len(request["devices"]))(*request["devices"])
    metrics = ()
    metric_types = []
    if v3:
        # V3 appends full per-device metrics to the V2 signature.
        allocated, used = (u64 * len(devices))(), (u64 * len(devices))()
        metrics = (allocated, used, len(devices))
        metric_types = [ct.POINTER(u64), ct.POINTER(u64), u32]
    elif len(devices) > 2 or request["n"] == 18 and len(devices) != 2:
        raise FrontierUnavailable("TOPSPIN_FRONTIER_NATIVE_ABI_UNAVAILABLE: rank count requires CUDA V3")
    function.argtypes = [*action_types, u32, ct.POINTER(u32), u32, u32, u32,
                         ct.POINTER(u64), u32, ct.POINTER(terminal_id), ct.POINTER(terminal_id), u32,
                         ct.POINTER(_Result), _Cancel, ct.c_void_p, ct.c_char_p, ct.c_size_t, *metric_types,
                         *rotation_types]
    function.restype = ct.c_int

    layers = (u64 * request.get("pilot_layers", _LAYER_CAPACITY))()
    previous = (terminal_id * _TERMINAL_CAPACITY)()
    terminal = (terminal_id * _TERMINAL_CAPACITY)()
    result = _Result()
    error = ct.create_string_buffer(4096)
    seconds = request["max_seconds"]
    # The isolated worker shares the coordinator's host monotonic clock.
    # Keep startup and selection inside the original work window.
    deadline = request.get("work_deadline")
    pilot_end = request.get("pilot_soft_deadline")
    reserve = None
    if pilot_end is not None and "pilot_dispatch" in request:
        # The isolated child has no measured exit cost on first entry.
        # Use this call's process handoff and loader time as a proxy.
        # The parent always enforces the original absolute deadline.
        reserve = max(0., time.monotonic() - request["pilot_dispatch"])
        pilot_end -= reserve
    live = request.get("live_budget") if pilot_end is not None else None
    decision = None
    pending_layer = None
    last_commit = 0
    last_wall = None
    if live:
        reachable = _certified_reachability(request)
        hard_end = pilot_end
        pilot_end = min(hard_end, live["observe"])
        if __package__:
            from .pilot_value import completion_retry
        else:
            from pilot_value import completion_retry

    read_peers = getattr(library, "mgbfs_orbit_peer_bytes_v1", None)
    world = len(devices)
    if read_peers is not None:
        read_peers.argtypes = [ct.POINTER(ct.c_uint64), ct.c_uint32]
        read_peers.restype = ct.c_uint32

    def snapshot():
        if read_peers is None:
            return None
        payload = (ct.c_uint64 * (world * world))()
        if (read_peers(payload, world) == world and sum(payload) == result.sent_bytes
                and not any(payload[i * world + i] for i in range(world))):
            return [payload[i:i+world] for i in range(0, len(payload), world)]
        return None

    dispatch = request.get("progress_dispatch")
    marked = 0

    def mark(event, count):
        if dispatch is not None:
            try:
                os.write(2, f"\nMGBFS_PROGRESS {event} {time.monotonic()-dispatch} {count}\n".encode())
            except OSError:
                pass  # Missing telemetry cannot invalidate the traversal.

    previous_payload = None
    sample_at = (checkpoint or len(layers)) - 1
    capture = stop_at_commit and world > 1 and read_peers is not None

    @_Cancel
    def cancel(_):
        nonlocal capture, previous_payload, marked
        if dispatch is not None and result.layer_count > marked:
            marked = result.layer_count
            mark('LAYER', marked)
        # Only the first callback at this depth precedes all tile work.
        if capture and result.layer_count == sample_at:
            capture = False
            try:
                previous_payload = snapshot()
            except Exception:
                previous_payload = None
        nonlocal deadline, pilot_end, live, decision, pending_layer, last_commit, last_wall, stopped_at_checkpoint
        now = time.monotonic()
        # The native loop polls both on commit and inside a tile. Work in
        # an unfinished layer cannot be credited as a saved prefix.
        fresh = live and result.layer_count > last_commit
        if fresh:
            last_commit = result.layer_count
            last_wall = now - live["start"]
        # Tile-level cancellation polls can repeat at the same layer.
        # Only a newly committed layer supplies the second observation.
        if pending_layer is not None and result.layer_count > pending_layer:
            elapsed_ns = committed[pending_layer] - committed[pending_layer - 1]
            pending_layer = None
            decision["next_layer_seconds"] = elapsed_ns / 1e9
            if not (0 < elapsed_ns and decision["next_layer_min_seconds"] <= elapsed_ns / 1e9
                    <= decision["next_layer_limit_seconds"]):
                decision["followup"] = "STOP"
                return 1
            decision["followup"] = "EXTEND" if now < pilot_end else "DEADLINE"
        at_checkpoint = checkpoint is not None and fresh and result.layer_count == checkpoint
        if live and (now >= pilot_end or at_checkpoint):
            # The native callback runs synchronously after a committed
            # layer. Never let a Python exception cross the ctypes ABI.
            config, live = live, None
            try:
                count = result.layer_count
                if (last_wall is not None and committed is not None and count <= len(layers)
                        and reachable is not None and config["domain"] == reachable
                        and result.states == sum(layers[:count])):
                    diagnostics = {}
                    decision = completion_retry(
                        layers[:count], [t / 1e9 for t in committed[:count]], config["domain"],
                        last_wall, hard_end - now, config["screening_cost"], live=True,
                        diagnostics=diagnostics, observe=bool(fresh),
                        diameter_bound=config.get("diameter_bound"))
                    if decision:
                        pilot_end = min(hard_end, now + decision["seconds"])
                        if decision["decision"] == "CHECK_NEXT_LAYER":
                            pending_layer = count
                    else:
                        decision = diagnostics
                    decision["layer_count"] = count
                    decision["at_commit"] = bool(fresh)
                    decision["return_reserve_seconds"] = reserve
                else:
                    decision = dict(decision="INVALID_COMMIT_EVIDENCE", layer_count=count)
            except Exception as error:
                decision = {"error": type(error).__name__}
                return 1
            if at_checkpoint and decision.get("decision") not in ("CHECK_NEXT_LAYER", "EXTEND"):
                stopped_at_checkpoint = True
                return 1
            now = time.monotonic()
        if pilot_end is not None and now >= pilot_end:
            return 1
        if deadline is None:
            if seconds is None:
                return 0
            deadline = now + seconds
        return int(now >= deadline)

    mark('READY', 0)
    code = function(*action, mode, devices, len(devices), 0,
                    request["ring_capacity"], layers, len(layers), previous, terminal, len(terminal),
                    ct.byref(result), cancel, None, error, len(error), *metrics, *rotation_args)
    mark('RETURNED', result.layer_count)
    if code:
        message = error.value.decode(errors="replace")
        if message.startswith(("TOPSPIN_DENSE_RANK_ADMISSION", "TOPSPIN_DEVICE_CAPACITY",
                               "TOPSPIN_PINNED_TRANSPORT_ADMISSION", "unavailable TopSpin CUDA device")) or (
                "out of memory" in message.lower() and message.startswith(
                    ("cudaMalloc", "cudaHostAlloc", "cudaFree(nullptr)", "cudaStreamCreateWithFlags"))):
            raise FrontierUnavailable(message)
        raise RuntimeError(f"TOPSPIN_FRONTIER_NATIVE_FAILURE {code}: {message}")
    if result.layer_count > len(layers):
        raise RuntimeError("TOPSPIN_FRONTIER_INVALID_LAYER_COUNT")

    def ids(values, count):
        if count == _ABSENT:
            return None
        if count > len(values):
            raise RuntimeError("TOPSPIN_FRONTIER_INVALID_EVIDENCE_COUNT")
        return values[:count]

    peer_bytes = snapshot()
    last_peer_bytes = None
    if (previous_payload is not None and peer_bytes is not None
            and result.layer_count == sample_at + 1):
        last_peer_bytes = [[x-y for x, y in zip(row, old)]
                           for row, old in zip(peer_bytes, previous_payload)]
        if any(x < 0 for row in last_peer_bytes for x in row):
            last_peer_bytes = None

    width_choice = None
    read_width = getattr(library, "mgbfs_orbit_width_stats_v1", None)
    if read_width is not None:
        counters = (ct.c_uint64 * 4)()
        read_width.argtypes = [ct.POINTER(ct.c_uint64)]
        read_width.restype = None
        read_width(counters)
        width_choice = dict(zip(("sampled_tiles", "completed_comparisons", "promoted_layers",
                                 "deployed_wide_tiles"), counters))

    conjugate_stats=None
    conjugate_read=getattr(library,"mgbfs_dihedral_conjugate_groups_stats_v1",None)
    if conjugate_read is not None and request.get("orbit_kind")=="dihedral":
        counts=(ct.c_uint32*2)()
        conjugate_read.argtypes=[ct.POINTER(ct.c_uint32)]
        conjugate_read.restype=None
        conjugate_read(counts)
        conjugate_stats=dict(pair_count=counts[0],unique_groups=counts[1])
    if request.get("dihedral_conjugate_batch"):
        expected=request["dihedral_conjugate_geometry"]
        if conjugate_stats!={k:expected[k] for k in ("pair_count","unique_groups")}:
            raise RuntimeError("DIHEDRAL_CONJUGATE_BATCH_RECEIPT")
    elif conjugate_stats is not None and not os.environ.get(_DIHEDRAL_CONJUGATE_ENV,"")[:1]=="1":
        if conjugate_stats!={"pair_count":0,"unique_groups":0}:
            raise RuntimeError("DIHEDRAL_CONJUGATE_BATCH_UNEXPECTED")
    return {"dihedral_conjugate_groups":conjugate_stats,"dihedral_rank_edit_enabled": bool(rank_edit and _dihedral_rank_edit_capability(request)
            and request.get("rotation_adjacent_moves")
            and os.environ.get("MGBFS_ORBIT_DIRECT_STEPS","1")[:1]!="0"),
            "last_peer_bytes": last_peer_bytes, "peer_bytes": peer_bytes, "width_choice": width_choice, "layers": layers[:result.layer_count], "status": result.status, "states": result.states,
            "live_decision": decision,
            "layer_committed_seconds": None if committed is None else [value / 1e9 for value in committed[:result.layer_count]],
            "layer_limit_at_commit": stop_at_commit, "stopped_at_checkpoint": stopped_at_checkpoint,
            "rank_storage": None if rank_storage is None else [
                {name: getattr(entry, name) for name, _ in _OrbitRank._fields_} for entry in rank_storage],
            "wall_ns": result.wall_ns, "frontier_peak_bytes": result.frontier_peak_bytes,
            "allocated_bytes": allocated[:] if metrics else result.allocated_bytes[:len(devices)],
            "sampled_used_bytes": used[:] if metrics else result.sampled_used_bytes[:len(devices)],
            "sent_bytes": result.sent_bytes, "sent_messages": result.sent_messages,
            "previous_ids": ids(previous, result.penultimate_count),
            "terminal_ids": ids(terminal, result.terminal_count)}


def _invoke(request, env, pilot_deadline=None):
    from .process_control import ProfileBudgetExpired, run

    # An isolated process uses the same loader environment as the native CLI.
    # A native failure or hard timeout leaves the session's other workers intact.
    seconds = request["max_seconds"]
    with tempfile.TemporaryDirectory(prefix="mgbfs-topspin-") as directory:
        receipt = Path(directory) / "native.json"
        command = [sys.executable, os.fspath(Path(__file__).resolve()), os.fspath(receipt)]
        if pilot_deadline is not None and not request.get("probe_abi"):
            dispatched = time.monotonic()
            request = dict(request, pilot_soft_deadline=pilot_deadline, pilot_dispatch=dispatched,
                           progress_dispatch=dispatched)
        kwargs = {"env": env, "input": json.dumps(request), "text": True, "capture_output": True}
        if pilot_deadline is None:
            if request.get("work_deadline") is not None:
                seconds = request["work_deadline"] - time.monotonic()
                if seconds <= 0:
                    raise TimeoutError("WORK_DEADLINE")
            process = run(command, timeout=None if seconds is None else seconds + 180, **kwargs)
        else:
            remaining = pilot_deadline - time.monotonic()
            if remaining <= 0:
                raise ProfileBudgetExpired("AUTOTUNE_STARTUP_DEADLINE")
            try:
                process = subprocess.run(command, timeout=remaining, **kwargs)
            except subprocess.TimeoutExpired as error:
                failure = ProfileBudgetExpired("AUTOTUNE_STARTUP_DEADLINE")
                failure.pilot_progress = _pilot_progress(error.stderr)
                raise failure from error
        if process.returncode:
            raise RuntimeError((process.stderr or process.stdout)[-4000:].strip()
                               or f"TOPSPIN_FRONTIER_WORKER_FAILED: exit {process.returncode}")
        payload = json.loads(receipt.read_bytes())
        if "unavailable" in payload:
            raise FrontierUnavailable(payload["unavailable"])
        return payload


def _unrank(rank, alphabet):
    remaining = list(alphabet)
    digits = []
    parity = 0
    for places in range(len(remaining) - 1, -1, -1):
        index, rank = divmod(rank, math.factorial(places))
        parity ^= index & 1
        digits.append(remaining.pop(index))
    return digits, parity


def _decode_ids(ids, count, labels, rank_layout, rank_domain, request=None):
    if ids is None:
        return []
    n = len(labels)
    if (len(ids) != count or len(set(ids)) != count
            or any(type(value) is not int or not 0 <= value < rank_domain for value in ids)):
        raise RuntimeError("TOPSPIN_FRONTIER_INVALID_TERMINAL_IDS")
    states = []
    for identifier in ids:
        if rank_layout == "lifted_tuple_ordinal":
            from .lifted_tuple_grade import decode_lifted_ordinal
            states.append(decode_lifted_ordinal(request["lifted_decoder"],identifier))
            continue
        if rank_layout == "graded_affine_ideal":
            q=request["affine_modulus"];z=[]
            for d in request["affine_divisors"]:
                identifier,x=divmod(identifier,q//d);z.append(x*d)
            if identifier:raise RuntimeError("GRADED_AFFINE_ORDINAL")
            states.append([(b+sum(a*z[j] for j,a in row))%q for b,row in
                           zip(request["affine_origin"],request["affine_decoder"])])
            continue
        if rank_layout == "graded_lex":
            state,_ = _unrank(identifier,labels)
            states.append(state)
            continue
        if rank_layout == "ternary_dihedral":
            from .orbit_actions import decode_dihedral_multiset_id
            states.append(list(decode_dihedral_multiset_id(identifier,request["token_labels"],request["start_tokens"])))
            continue
        if rank_layout == "ternary_lex":
            from collections import Counter
            counts=Counter(request["start_tokens"])
            symbols=request["token_labels"]
            remaining=n;completions=rank_domain;state=[]
            for _ in range(n):
                for token in range(len(symbols)):
                    block=completions*counts[token]//remaining
                    if identifier>=block:
                        identifier-=block;continue
                    state.append(symbols[token]);counts[token]-=1
                    completions=block;remaining-=1;break
                else:raise RuntimeError("TERNARY_PERMUTATION_RANK_DECODE")
            states.append(state)
            continue
        if rank_layout == "dihedral_blocks":
            from .orbit_actions import decode_block_id

            states.append(list(decode_block_id(identifier, request["block_codec"])))
            continue
        if rank_layout == "dihedral_multiset":
            from .orbit_actions import decode_dihedral_multiset_id

            states.append(list(decode_dihedral_multiset_id(identifier, request["token_labels"], request["start_tokens"])))
            continue
        elif rank_layout == "dihedral_permutations":
            rank, phase = divmod(identifier, 2 * n)
            pair, rank = divmod(rank, math.factorial(n - 3))
            first = 1
            while pair >= n - 1 - first:
                pair -= n - 1 - first
                first += 1
            last = n - 1 - pair
            middle, _ = _unrank(rank, [label for label in range(1, n) if label not in (first, last)])
            ring = [0, first, *middle, last]
            sign = -1 if phase >= n else 1
            states.append([labels[ring[(sign * (i - phase)) % n]] for i in range(n)])
            continue
        rank, phase = divmod(identifier, n)
        if rank_layout in {"cyclic", "dihedral"}:
            ring = list(range(n)) if rank == 0 else [0, *range(n - 1, 0, -1)]
        elif rank_layout in {"alternating_parity", "alternating_even"}:
            stride = 2 if rank_layout == "alternating_even" else 1
            even_rank, odd_rank = divmod(rank, math.factorial(n // 2) // stride)
            even_tokens, even_sign = _unrank(stride * even_rank, range(2, n, 2))
            odd_tokens, odd_sign = _unrank(stride * odd_rank, range(1, n, 2))
            if stride == 2:
                if even_sign:
                    even_tokens[-2], even_tokens[-1] = even_tokens[-1], even_tokens[-2]
                if odd_sign:
                    odd_tokens[-2], odd_tokens[-1] = odd_tokens[-1], odd_tokens[-2]
            ring = [token for pair in zip([0, *even_tokens], odd_tokens) for token in pair]
        else:
            even_domain = rank_layout == "even_permutations"
            suffix, parity = _unrank(2 * rank if even_domain else rank, range(1, n))
            if even_domain and parity:
                suffix[-2], suffix[-1] = suffix[-1], suffix[-2]
            ring = [0, *suffix]
        state = ring[-phase:] + ring[:-phase] if phase else ring
        states.append([labels[index] for index in state])
    return sorted(states)


def _resident_floor(bitmap_bytes, states):
    # sizeof(Counters) is asserted in topspin_frontier.cu. Rank::init also
    # reserves a uint64 terminal buffer even for a depth-limited traversal.
    return bitmap_bytes + 40 + ct.sizeof(ct.c_uint64) * min(states, _TERMINAL_CAPACITY)


def _fixed_dihedral_allocation(request, native_result, world):
    """Evidence of successful allocation, independent of depth or orbit reachability."""
    if (request.get("dihedral_abi") != 2 or request.get("mode") != "dense"
            or request.get("orbit_kind") != "dihedral"
            or native_result.get("layer_committed_seconds") is None):
        return None
    domain = request.get("allocated_rank_domain")
    ends = request.get("owner_ends", ())
    minimum = request.get("guarded_minimum_bytes_by_rank", ())
    actual = native_result.get("allocated_bytes", ())
    if (not domain or domain != request["rank_domain"]
            or not len(ends) == len(minimum) == len(actual) == world
            or ends[-1] * 2 * request["n"] != domain):
        return None
    bits = request.get("dihedral_bits", 3)
    slots = 32 // (3 if bits == "packed3" else bits)
    begin = 0
    for end, required, allocated in zip(ends, minimum, actual):
        if type(end) is not int or end < begin or type(allocated) is not int:
            return None
        rows = (end - begin) * 2 * request["n"]
        bitmap = 12 * ((rows + 31) // 32) if bits == 3 else 4 * ((rows + slots - 1) // slots)
        # The guard is headroom, not an allocation. init() allocates the
        # terminal scratch even for a depth-capped pilot. No device arena
        # grows during traverse(), including on the largest layer.
        fixed = _resident_floor(bitmap, rows)
        if not fixed <= required - _DENSE_CONTEXT_GUARD <= allocated:
            return None
        begin = end
    return dict(scope="FIXED_DEVICE_ARENAS", domain=domain, bits=bits,
                allocated_bytes_by_rank=list(actual), owner_ends=list(ends))


def _observed_allocation(request, native_result, world):
    """Validate resident Dense storage separately from any orbit certificate."""
    if request.get("lifted_tuple_grade") or request.get("graded_permutation") or request.get("graded_affine") or request.get("ternary_permutation"):
        ternary=bool(request.get("ternary_permutation"))
        flag="lifted_tuple_grade" if request.get("lifted_tuple_grade") else "ternary_permutation" if ternary else "graded_affine" if request.get("graded_affine") else "graded_permutation"
        plan=request["graded_plan"]
        if request.get("lifted_tuple_grade"):
            fixed=4*len(request["lifted_program"])+8*len(request["lifted_suffix"])
            ends=plan["owner_word_ends"]
            expected=[4*request["lifted_period"]*(b-a)+fixed+8+8*_TERMINAL_CAPACITY if b>a else 0
                      for a,b in zip((0,*ends),ends)]
            if fixed!=request["lifted_metadata_bytes"] or tuple(expected)!=tuple(plan["allocation_bytes"]):
                raise RuntimeError("LIFTED_METADATA_ALLOCATION_RECEIPT")
            if "graded_push_core" in request:
                active=sum(b>a for a,b in zip((0,*ends),ends))
                forward=4*len(request["lifted_forward_program"])
                meta=request["graded_push_metadata_bytes"]*world if active>1 else 0
                if request["graded_push_core"]!=[forward+meta if b>a else 0 for a,b in zip((0,*ends),ends)]:
                    raise RuntimeError("LIFTED_FORWARD_ALLOCATION_RECEIPT")
        if request.get("rolling_graded"):
            from .rolling_graded_permutation import radix_geometry
            history=request["rolling_history"]
            slots=radix_geometry(history+1)
            if (history<(1 if request.get("lifted_tuple_grade") or request.get("affine_word_witnesses") else 2) or not slots or slots!=request["rolling_slots"] or
                    plan["owner_word_ends"][-1]!=(request["rank_domain"]//request.get("lifted_period",request.get("affine_period",2))+slots-1)//slots):
                raise RuntimeError("ROLLING_GRADED_GEOMETRY_RECEIPT")
        if request.get("ternary_serial_peer") and native_result.get("ternary_peer_mode") not in (2,3):
            raise RuntimeError("TERNARY_PEER_MODE_RECEIPT")
        if request.get("ternary_dihedral"):
            if (native_result.get("ternary_dihedral") is not True or native_result.get("ternary_peer_mode") not in (1,2,3)
                    or native_result.get("ternary_dihedral_local_generators")!=request["ternary_dihedral_local_generators"]):
                raise RuntimeError("TERNARY_DIHEDRAL_RECEIPT")
        allocation=native_result.get("allocated_bytes")
        expected=list(plan["allocation_bytes"])
        scratch=[0]*world
        sparse=native_result.get("ternary_sparse")
        if sparse is not None and "requested_entries_by_rank" in sparse:
            requested=request.get("ternary_sparse_entries_by_rank")
            actual=sparse.get("actual_entries_by_rank")
            stats=sparse.get("statistics")
            metadata=request.get("ternary_sparse_metadata_bytes")
            id_bytes=request.get("ternary_sparse_id_bytes")
            if (not ternary or not isinstance(requested,list) or len(requested)!=world
                    or sparse["requested_entries_by_rank"]!=requested
                    or not isinstance(actual,list) or len(actual)!=world
                    or any(type(a) is not int or not 0<=a<=b for a,b in zip(actual,requested))
                    or type(metadata) is not int or metadata<=0
                    or id_bytes!=(8 if request["rank_domain"]>2**32 else 4)
                    or stats is None and any(actual)
                    or stats is not None and (not isinstance(stats,list) or len(stats)!=6
                        or any(type(v) is not int or not 0<=v<2**64 for v in stats)
                        or stats[3]>stats[0] or stats[2]>stats[0]
                        or not any(actual) and (stats[0] or stats[2] or stats[3]))):
                raise RuntimeError("TERNARY_OWNED_SPARSE_RECEIPT")
            sizes=native_result.get("layers")
            mixed=sparse.get("mixed_layers",0)
            if (type(mixed) is not int or mixed<0 or
                    stats is None and mixed or stats is not None and mixed>min(stats[:2]) or
                    stats is not None and sizes and sum(stats[:2])-mixed!=len(sizes)-1):
                raise RuntimeError("TERNARY_SPARSE_LAYER_RECEIPT")
            for rank,entries in enumerate(actual):
                if entries:
                    if not expected[rank]:raise RuntimeError("TERNARY_SPARSE_RANK_RECEIPT")
                    scratch[rank]=entries*id_bytes+16+metadata*world
                    expected[rank]+=scratch[rank]
        elif sparse is not None:
            entries=sparse.get("actual_entries")
            stats=sparse.get("statistics")
            required=request.get("ternary_sparse_entries",0)
            if (not ternary or type(entries) is not int or not 0<=entries<=required
                    or sparse.get("requested_entries")!=required
                    or stats is None and entries!=0
                    or stats is not None and (not isinstance(stats,list) or len(stats)!=6
                        or any(type(v) is not int or not 0<=v<2**64 for v in stats)
                        or stats[3]>stats[0] or stats[2]>stats[0]
                        or entries==0 and (stats[0] or stats[2] or stats[3]))):
                raise RuntimeError("TERNARY_SPARSE_RECEIPT")
            sizes=native_result.get("layers")
            if stats is not None and sizes and stats[0]+stats[1]!=len(sizes)-1:
                raise RuntimeError("TERNARY_SPARSE_LAYER_RECEIPT")
            if entries:
                rank=request["ternary_sparse_rank"]
                if (not 0<=rank<world or request["ternary_sparse_id_bytes"]!=(8 if request["rank_domain"]>2**32 else 4)
                        or not expected[rank]):
                    raise RuntimeError("TERNARY_SPARSE_RANK_RECEIPT")
                scratch[rank]=entries*request["ternary_sparse_id_bytes"]+16
                expected[rank]+=scratch[rank]
        elif request.get("ternary_sparse_entries") or request.get("ternary_sparse_entries_by_rank"):
            raise RuntimeError("TERNARY_SPARSE_MISSING_RECEIPT")
        if sparse is not None and "snapshot_layers" in sparse:
            snapshots=sparse["snapshot_layers"]
            stats=sparse.get("statistics")
            if type(snapshots) is not int or snapshots<0 or stats is None or snapshots>stats[0]:
                raise RuntimeError("TERNARY_SNAPSHOT_RECEIPT")
        if sparse is not None and "chunk_snapshot_layers" in sparse:
            chunks=sparse["chunk_snapshot_layers"];snapshots=sparse.get("snapshot_layers")
            if type(chunks) is not int or chunks<0 or snapshots is None or chunks>snapshots:
                raise RuntimeError("TERNARY_CHUNK_SNAPSHOT_RECEIPT")
        graded=native_result.get("graded_plane_push")
        if graded is not None:
            if ternary or "graded_push_core" not in request:
                raise RuntimeError("GRADED_PUSH_RECEIPT")
            if (graded["requested_core_bytes_by_rank"]!=request["graded_push_core"]
                    or graded["requested_snapshot_bytes_by_rank"]!=request["graded_push_snapshot"]):
                raise RuntimeError("GRADED_PUSH_RECEIPT")
            aux=graded.get("actual_auxiliary_bytes_by_rank",[0]*world)
            if "requested_auxiliary_bytes_by_rank" in graded and graded["requested_auxiliary_bytes_by_rank"]!=request.get("graded_push_auxiliary"):
                raise RuntimeError("GRADED_COMPACT_PUSH_RECEIPT")
            for rank,(a,b,c) in enumerate(zip(graded["actual_core_bytes_by_rank"],graded["actual_snapshot_bytes_by_rank"],aux)):
                scratch[rank]=a+b+c;expected[rank]+=scratch[rank]
        elif "graded_push_core" in request:
            raise RuntimeError("GRADED_PUSH_MISSING_RECEIPT")
        if (native_result.get(flag) is not True or (request.get("rolling_graded") and
                native_result.get("rolling_history")!=request["rolling_history"]) or len(allocation or ())!=world
                or tuple(allocation)!=tuple(expected)
                or tuple(request["owner_word_ends"])!=tuple(plan["owner_word_ends"])):
            raise RuntimeError("GRADED_PERMUTATION_ALLOCATION_RECEIPT")
        ends=plan["owner_word_ends"]
        arena=[(4*request["lifted_period"] if request.get("lifted_tuple_grade") else 4 if ternary else 4*request["affine_period"] if request.get("graded_affine") else 8)*(end-begin) for begin,end in zip((0,*ends),ends)]
        if native_result.get("frontier_peak_bytes")!=sum(arena)+sum(scratch):
            raise RuntimeError("GRADED_PERMUTATION_ARENA_RECEIPT")
        return dict(scope="FIXED_DEVICE_ARENAS",domain=request["rank_domain"],bits=32/request["rolling_slots"] if request.get("rolling_graded") else 1.6 if ternary else 1,
                    owner_ends=list(ends),owner_units="rolling_radix_plane_words" if request.get("rolling_graded") else "ternary_words" if ternary else "cyclic_grade_plane_words" if request.get("graded_affine") else "parity_plane_words",
                    arena_bytes_by_rank=arena,scratch_bytes_by_rank=scratch,allocated_bytes_by_rank=list(allocation))
    storage = native_result.get("rank_storage")
    if storage is None:
        # Existing dihedral V2 records a prevalidated owner plan and the
        # actual device allocations. Older rotation ABIs lack a layout receipt.
        return _fixed_dihedral_allocation(request, native_result, world)
    if request["mode"] != "dense":
        # A visited bitmap cannot certify the capacity of sparse ring queues.
        return None
    actual = native_result["allocated_bytes"]
    guarded = request.get("guarded_minimum_bytes_by_rank")
    if (len(storage) != world or len(actual) != world
            or (guarded is not None and len(guarded) != world)):
        raise RuntimeError("ORBIT_STORAGE_RANK_MISMATCH")
    bits = request.get("dihedral_bits", request.get("orbit_storage_bits", 3))
    if "arena" in request:
        bits = 2 if request["arena"] == "two-bit" else 3
    planes = 3 if bits == 3 else 1
    width = 3 if bits == "packed3" else bits
    slots = 32 if planes == 3 else 32 // width
    period = request["n"] * (2 if request.get("orbit_kind") == "dihedral" else 1)
    begin = 0
    ends, capacities, arena_bytes = [], [], []
    for rank, (row, allocated) in enumerate(zip(storage, actual)):
        end = row["owner_end"]
        if type(end) is not int or end < begin:
            raise RuntimeError("ORBIT_STORAGE_LAYOUT_MISMATCH")
        states = (end - begin) * period
        expected = 4 * planes * ((states + slots - 1) // slots)
        fixed = _resident_floor(expected, states)
        minimum = fixed if guarded is None else guarded[rank] - _DENSE_CONTEXT_GUARD
        if (row["addressable_states"] != states
                or row["bits_per_state"] != width or row["planes"] != planes
                or row["arena_bytes"] != expected or type(allocated) is not int
                or not fixed <= minimum <= allocated):
            raise RuntimeError("ORBIT_STORAGE_LAYOUT_MISMATCH")
        ends.append(end)
        capacities.append(states)
        arena_bytes.append(expected)
        begin = end
    domain = sum(capacities)
    if (not domain or domain != request.get("allocated_rank_domain", request["rank_domain"])
            or domain > request["rank_domain"] or native_result["states"] > domain
            or ("owner_ends" in request and list(request["owner_ends"]) != ends)):
        raise RuntimeError("ORBIT_STORAGE_DOMAIN_MISMATCH")
    return dict(scope="FIXED_DEVICE_ARENAS", domain=domain, bits=bits, owner_ends=ends,
                state_capacity_by_rank=capacities, arena_bytes_by_rank=arena_bytes,
                allocated_bytes_by_rank=list(actual))


def traverse(graph, output, native, env, devices, request, *, pilot_deadline=None):
    from .traversal_receipt import write_terminal_evidence

    if not 1 <= len(devices) <= _MAX_DEVICES or any(device >= _ABSENT for device in devices):
        raise ValueError("TOPSPIN_FRONTIER_CUDA_DEVICE_RANGE")
    dependency, library = _frontier_dependency(native, env)
    started = time.monotonic()
    bits = env.get(_ORBIT_BITS_ENV)
    if bits is not None and bits not in _ORBIT_WIDTH_OPTIONS:
        raise ValueError(f"{_ORBIT_BITS_ENV} expects 2 through 8 or packed3")
    if (bits is not None and request.get("orbit_kind") != "dihedral" and
            request["mode"] == "dense" and "arena" not in request):
        request = dict(request, orbit_storage_bits=_ORBIT_WIDTH_OPTIONS[bits])
    arguments = dict(request, devices=devices, library=library)
    if request.get("lifted_tuple_grade"):
        decoder=arguments.pop("lifted_decoder")
        if decoder["source_digest"]!=graph.digest() or tuple(decoder["start"])!=tuple(graph.start):
            raise RuntimeError("LIFTED_GRADE_SOURCE_RECEIPT")
    if "rotation_direct_steps" in request:
        env = dict(env, MGBFS_ORBIT_DIRECT_STEPS="1" if request["rotation_direct_steps"] else "0")
    if "dihedral_conjugate_batch" in request:
        env=dict(env,**{_DIHEDRAL_CONJUGATE_ENV:"1" if request["dihedral_conjugate_batch"] else "0"})
    native_result = (_invoke(arguments, env) if pilot_deadline is None
                     else _invoke(arguments, env, pilot_deadline))
    if request.get("dihedral_conjugate_batch"):
        geometry=request["dihedral_conjugate_geometry"]
        if native_result.get("dihedral_conjugate_groups")!={k:geometry[k] for k in ("pair_count","unique_groups")}:
            raise RuntimeError("DIHEDRAL_CONJUGATE_BATCH_RECEIPT")
    if request.get("dihedral_rank_edit_supported") and native_result.get("dihedral_rank_edit_enabled") is not request.get("rotation_direct_steps"):
        raise RuntimeError("DIHEDRAL_ADJACENT_RANK_RECEIPT")
    sizes = native_result["layers"]
    rank_layout = request["rank_layout"]
    rank_domain = request["rank_domain"]
    stops = {0: ("COMPLETE", "FRONTIER_EXHAUSTED"), 1: ("INCOMPLETE", "TIME_LIMIT"),
             2: ("INCOMPLETE", "RING_CAPACITY_LIMIT"), 3: ("INCOMPLETE", "LAYER_CAPACITY_LIMIT")}
    if native_result["status"] not in stops:
        raise RuntimeError("TOPSPIN_FRONTIER_UNKNOWN_STATUS")
    status, reason = stops[native_result["status"]]
    total = sum(sizes)
    if (not sizes or sizes[0] != 1 or any(type(size) is not int or size <= 0 for size in sizes)
            or total != native_result["states"] or total > rank_domain):
        raise RuntimeError("TOPSPIN_FRONTIER_INVALID_LAYER_RECEIPT")
    # The parity codec also requires complete results to fill its rank space.
    # Its allocation alone gives no independent reachable-size certificate.
    require_full = "arena" in request or request.get("rotation_full_domain", False)
    dihedral = request.get("orbit_kind") == "dihedral"
    period = 1 if (request.get("lifted_tuple_grade") or request.get("graded_permutation") or request.get("graded_affine") or request.get("ternary_permutation")) else request["n"] * (2 if dihedral else 1)
    if status == "COMPLETE" and (total % period or (require_full and total != rank_domain)):
        raise RuntimeError("TOPSPIN_FRONTIER_INCOMPLETE_ROTATION_ORBIT")
    reachable = _certified_reachability(request)
    if reachable is not None and (total > reachable or (status == "COMPLETE" and total != reachable)):
        raise RuntimeError("ORBIT_REACHABILITY_MISMATCH")

    committed = native_result.get("layer_committed_seconds")
    if committed is not None:
        if (len(committed) != len(sizes)
                or any(type(t) not in (float, int) or not math.isfinite(t) or t < 0 for t in committed)
                or any(a > b for a, b in zip(committed, committed[1:]))
                or committed[-1] > native_result["wall_ns"] / 1e9):
            raise RuntimeError("ORBIT_INVALID_COMMIT_CLOCK")
    allocation = _observed_allocation(request, native_result, len(devices))
    coordinates = request["coordinates"]
    labels = [graph.start[index] for index in coordinates]
    previous_size = sizes[-2] if len(sizes) > 1 else 0
    current = _decode_ids(native_result["terminal_ids"], sizes[-1], labels, rank_layout, rank_domain, request)
    previous = _decode_ids(native_result["previous_ids"], previous_size, labels, rank_layout, rank_domain, request)

    def original_states(states):
        restored = []
        for state in states:
            original = list(graph.start)
            for coordinate, value in zip(coordinates, state):
                original[coordinate] = value
            restored.append(original)
        return sorted(restored)

    current, previous = original_states(current), original_states(previous)
    if len(sizes) == 1:
        current = [graph.start]
    states = {"schema": 2, "state_encoding": "signed_int64_vectors", "current_sample_limit": _SAMPLE_CAPACITY,
              "current": current[:_SAMPLE_CAPACITY],
              "previous_small": previous if previous_size < _SAMPLE_CAPACITY else []}
    states_text = json.dumps(states)
    mode = request["mode"]
    generalized = "rotation_moves" in request
    family = request.get("orbit_kind", "rotation" if generalized else "topspin")
    report = {
        "schema": 2, "backend": f"{family}_{mode}_frontier",
        "graph_digest": graph.digest(),
        "frontier_mode": mode, "status": status, "reason": reason, "layer_sizes": sizes,
        "topspin_n": request["n"],
        "topspin_coordinates": list(coordinates),
        "topspin_rank_layout": rank_layout, "topspin_rank_domain": rank_domain,
        "bfs_seconds": native_result["wall_ns"] / 1e9, "wall_seconds": time.monotonic() - started,
        "live_decision": native_result.get("live_decision"),
        "topspin_ring_capacity_per_device": request["ring_capacity"] if mode == "ring" else None,
        "states_sha256": hashlib.sha256(states_text.encode("utf-8")).hexdigest(),
        "devices": list(devices), "cuda_library_sha256": dependency["cuda_library_sha256"],
        "frontier_peak_bytes": native_result["frontier_peak_bytes"],
        "allocated_bytes_by_device": native_result["allocated_bytes"],
        "sampled_used_bytes_by_device": native_result["sampled_used_bytes"],
        "width_choice": native_result.get("width_choice"),
        "peer_bytes": native_result.get("peer_bytes"),
        "sent_bytes": native_result["sent_bytes"], "sent_messages": native_result["sent_messages"],
    }
    if committed is not None:
        report["layer_committed_seconds"] = committed
        clock=native_result.get("layer_commit_clock") or "NATIVE_STEADY_EXCLUDING_ID_EXTRACTION"
        if clock not in ("NATIVE_STEADY_EXCLUDING_ID_EXTRACTION","NATIVE_STEADY_INCLUDING_PRIOR_ID_EXTRACTION"):
            raise RuntimeError("ORBIT_INVALID_COMMIT_CLOCK_KIND")
        report["layer_commit_clock"] = clock
    if native_result.get("layer_commit_modes") is not None:
        modes=native_result["layer_commit_modes"]
        if committed is None or len(modes)!=len(sizes):
            raise RuntimeError("ORBIT_INVALID_COMMIT_MODE_RECEIPT")
        report["layer_commit_modes"]=modes
        report["layer_commit_mode_bits"]={"pull":1,"push":2,"compressed_previous":4,
            "one_pass_chunks":8,"ring_rebuild":16,"scan_current_source":32}
    if native_result.get("graded_plane_push") is not None:
        graded=native_result["graded_plane_push"]
        stats=graded.get("statistics")
        report["graded_plane_push"]={k:v for k,v in graded.items() if k!="statistics"}
        if stats is not None:
            report["graded_plane_push"].update(dict(zip(("zero_old_push_layers","snapshot_push_layers","pull_layers",
                "push_edges","pull_neutral","copied_old_words","source_scan_words","empty_terminal_mode"),stats)))
    if native_result.get("graded_layer_phase_costs") is not None:
        phase_rows=native_result["graded_layer_phase_costs"];graded=native_result.get("graded_plane_push")
        if committed is None or graded is None or len(phase_rows)!=len(sizes)-1+bool(graded.get("empty_terminal_mode")):
            raise RuntimeError("GRADED_PHASE_COST_SCOPE")
        version=native_result.get("graded_layer_cost_version",1)
        if type(version) is not int or version not in (1,2,3):
            raise RuntimeError("GRADED_PHASE_COST_VERSION")
        report["graded_layer_phase_costs"]=phase_rows
        report["graded_layer_cost_version"]=version
        report["graded_phase_cost_scope"]="COMPLETE_EXPANSIONS_ACTUAL_HOST_STEADY_CLOCK"
    if native_result.get("ternary_layer_phase_costs") is not None:
        phase_costs=native_result["ternary_layer_phase_costs"]
        if committed is None or not request.get("ternary_permutation") or len(phase_costs)!=len(sizes)-1:
            raise RuntimeError("TERNARY_PHASE_COST_RECEIPT")
        report["ternary_layer_phase_costs"]=phase_costs
        report["ternary_phase_cost_scope"]="COMMITTED_EXPANSIONS_ACTUAL_HOST_STEADY_CLOCK"
    if native_result.get("low_bit_scan_budget") is not None:
        report["low_bit_scan_budget"]=native_result["low_bit_scan_budget"]
    if native_result.get("stopped_at_checkpoint"):
        if reason != "TIME_LIMIT" or committed is None or request.get("pilot_layers") != len(sizes):
            raise RuntimeError("ORBIT_INVALID_COMMIT_STOP")
        report.update(native_stop_reason="CALLBACK_STOP", reason="PROFILE_LAYER_LIMIT", layer_limit_at_commit=True)
    elif native_result.get("layer_limit_at_commit") and reason == "LAYER_CAPACITY_LIMIT":
        if committed is None or (request.get("pilot_layers") != len(sizes) and not (
                (request.get("live_budget") or {}).get("commit_layers") and len(sizes) == _LAYER_CAPACITY)):
            raise RuntimeError("ORBIT_INVALID_COMMIT_LIMIT")
        report.update(native_stop_reason=reason, reason="PROFILE_LAYER_LIMIT", layer_limit_at_commit=True)
    if ((request.get("lifted_tuple_grade") or request.get("graded_permutation") or request.get("graded_affine") or request.get("ternary_permutation")) and "pilot_layers" in request
            and reason=="LAYER_CAPACITY_LIMIT" and len(sizes)==request["pilot_layers"]):
        report.update(native_stop_reason=reason, reason="PROFILE_LAYER_LIMIT", layer_limit_at_commit=True)
    if request.get("lifted_tuple_grade") or request.get("graded_permutation") or request.get("graded_affine") or request.get("ternary_permutation"):
        report["lifted_tuple_grade_class_scan" if request.get("lifted_tuple_grade") else "ternary_permutation_full_domain_scan" if request.get("ternary_permutation") else
               "graded_affine_grade_class_scan" if request.get("graded_affine") else "graded_permutation_full_domain_scan"]=True
        if request.get("lifted_tuple_grade"):
            report.update(lifted_period=request["lifted_period"],lifted_metadata_bytes=request["lifted_metadata_bytes"],
                          lifted_machine_states=request["lifted_states"],lifted_machine_edges=request["lifted_edges"],
                          lifted_compiler_work=request["lifted_compiler_work"],lifted_return_work=request["lifted_return_work"],
                          lifted_program_digest=request["lifted_program_digest"],
                          lifted_prepare_seconds=request["lifted_prepare_seconds"])
            if "lifted_forward_digest" in request:report["lifted_forward_digest"]=request["lifted_forward_digest"]
        if request.get("graded_affine"):
            report["affine_period"]=request["affine_period"]
            report["affine_grade_program_digest"]=request["affine_grade_program_digest"]
        if request.get("rolling_graded"):
            report["rolling_history"]=request["rolling_history"]
            report["rolling_slots"]=request["rolling_slots"]
        report["peer_load_traffic"]="UNMEASURED"
        if request.get("ternary_serial_peer") or request.get("ternary_dihedral"):
            report["ternary_peer_mode"]={1:"SINGLE_OWNER",2:"PARALLEL_NATIVE_ATOMIC",3:"SERIAL_IMMUTABLE_REMOTE"}[native_result["ternary_peer_mode"]]
        if request.get("ternary_dihedral"):
            report["ternary_dihedral_local_generators"]=request["ternary_dihedral_local_generators"]
            report["ternary_dihedral_move_bytes"]=request["ternary_dihedral_move_bytes"]
        if request.get("ternary_sparse_entries_by_rank"):
            report["peer_atomic_and_append_traffic"]="UNMEASURED"
        if native_result.get("ternary_sparse") is not None:
            sparse=native_result["ternary_sparse"]
            stats=sparse["statistics"] or [None]*6
            report["ternary_sparse"]=dict(push_layers=stats[0],pull_layers=stats[1],
                rebuilt_lists=stats[2],overflow_layers=stats[3],push_edges=stats[4],pull_neutral=stats[5])
            if "mixed_layers" in sparse:
                report["ternary_sparse"]["mixed_layers"]=sparse["mixed_layers"]
            if "snapshot_layers" in sparse:
                report["ternary_sparse"]["snapshot_layers"]=sparse["snapshot_layers"]
            if "chunk_snapshot_layers" in sparse:
                report["ternary_sparse"]["chunk_snapshot_layers"]=sparse["chunk_snapshot_layers"]
            if "requested_entries_by_rank" in sparse:
                report["ternary_sparse"].update(requested_entries_by_rank=sparse["requested_entries_by_rank"],
                    actual_entries_by_rank=sparse["actual_entries_by_rank"])
            else:
                report["ternary_sparse"].update(requested_entries=sparse["requested_entries"],
                    actual_entries=sparse["actual_entries"])
            report["ternary_permutation_full_domain_scan"]=stats[1] is None or stats[1]>0 or stats[2]>0 or sparse.get("snapshot_layers",0)>0
    if report.get("layer_limit_at_commit") and native_result.get("last_peer_bytes") is not None:
        report["last_peer_bytes"] = native_result["last_peer_bytes"]
    report["orbit_full_domain_certified"] = reachable == rank_domain
    report["orbit_reachable_states"] = reachable
    if allocation is not None:
        report["orbit_storage_bits_per_state"] = allocation["bits"]
        report["orbit_storage_capacity"] = allocation["domain"]
        report["orbit_owner_ends"] = allocation["owner_ends"]
        if allocation["domain"] == rank_domain:
            report["orbit_full_domain_allocation"] = allocation
        else:
            report["orbit_storage_allocation"] = allocation
    if "orbit_storage_bits" in request:
        report["orbit_storage_bits_per_state"] = request["orbit_storage_bits"]
    if dihedral:
        report["orbit_storage_bits_per_state"] = request.get("dihedral_bits", 3)
        report["orbit_local_generators"] = request["orbit_local_generators"]
        report["orbit_crossing_generators"] = len(request["rotation_moves"]) - request["orbit_local_generators"]
        if native_result.get("dihedral_conjugate_groups") is not None:
            report["dihedral_conjugate_groups"]=native_result["dihedral_conjugate_groups"]
        if "dihedral_rank_edit_enabled" in native_result:
            report["dihedral_rank_edit_enabled"]=native_result["dihedral_rank_edit_enabled"]
        if request.get("dihedral_rank_edit_supported"):
            report["dihedral_rank_edit_capability"]=request.get("dihedral_rank_edit_capability")
        if "dihedral_rank_edit_phases_per_adjacent_label" in request:
            report["dihedral_rank_edit_phases_per_adjacent_label"]=request["dihedral_rank_edit_phases_per_adjacent_label"]
        if request.get("block_codec"):
            report["orbit_block_stride"] = request["block_codec"]["stride"]
            report["ambient_rank_domain"] = request["ambient_rank_domain"]
        if "owner_ends" in request:
            report["orbit_owner_ends"] = list(request["owner_ends"])
            report["orbit_guarded_minimum_bytes_by_rank"] = list(request["guarded_minimum_bytes_by_rank"])
    elif generalized:
        report["rotation_shifts"] = request["rotation_shifts"]
        report["rotation_adjacent_moves"] = request.get("rotation_adjacent_moves", 0)
        if "rotation_direct_steps" in request:
            report["rotation_direct_steps"] = request["rotation_direct_steps"]
        report["rotation_off_ring_generators"] = len(request["rotation_moves"]) - request["rotation_shifts"]
        report["rotation_full_domain_certified"] = request["rotation_full_domain"]
    else:
        report["topspin_k"] = request["k"]
    if "orbit_storage_bits_per_state" in report:
        width = report["orbit_storage_bits_per_state"]
        report["orbit_storage_layout"] = "three_planes" if width == 3 else "word_packed"
        width = 3 if width == "packed3" else width
        report["orbit_storage_bits_per_state"] = width
        if request.get("rolling_graded"):
            report["orbit_storage_layout"]="rolling_radix_word_packed"
            report["orbit_storage_slots_per_word"]=request["rolling_slots"]
        elif request.get("ternary_permutation"):
            report["orbit_storage_layout"]="base3_word_packed"
            report["orbit_storage_slots_per_word"]=20
        else:
            report["orbit_storage_slots_per_word"] = 32 if report["orbit_storage_layout"] == "three_planes" else 32 // width
    if "arena" in request:
        report["topspin_arena"] = request["arena"]
    output.mkdir(parents=True, exist_ok=False)
    (output / "states.json").write_text(states_text, encoding="utf-8")
    if status == "COMPLETE" and len(current) == sizes[-1] and len(previous) == previous_size:
        evidence = json.dumps({"schema": 1, "graph_digest": graph.digest(), "depth": len(sizes) - 1,
                               "current": current, "previous_small": previous}, separators=(",", ":"))
        if len(evidence.encode("utf-8")) <= 1 << 20:
            report["terminal_states_sha256"] = hashlib.sha256(evidence.encode("utf-8")).hexdigest()
            write_terminal_evidence(output, evidence)
    return report


if __name__ == "__main__":
    try:
        payload = _native_call(json.load(sys.stdin))
    except FrontierUnavailable as error:
        payload = {"unavailable": str(error)}
    Path(sys.argv[1]).write_text(json.dumps(payload), encoding="utf-8")
