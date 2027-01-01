"""Exact distance-only sleep sets for deterministic finite factor actions.

The maps must be total on their closed factor domains. Pair certificates
may omit commuting labels; no false positive is permitted.
"""
from sys import getsizeof
from .structural_storage import ProofProgress


def alias_independence(moves, storage):
    """Certify disjoint or identical nonidentity local actions in one pass.

    For each factor, conflicting labels are the nonidentity labels minus
    this map's exact alias class. Union conflicts over active factors.
    Unlike pairwise composition this needs no scan of all pairs/states.
    """
    check = storage.check
    n = len(moves)
    if n < 2:
        return (0,)*n
    all_labels = (1 << n)-1
    storage.retain(n*getsizeof(all_labels) + storage.tuple_bytes(n))
    conflicts = [0]*n
    for f, first in enumerate(moves[0]):
        check()
        identity = tuple(range(len(first)))
        classes = {}
        active = 0
        # The local compiler shares immutable map objects for identical
        # programs. Use that existing ownership as the alias certificate.
        # Distinct objects may also coincide, but are not assumed equal.
        for g, move in enumerate(moves):
            check()
            local = move[f]
            key = id(local)
            if key not in classes:
                storage.retain(3*storage.pointer+getsizeof(all_labels))
                classes[key] = 0 if local != identity else None
            mask = classes[key]
            if mask is not None:
                bit = 1 << g
                active |= bit
                classes[key] = mask | bit
        for g, move in enumerate(moves):
            check()
            mask = classes[id(move[f])]
            if mask is not None:
                conflicts[g] |= active & ~mask
        del classes
    storage.refresh()
    return tuple(all_labels & ~(conflict | (1 << g))
                 for g,conflict in enumerate(conflicts))


def certified_independence(moves, storage, *, initial=None):
    """Prove pairwise commutation by exact local composition.

    A factor's identical maps, or an identity, commute without composing.
    Cache proved/failed local pairs by the maps' immutable values. Never
    infer commutation from a sample of states.
    """
    check = storage.check
    n = len(moves)
    if not n:
        return ()
    masks = [0] * n if initial is None else list(initial)
    cache = {}
    maxmask = (1 << n)-1
    storage.retain(getsizeof(masks) + n * getsizeof(maxmask)
                   + sum(storage.tuple_bytes(len(m)) for m in moves[0]))
    ident = tuple(tuple(range(len(m))) for m in moves[0])
    previous_cache = getsizeof(cache)
    for i, a in enumerate(moves):
        for j in range(i):
            check()
            if masks[i] & (1<<j):
                continue
            b = moves[j]
            independent = True
            for f, (p, q) in enumerate(zip(a, b)):
                if p == q or p == ident[f] or q == ident[f]:
                    continue
                key = (p, q) if p < q else (q, p)
                verdict = cache.get(key)
                if verdict is None:
                    verdict = True
                    for x in range(len(p)):
                        check()
                        if p[q[x]] != q[p[x]]:
                            verdict = False
                            break
                    storage.retain(getsizeof(key) + 2 * storage.pointer)
                    cache[key] = verdict
                    if getsizeof(cache) != previous_cache:
                        storage.refresh()
                        previous_cache = getsizeof(cache)
                if not verdict:
                    independent = False
                    break
            if independent:
                masks[i] |= 1 << j
                masks[j] |= 1 << i
    return tuple(masks)


def exact_joined_layers(moves, root, storage, independence=None):
    """Return ordinary exact physical layers and actual label applications.

    If using sleep sets, merge every same-layer arrival by intersection
    before expanding it. Seen entries from strictly earlier layers can be
    discarded. Callers requiring labeled path counts must not use this.
    """
    check = storage.check
    n = len(moves)
    all_labels = (1 << n)-1
    seen = {root}
    layers = [(root,)]
    masks = {root: 0} if independence is not None and any(independence) else None
    storage.retain(getsizeof(root)+storage.pointer)
    progress = ProofProgress(check)
    attempted = 0
    while True:
        following = {}
        previous_size = getsizeof(seen)
        previous_dict = getsizeof(following)
        pending = sum(n-masks[state].bit_count() for state in layers[-1]) if masks is not None else n*len(layers[-1])
        for state in layers[-1]:
            check()
            slept = masks[state] if masks is not None else 0
            awake = all_labels & ~slept
            work = awake.bit_count()
            while awake:
                check()
                bit = awake & -awake
                awake ^= bit
                g = bit.bit_length()-1
                move = moves[g]
                child = tuple(m[x] for m,x in zip(move,state))
                old = following.get(child)
                if old is None and child in seen:
                    continue
                mask = ((slept | (bit-1)) & independence[g]) if masks is not None else 0
                if old is None:
                    storage.retain(getsizeof(child)+3*storage.pointer+getsizeof(mask))
                    following[child] = mask
                    seen.add(child)
                    size = getsizeof(following)
                    if size != previous_dict:
                        storage.retain(size-previous_dict)
                        previous_dict = size
                    if getsizeof(seen) != previous_size:
                        storage.refresh()
                        previous_size = getsizeof(seen)
                elif masks is not None:
                    following[child] = old & mask
            attempted += work
            pending -= work
            progress.advance(work,pending)
        if not following:
            break
        storage.retain(storage.tuple_bytes(len(following)))
        layers.append(tuple(following))
        if masks is not None:
            masks = following
    return tuple(layers), attempted
