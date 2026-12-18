"""Negative path certificates. Membership alone never establishes a path."""

from collections import Counter

from .affine_coordinates import AffineBudgetExceeded, compile_matrix_coordinates
from .matrix_residue import compile_matrix_residue
from .permutation_coordinates import position_components


def _odd(image):
    seen = set()
    parity = 0
    for start in image:
        if start in seen:
            continue
        i = start
        while i not in seen:
            seen.add(i)
            i = image[i]
            parity ^= 1
        parity ^= 1
    return parity


def _pair_orbits(seed, moves, target_count, check):
    # Every word permutes ordered pairs within these components, so even
    # repeated labels have an invariant joint histogram on each component.
    n = len(seed)
    if n*n*(len(moves) + target_count + 1) > 100_000:
        return ()

    def induced():
        for move in moves:
            check()
            yield [n*i + j for i in move for j in move]

    orbits = position_components(n*n, induced(), check=check)
    result = []
    for orbit in orbits:
        if len(orbit) < 2 or orbit[0] % n == orbit[0] // n:
            continue
        check()
        pairs = [divmod(k, n) for k in orbit]
        result.append((pairs, Counter((seed[i], seed[j]) for i, j in pairs)))
    return result


def _permutation(graph, targets, check):
    moves = graph.action["generators"]
    seed = graph.start
    blocks = position_components(len(seed), moves, check=check)
    labels = [Counter(seed[i] for i in block) for block in blocks]
    # Sign is observable only on blocks whose symbols distinguish positions.
    signed = [(block, {seed[i]: i for i in block}) for block, counts in zip(blocks, labels)
              if 1 < len(block) == len(counts)]

    def reduce_sign(mask):
        while mask and mask.bit_length() in basis:
            mask ^= basis[mask.bit_length()]
        return mask

    basis = {}
    for move in moves:
        check()
        sign = sum(_odd({i: move[i] for i in block}) << j for j, (block, _) in enumerate(signed))
        residual = reduce_sign(sign)
        if residual:
            basis[residual.bit_length()] = residual
    mismatches = 0
    pairs = None
    pair_mismatches = 0
    for target in targets:
        check()
        if any(Counter(target[i] for i in block) != counts for block, counts in zip(blocks, labels)):
            mismatches += 1
            continue
        sign = sum(_odd({i: index[target[i]] for i in block}) << j
                   for j, (block, index) in enumerate(signed))
        if reduce_sign(sign):
            continue
        if pairs is None:
            pairs = _pair_orbits(seed, moves, len(targets), check)
        if not any(Counter((target[i], target[j]) for i, j in orbit) != counts
                   for orbit, counts in pairs):
            return None
        pair_mismatches += 1
    if pair_mismatches:
        return dict(kind="component_multisets_signs_and_pair_orbits", blocks=len(blocks),
                    signed_blocks=len(signed), sign_rank=len(basis), multiset_mismatches=mismatches,
                    pair_mismatches=pair_mismatches, excluded_targets=len(targets))
    return dict(kind="component_multisets_and_signs", blocks=len(blocks), signed_blocks=len(signed),
                sign_rank=len(basis), multiset_mismatches=mismatches, excluded_targets=len(targets))


def outside_path_domain(graph, targets, check):
    """Return evidence only when every submitted target violates an invariant."""
    n = graph.state_elements
    if not targets or n > 512 or n * (graph.generator_count + len(targets)) > 100_000:
        return None
    if graph.action_kind == "permutation":
        return _permutation(graph, targets, check)
    if n > 64 or n*n*(graph.generator_count + len(targets)) > 250_000:
        return None
    try:
        codec = compile_matrix_coordinates(graph, precompress=False, check=check, maximum_work=250_000)
        if codec is None:
            codec = compile_matrix_residue(graph, span=True, check=check)
        if codec is None:
            codec = compile_matrix_residue(graph, check=check)
    except AffineBudgetExceeded:
        return None
    if codec is None:
        return None
    modulus = getattr(codec, "prime", None) or codec.modulus
    for target in targets:
        check()
        if not all(0 <= x < modulus for x in target):
            continue
        try:
            codec.encode_digits(target)
        except ValueError as exc:
            if str(exc) not in {"STATE_OUTSIDE_AFFINE_HULL", "STATE_OUTSIDE_MATRIX_RESIDUE_BOX"}:
                raise
        else:
            return None
    return dict(kind="invariant_matrix_domain", modulus=modulus, dimension=len(codec.pivot_columns),
                excluded_targets=len(targets))
