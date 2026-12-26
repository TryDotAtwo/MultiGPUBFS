import json
from dataclasses import replace

import pytest

from multigpubfs import GraphDefinition, memory_admission as policy
from multigpubfs.affine_coordinates import compile_permutation_coordinates
from multigpubfs.physical_coordinates import certify_affine_basis


def test_cyclic_rank29_auto_compiles_native_layout_across_the_last_warp_lane_bit():
    # Bit 0 selects the owner, 1..6 a bit, 7..11 a lane. The original 44
    # moves all read distinct (owner, tile) pairs. Changing bit 12 by bit 11
    # brings each of the first 16 pairs into the same 32-word source tile.
    difference = (1 << 11) | (1 << 12)
    masks = [mask for j in range(13, 29) for mask in (1 << j, (1 << j) ^ difference)]
    masks.append(1)
    masks.extend((1 << i) | (1 << 13) | (1 << (13 + i)) for i in range(1, 12))
    graph = GraphDefinition.permutation(
        [[i ^ ((mask >> (i // 2)) & 1) for i in range(58)] for mask in masks], [0, 1] * 29,
    )
    features = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        policy.BITMAP_AFFINE_ABI, policy.BITMAP_AFFINE_BINARY_ABI, policy.BITMAP_MIXED_WIDE_ABI,
        policy.BITMAP_AFFINE_LAYOUT_ABI, "segmented_packet_transport_v1", "bitmap_dense_product_rank_v1",
        "bitmap_dense_mixed_rank_v1", "bitmap_dense_xor_pull_v1", "bitmap_dense_xor_grouped_pull_v1",
        "bitmap_dense_xor_sparse_pull_v1",
    ), True)
    diagnostics = {}
    arm = policy.automatic_affine_coordinates(
        graph, "balanced", features, {}, {}, lambda: [{"free_bytes": 2 << 30}] * 2,
        adapter="cyclic", compact_allowed=True, diagnostics=diagnostics,
    )
    assert arm is not None and arm.rank_domain == 1 << 29, diagnostics.get("reason")
    # A single remote peer fits the 32 MiB workspace exactly. Without that
    # exchange ABI, the 64 MiB all-gather must still be rejected.
    assert not policy._binary_coordinate_pull_available(
        arm.recipe.certificate, arm.rank_domain, 2,
        {**features, "bitmap_dense_xor_sparse_pull_v1": False}, {}, False,
    )
    assert policy.affine_binary_pull_groups(arm.recipe.certificate, 2) is None
    grouped_plans = [plan for plan in arm.alternatives if plan.recipe.grouped_pull]
    # All constructed bases have distinct names and matching controls.
    available = {plan.recipe.candidate for plan in (arm, *arm.alternatives)}
    signatures = set()
    objectives = set()
    for grouped in grouped_plans:
        recipe = grouped.recipe
        proposal = recipe.proposal
        objectives.add(proposal["construction"])
        assert recipe.execution_control in available
        assert proposal["proposed_model_cost"] is None
        request = json.loads(grouped.memory.compile_launch({})[1][policy.DENSE_AFFINE_LAYOUT_ENV])
        assert request["r"] == 29 and request["owner_axes"] == [0]
        transform = tuple(sum(bit << i for i, bit in enumerate(row)) for row in request["transform"])
        assert transform not in signatures
        signatures.add(transform)
        changed = [sum(((row & mask).bit_count() & 1) << i for i, row in enumerate(transform)) for mask in masks]
        assert [mask & 1 for mask in changed] == [mask & 1 for mask in masks]
        groups = len({(mask & 1, mask >> 12) for mask in changed})
        assert groups == proposal["after"]["source_tiles"]
        assert recipe.pull_grouping == (groups, len(masks), 8 * (2 * len(masks) + 1 + 4 * groups))
    assert objectives == {"sources", "moves"}
    # Compare to the explicit reversible single-row witness from the example.
    reference = {((m & 1), (m ^ (((m >> 11) & 1) << 12)) >> 12) for m in masks}
    assert min(p.recipe.pull_grouping[0] for p in grouped_plans) <= len(reference)


def test_all_labels_contribute_to_the_difference_flag_independently_of_order():
    from multigpubfs.physical_coordinates import AffineLayoutHardware

    # A pair with unit frequency occurs only after the repeated first move.
    # All three low-weight masks must be considered even for tied labels.
    masks = [1] * 21 + [8, 13, 14, 2, 4]
    plans = []
    for order in (masks, list(reversed(masks))):
        graph = GraphDefinition.permutation(
            [[i ^ ((m >> (i // 2)) & 1) for i in range(8)] for m in order], [0, 1] * 4)
        source = compile_permutation_coordinates(graph)
        plan = source.compile_layout(AffineLayoutHardware(owner_axes=(0,), word_bits=1, lane_bits=1),
                                     strategy="sources")
        assert len(plan.selected_cost.routes) == len(masks)
        assert plan.selected_cost.total is None and plan.selected_cost.evidence == "STRUCTURAL_COUNTS"
        plans.append(plan)
    assert plans[0].transform == plans[1].transform
    assert plans[0].selected_cost.distinct_source_tiles < plans[0].baseline_cost.distinct_source_tiles


def test_binary_translation_proof_checks_physical_actions_beyond_the_seed():
    source = compile_permutation_coordinates(GraphDefinition.permutation(
        [[1, 0, 2, 3], [0, 1, 3, 2]], [0, 1, 0, 1],
    ))
    transform = ((1, 1), (0, 1))
    assert certify_affine_basis(source, transform).c == ((1, 0), (1, 1))
    # The last generator sends the origin to (0,1,1,0). Swapping its equal
    # outputs there preserves the seed delta but breaks L_g B' = B'.
    first, last = source.linear_maps
    wrong = (last[0], last[2], last[1], last[3])
    with pytest.raises(ValueError, match="AFFINE_BASIS_ACTION_PROOF"):
        certify_affine_basis(replace(source, linear_maps=(first, wrong)), transform)
