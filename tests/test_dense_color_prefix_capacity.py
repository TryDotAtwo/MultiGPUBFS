"""Metadata-only admission above flat CUB bounds; no giant graph or allocation."""

from types import SimpleNamespace

import pytest

from multigpubfs import memory_admission as policy


FLAT_ROWS = 512 * ((1 << 31) - 1)


def color_caps(*, grouped=True):
    caps = dict.fromkeys((
        policy.DENSE_COLOR_ABI, policy.DENSE_LOCAL_COLOR_ABI,
        policy.BITMAP_MIXED_INTERVAL_ABI, policy.BITMAP_MIXED_INTERVAL_COLOR_ABI,
        "segmented_packet_transport_v1",
    ), True)
    caps[policy.DENSE_GROUPED_COLOR_ABI] = grouped
    return caps


@pytest.mark.parametrize(("rows", "grouped", "expected"), [
    ([FLAT_ROWS - 1, FLAT_ROWS], False, "flat"),
    ([FLAT_ROWS, FLAT_ROWS + 1], True, "grouped"),
    ([FLAT_ROWS, FLAT_ROWS + 1], False, None),
])
@pytest.mark.parametrize("budgets", [None, [1 << 62, 1 << 62]])
def test_color_prefix_requires_legal_index_for_every_owner(rows, grouped, expected, budgets):
    storage = policy._dense_color_storage_floor(rows, budgets, color_caps(grouped=grouped))
    if expected is None:
        assert storage is None
        return
    arena, floor, prefix = storage
    assert prefix == expected
    assert arena == [8 * ((count + 31) // 32) for count in rows]
    tiles = [(count + 511) // 512 for count in rows]
    index = ([8 * (count + 1) for count in tiles] if prefix == "flat" else
             [policy.dense_grouped_prefix_bytes(count) for count in tiles])
    assert floor == [size + extra for size, extra in zip(arena, index)]


def test_grouped_color_floor_keeps_physical_rank_and_archive_budget():
    rows = [1, FLAT_ROWS + 1]
    output = [4096, 8192]
    arena, floor, prefix = policy._dense_color_storage_floor(
        rows, None, color_caps(), archive_bytes=output,
    )
    assert prefix == "grouped"
    assert floor[0] == arena[0] + policy.dense_grouped_prefix_bytes(1) + output[0]
    assert policy._dense_color_storage_floor(rows, floor, color_caps(), archive_bytes=output) == (
        arena, floor, prefix,
    )
    for rank in range(len(rows)):
        budgets = floor.copy()
        budgets[rank] -= 1
        assert policy._dense_color_storage_floor(rows, budgets, color_caps(), archive_bytes=output) is None


def product_metadata(domain, world):
    memory = policy.TraversalMemory(
        "permutation_bitmap", "atomic", "TEST_CERTIFIED_DOMAIN",
        {} if world == 1 else {"transport": "compact"}, policy.WorkerPlan(direct_rank="1"),
    )
    return policy.RankedDenseArm(memory, domain)


@pytest.mark.parametrize("world", [1, 3])
@pytest.mark.parametrize(("extra", "grouped", "prefix"), [
    (0, False, "flat"), (1, True, "grouped"), (1, False, None),
])
def test_direct_color_templates_pin_the_supported_prefix(world, extra, grouped, prefix):
    domain = world * FLAT_ROWS + extra
    product = product_metadata(domain, world)
    caps = color_caps(grouped=grouped)
    arms = policy._dense_color_arms(None, product.memory, domain, product, caps, {}, world)
    assert set(arms) == (set() if prefix is None else {policy.DENSE_COLOR_CONTROL, policy.DENSE_COLOR_ARM})
    for arm in arms.values():
        assert arm.domain == domain
        assert arm.memory.workers.dense_prefix == prefix
        assert arm.memory.workers.dense_active_index == "0"
    assert policy._dense_color_arms(
        None, product.memory, domain, product, caps, {"MGBFS_BITMAP_DENSE_PREFIX": "grouped"}, world,
    ) == {}


@pytest.mark.parametrize("grouped", [True, False])
def test_mixed_interval_color_templates_obey_the_same_owner_limit(grouped, monkeypatch):
    from multigpubfs import owner_layout_evidence, permutation_coordinates

    domain = 2 * FLAT_ROWS + 1
    product = product_metadata(domain, 2)
    monkeypatch.setattr(policy, "_native_xor_orbit", lambda *_: None)
    monkeypatch.setattr(permutation_coordinates.PermutationCoordinates, "compile",
                        lambda _: SimpleNamespace(domain=domain))
    monkeypatch.setattr(owner_layout_evidence, "mixed_interval_available", lambda *_, **__: True)
    arms = policy._dense_mixed_interval_arms(None, product, color_caps(grouped=grouped), {}, 2, False, None)
    assert policy.DENSE_MIXED_INTERVAL_ARM in arms
    colors = {key: arm for key, arm in arms.items() if key in (
        policy.DENSE_INTERVAL_COLOR_ARM, policy.DENSE_INTERVAL_COLOR_CONTROL,
    )}
    assert len(colors) == (2 if grouped else 0)
    assert all(arm.memory.workers.dense_prefix == "grouped" for arm in colors.values())
    assert all(arm.memory.workers.dense_active_index == "0" for arm in colors.values())


@pytest.mark.parametrize("grouped", [True, False])
def test_shared_coordinate_catalog_can_keep_only_grouped_two_bit_capacity(grouped):
    # Recognition is outside this consumer: supply a certified-domain metadata
    # stub, as for live native admission. No 2**40-sized object is constructed.
    codec = policy.CYCLIC_PHASE_COORDINATES
    coordinates = SimpleNamespace(domain=2 * (1 << 40), encode=lambda _: 1)
    graph = SimpleNamespace(start=(0,), state_elements=1, generator_count=1)
    caps = dict(color_caps(grouped=grouped), **{codec.capability: True})
    diagnostics = {}
    result = policy._coordinate_dense_catalog(
        graph, "balanced", codec, coordinates, caps, {}, [{"free_bytes": 300 << 30}] * 2,
        direct=True, save_all_states=False, diagnostics=diagnostics,
    )
    if not grouped:
        assert result is None
        assert diagnostics["status"] == "EXCLUDED"
        return
    assert result is not None and not result.alternatives
    assert result.recipe.frontier_bits == 2
    assert result.memory.workers.dense_prefix == "grouped"
    assert result.memory.workers.dense_active_index == "0"
    assert diagnostics["native_admission_required"] is True
    assert diagnostics["plane_bytes_by_rank"] == [384 << 30] * 2
