"""Matched affine generation with either fixed owner digits or exact repartition."""

import json

import pytest

from multigpubfs import GraphDefinition, memory_admission as policy
from multigpubfs.affine_coordinates import AffineBudgetExceeded, compile_matrix_coordinates, compile_permutation_coordinates
from multigpubfs.execution_selection import _screening_cohort
from multigpubfs.physical_coordinates import AffineLayoutHardware, compile_delta_layout


def _actions(p, width, *, mixed=True, extra_labels=False):
    # S=diag(1,I+J), J all ones. Since p divides width-1, S^-1=diag(1,I-J).
    assert (width - 1) % p == 0
    n = width + 1
    shift = int(mixed)
    vectors = [[(int(i == j) + shift * int(0 < i < width and j > 0)) % p
                for i in range(n)] for j in range(width)]
    duals = [[(int(i == j) - shift * int(0 < i < width and j > 0)) % p
              for i in range(n)] for j in range(width)]
    seed = [0] * width + [1]
    moves = []
    for conditional in (False, True):
        for j, image in enumerate(vectors):
            probe = duals[(j + 1) % width] if conditional else seed
            moves.append(([(int(a == b) + image[a] * probe[b]) % p
                           for a in range(n) for b in range(n)], p))
    if extra_labels:
        moves += [moves[width + 1], ([int(a == b) for a in range(n) for b in range(n)], p)]
    return GraphDefinition.matrix(n, 1, moves, seed)


def _catalog(graph, world, *, features=None, env=None, adapter="matrix", topology=None):
    caps = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        policy.BITMAP_AFFINE_ABI, policy.BITMAP_AFFINE_BINARY_ABI, policy.BITMAP_MIXED_WIDE_ABI,
        policy.BITMAP_AFFINE_LAYOUT_ABI, policy.BITMAP_AFFINE_SPARSE_ABI, policy.LOCAL_DIRECT_RANK_ABI,
        "segmented_packet_transport_v1", "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1",
    ), True)
    diagnostics = {}
    first = policy.automatic_affine_coordinates(
        graph, "balanced", {**caps, **(features or {})}, env or {}, {}, lambda: [{"free_bytes": 3 << 30}] * world,
        adapter=adapter, compact_allowed=True, diagnostics=diagnostics, topology=topology,
    )
    assert first is not None, diagnostics.get("reason")
    return {arm.recipe.candidate: arm for arm in (first, *first.alternatives)}


@pytest.mark.parametrize("p,width,world", [(2, 5, 2), (3, 4, 3), (3, 4, 1)])
def test_delta_program_preserves_every_labeled_step_owner_and_inverse(p, width, world):
    graph = _actions(p, width, extra_labels=True)
    original = compile_matrix_coordinates(graph, precompress=False)
    program = policy.affine_binary_program if p == 2 else policy.affine_sparse_program
    layout = compile_delta_layout(original, AffineLayoutHardware(owner_axes=() if world == 1 else (0,)),
                                  program=program)
    coordinates = layout.coordinates
    assert layout.selected_cost.total < layout.baseline_cost.total
    assert coordinates.domain == original.domain == p ** width
    assert coordinates.labels == original.labels
    for rank in range(original.domain):
        state = original.decode(rank)
        transformed = coordinates.encode(state)
        assert coordinates.decode(transformed) == state
        assert transformed % world == rank % world
        for label in range(graph.generator_count):
            assert coordinates.decode(coordinates.step(transformed, label)) == tuple(
                graph.successor(list(state), label))
    arms = _catalog(graph, world)
    assert any(arm.recipe.coordinate_control in arms for arm in arms.values())


@pytest.mark.parametrize("prime,width,world", [(3, 4, 2), (5, 6, 2), (3, 4, 6)])
def test_cyclic_layout_binds_world_and_repartitions_the_exact_rank(prime, width, world):
    from multigpubfs.launch import _check_affine_matrix_receipt
    from multigpubfs.physical_coordinates import certify_affine_basis

    graph = _actions(prime, width, extra_labels=True)
    control = "ranked_dense_affine_matrix_sparse"
    layout = "ranked_dense_affine_matrix_layout_sparse"
    old = _catalog(graph, world)
    assert control in old and layout not in old
    caps = {policy.BITMAP_AFFINE_CYCLIC_LAYOUT_ABI: True}
    arms = _catalog(graph, world, features=caps)
    chosen = arms[layout]
    assert chosen.recipe.coordinate_control == control
    environment = chosen.memory.compile_launch({})[1]
    request = json.loads(environment[policy.DENSE_AFFINE_LAYOUT_ENV])
    assert request["schema"] == 2 and request["owner_axes"] == []
    assert request["owner_mode"] == "cyclic_rank" and request["owner_world"] == world
    certificate = chosen.recipe.certificate
    assert certificate["layout"]["execution_status"] == "NATIVE_CYCLIC_LAYOUT_V2"
    assert certificate["layout"]["canonical"] == arms[control].recipe.certificate
    report = dict(bitmap_coordinate_codec="affine-layout-v1", bitmap_affine_coordinates=certificate,
                  bitmap_domain=prime ** width)
    _check_affine_matrix_receipt(graph, [report] * world, "matrix", environment, caps)
    with pytest.raises(RuntimeError, match="LAYOUT_CANONICAL_BINDING"):
        _check_affine_matrix_receipt(graph, [report] * (world + 1), "matrix", environment, caps)
    source = compile_matrix_coordinates(graph, precompress=False)
    changed = certify_affine_basis(source, request["transform"])
    # GF(3) exercises all edges. For the larger GF(5) domain check unit
    # directions and the last local word across the rank boundary.
    rows = range(source.domain) if prime == 3 else [0, *(prime ** i for i in range(width)), source.domain - 1]
    reassigned = False
    for rank in rows:
        state = source.decode(rank)
        transformed = changed.encode(state)
        reassigned |= rank % world != transformed % world
        for label in range(graph.generator_count):
            local, owner = divmod(changed.step(transformed, label), world)
            assert changed.decode(local * world + owner) == tuple(graph.successor(list(state), label))
    assert reassigned


def test_physical_binary_case_has_a_matched_operator_and_unchanged_owner_digit():
    arms = _catalog(_actions(2, 21), 2)
    control, changed = "ranked_dense_affine_matrix_binary", "ranked_dense_affine_matrix_layout_binary"
    before, after = arms[control], arms[changed]
    assert before.recipe.operator_certificate["program_words"] == 892
    assert after.recipe.operator_certificate["program_words"] == 172
    assert after.recipe.coordinate_control == control
    assert after.recipe.certificate["layout"]["canonical"] == before.recipe.certificate
    assert after.rank_domain == before.rank_domain == 1 << 21
    # At this width the tagged table exceeds the CUDA limit. Its control
    # is materialized and the sparse decoders operate on both bases.
    assert any(arm.recipe.generation == "materialized" and arm.recipe.coordinate_control
               for arm in arms.values())
    for arm in arms.values():
        if arm.recipe.coordinate_control in arms:
            other = arms[arm.recipe.coordinate_control].recipe
            assert (arm.recipe.operator, arm.recipe.generation) == (other.operator, other.generation)
    launch = after.memory.compile_launch({})[1]
    request = json.loads(launch[policy.DENSE_AFFINE_LAYOUT_ENV])
    assert request["owner_axes"] == [0] and request["transform"][0] == [1] + [0] * 20
    assert launch[policy.DENSE_AFFINE_BINARY_ENV] == launch["MGBFS_DENSE_PRODUCT_RANK"] == "1"
    recipes = {key: arm.recipe.evidence() for key, arm in arms.items()}
    assert recipes[changed]["coordinate_proposal"]["model_target"] == "AFFINE_DELTA_PROGRAM_WORDS"
    assert _screening_cohort(("current", "other", control, changed), 3, "balanced",
                             dense_recipes=recipes) == ("current", control, changed)


def test_permutation_hull_is_not_a_full_orbit_certificate():
    moves = []
    for i, j in [(1, 2), (1, 3), (1, 4), (0, 5), (0, 1)]:
        move = list(range(6))
        move[i], move[j] = j, i
        moves.append(move)
    graph = GraphDefinition.permutation(moves, [1, 0, 0, 0, 0, 0])
    source = compile_permutation_coordinates(graph)
    layout = compile_delta_layout(source, AffineLayoutHardware(owner_axes=(0,)), program=policy.affine_binary_program)
    coordinates = layout.coordinates
    assert coordinates.domain == 32 and not coordinates.full_orbit
    assert len({coordinates.encode(tuple(int(i == bit) for i in range(6))) for bit in range(6)}) == 6
    assert any(arm.recipe.coordinate_control for arm in _catalog(graph, 2, adapter="permutation").values())


def test_delta_search_respects_missing_abi_pins_and_unproved_geometry():
    graph = _actions(2, 5)
    source = compile_matrix_coordinates(graph, precompress=False)
    with pytest.raises(AffineBudgetExceeded):
        compile_delta_layout(source, AffineLayoutHardware(), program=policy.affine_binary_program, maximum_work=1)
    # The unmodified local chain is already upper unitriangular. The
    # dual basis reverses its digit order without changing owner bits.
    plain = _actions(2, 5, mixed=False)
    alternatives = _catalog(plain, 2)
    dual = [arm for key, arm in alternatives.items() if "_dual_flag" in key]
    assert dual
    original = compile_matrix_coordinates(plain, precompress=False)
    from multigpubfs.physical_coordinates import certify_affine_basis
    for arm in dual:
        assert arm.recipe.coordinate_control in alternatives
        matrix = tuple(map(tuple, arm.recipe.certificate["layout"]["transform"]))
        changed = certify_affine_basis(original, matrix)
        ranks = [changed.encode(original.decode(i)) for i in range(original.domain)]
        assert sorted(ranks) == list(range(original.domain))
        assert any(i != j for i, j in enumerate(ranks))
        assert all(i % 2 == j % 2 for i, j in enumerate(ranks))
    for arms in (
        _catalog(graph, 3),
        _catalog(graph, 2, features={policy.BITMAP_AFFINE_LAYOUT_ABI: False}),
        _catalog(graph, 2, env={policy.DENSE_AFFINE_LAYOUT_ENV: "0"}),
    ):
        assert not any(arm.recipe.coordinate_control for arm in arms.values())
    # Disabling one decoder does not disable the basis or the other decoder.
    plans = _catalog(graph, 2, env={policy.DENSE_AFFINE_BINARY_ENV: "0"})
    assert all(arm.memory.workers.affine_binary is None for arm in plans.values())
    assert any(arm.recipe.coordinate_control and arm.recipe.operator == policy.AFFINE_SPARSE_GENERATION
               for arm in plans.values())


def test_binary_owner_flag_changes_the_label_cut_on_the_actual_launch_path():
    from multigpubfs.launch import _check_affine_matrix_receipt
    from multigpubfs.physical_coordinates import certify_affine_basis

    masks = [1, 1, 1, 2, 4, 3]
    moves = [([int(i == j) ^ int(i < 3 and j == 3 and m >> i & 1)
               for i in range(4) for j in range(4)], 2) for m in masks]
    graph = GraphDefinition.matrix(4, 1, moves, [0, 0, 0, 1])
    features = {policy.BITMAP_AFFINE_CYCLIC_LAYOUT_ABI: True}
    plans = _catalog(graph, 2, features=features)
    original = compile_matrix_coordinates(graph, precompress=False)
    alternative = next(p for p in plans.values() if p.recipe.operator and
                       (p.recipe.proposal or {}).get("construction") == "owner")
    assert alternative.recipe.coordinate_control in plans
    env = alternative.memory.compile_launch({})[1]
    request = json.loads(env[policy.DENSE_AFFINE_LAYOUT_ENV])
    assert request["schema"] == 2 and request["owner_world"] == 2
    changed = certify_affine_basis(original, request["transform"])
    report = dict(bitmap_coordinate_codec="affine-layout-v1", bitmap_affine_coordinates=alternative.recipe.certificate,
                  bitmap_domain=original.domain)
    _check_affine_matrix_receipt(graph, [report] * 2, "matrix", env, features)
    proposal = alternative.recipe.proposal
    from multigpubfs.resident_route import _measured_cut, _replay_bounds
    assert _measured_cut(proposal)
    bound = _replay_bounds(proposal, original.domain)
    assert bound["rank_cut"] == (original.domain * proposal["after"]["remote_labels"],) * 2
    assert proposal["basis_proof"]["canonical_measure"]["total"] == original.domain * proposal["before"]["remote_labels"]
    for rank in range(original.domain):
        mapped = changed.encode(original.decode(rank))
        before = after = 0
        for label in range(len(masks)):
            target = original.step(rank, label)
            encoded = changed.step(mapped, label)
            assert changed.decode(encoded) == original.decode(target)
            before += (rank ^ target) & 1
            after += (mapped ^ encoded) & 1
        assert before == proposal["before"]["remote_labels"]
        assert after == proposal["after"]["remote_labels"]
        # The masks span the whole space. A nonzero owner bit must change
        # on at least one label. This construction attains that bound here.
        assert after == 1 < before


@pytest.mark.parametrize("translation", [False, True])
def test_explicit_delta_coexists_with_shorter_wire_programs_and_roundtrips(translation):
    from dataclasses import replace
    from multigpubfs.api import _execution_arm_identity
    from multigpubfs.autotune import _configuration_digest
    from multigpubfs.traversal_catalog import TraversalCatalog

    # One reset and one translation span the same one-dimensional GF(2)
    # hull in separate inputs. The old native programs are tagged and XOR.
    graph = (GraphDefinition.matrix(2, 1, [([1, 1, 0, 1], 2)], [0, 1]) if translation else
             GraphDefinition.matrix(1, 1, [([0], 2)], [1]))
    caps = {policy.BITMAP_AFFINE_DELTA_ABI: True}
    key = "ranked_dense_affine_matrix"
    legacy = _catalog(graph, 2)
    expected = {key, key + "_materialized"}
    if translation:
        expected.add(key + "_binary")
        assert legacy[key + "_binary"].recipe.operator_certificate["mode"] == "xor-masks-v1"
    assert set(legacy) == expected
    arms = _catalog(graph, 2, features=caps)
    assert set(arms) == expected | {key + "_binary_delta", key + "_sparse_delta"}
    assert arms[key].recipe.generation == "direct"
    assert arms[key + "_materialized"].recipe.generation == "materialized"
    request = policy.TraversalRequest.build(
        graph, "balanced", "auto", policy.TraversalOutput.LAYER_COUNTS,
        caps, {}, {}, world=2, compact_allowed=True)
    plans = {name: replace(arm, alternatives=()) for name, arm in arms.items()}
    catalog = TraversalCatalog.freeze(request, None, None, plans, {}, portfolio=True, resources={}, context={})
    restored = TraversalCatalog.receive(catalog.wire(), request, context={}).plans({})[3]
    identities = set()
    for suffix, mode in (("_binary_delta", "binary-delta-rows-v1"), ("_sparse_delta", "prime-delta-rows-v1")):
        plan = restored[key + suffix]
        assert _execution_arm_identity(plan) == _execution_arm_identity(plans[key + suffix])
        operator = plan.recipe.operator
        program = plan.recipe.operator_certificate
        assert program["mode"] == mode and program["mixed_rank_action"] is True
        assert program["program_words"] > (1 if translation else 6)
        assert program == policy.coordinate_generation_program(operator, plan.recipe.certificate)
        environment = plan.memory.compile_launch({})[1]
        assert environment[operator.environment] == environment["MGBFS_DENSE_PRODUCT_RANK"] == "1"
        assert environment[policy.DENSE_AFFINE_PROGRAM_ENV] == "delta"
        assert policy.traversal_policy_environment(environment)[policy.DENSE_AFFINE_PROGRAM_ENV] == "delta"
        assert policy.DENSE_AFFINE_PROGRAM_ENV in policy.coordinate_environment_keys()
        negotiated = {**caps, operator.capability: True}
        policy.check_affine_generation_request(environment, negotiated)
        with pytest.raises(RuntimeError, match="BITMAP_AFFINE_DELTA_NATIVE_ABI_MISSING"):
            policy.check_affine_generation_request(environment, {operator.capability: True})
        with pytest.raises(RuntimeError, match="NATIVE_ABI_MISSING"):
            policy.check_affine_generation_request(environment, caps)
        identities.add(_configuration_digest(environment))
        old = dict(environment)
        old.pop(policy.DENSE_AFFINE_PROGRAM_ENV)
        assert _configuration_digest(environment) != _configuration_digest(old)
    assert len(identities) == 2


def test_matched_program_replay_keeps_each_distinct_program_across_q():
    from copy import deepcopy
    from multigpubfs.resident_route import _program_choices

    graph = _actions(2, 5, extra_labels=True)
    arms = _catalog(graph, 2, features={policy.BITMAP_AFFINE_DELTA_ABI: True})
    control = "ranked_dense_affine_matrix"
    layout = control + "_layout"
    recipes = {key: arm.recipe.evidence() for key, arm in arms.items()}
    attempts = []
    for key in (control, layout):
        assert key + "_materialized" in arms
        assert key + "_binary" not in arms and key + "_sparse" not in arms
        assert arms[key].recipe.generation == "direct"
        proof = recipes[key]["coordinate_certificate"]
        attempts.append(dict(candidate=key, cyclic_phase_rank=dict(certificate=proof, generation="compact-mixed")))
    evidence = dict(attempts=attempts, candidates=list(arms), dense_plan_recipes=recipes)
    expected = [{key: key + suffix for key in (control, layout)} for suffix in ("_binary_delta", "_sparse_delta")]
    offers = list(_program_choices(evidence))
    assert [group for group, delta in offers] == expected
    for group, delta in offers:
        assert delta == max(arms[other].recipe.operator_certificate["program_bytes"]
                            - 8 * (4 + graph.generator_count * (5 + 5 ** 2)) for other in group.values())
    wrong = deepcopy(evidence)
    wrong["dense_plan_recipes"][layout + "_binary_delta"]["generation_operator"]["certificate"]["schema"] = True
    assert [group for group, delta in _program_choices(wrong)] == expected[1:]
    wrong = deepcopy(evidence)
    wrong["attempts"][0]["cyclic_phase_rank"]["generation_operator"] = recipes[control + "_binary_delta"]["generation_operator"]
    assert not list(_program_choices(wrong))


@pytest.mark.parametrize("binary", [True, False])
def test_forced_program_limit_is_physical_and_never_turns_into_tagged(binary):
    # Binary has 4 header words plus 2 per changed row. Prime sparse
    # needs 5 header words and 6 more for one nonzero bias, row and entry.
    # Both add three words per label. Place the final label on the ABI boundary.
    compiler = policy.affine_binary_program if binary else policy.affine_sparse_program
    resets = 2 if binary else 1
    header = 4 + 2 * resets if binary else 5 + 6 * resets
    labels, residue = divmod(policy.AFFINE_PROGRAM_WORDS - header, 3)
    assert residue == 0
    proof = dict(prime=2 if binary else 3, basis=[[1]],
                 move_linear=[[[0]]] * resets + [[[1]]] * (labels - resets),
                 move_deltas=[[1]] * resets + [[0]] * (labels - resets))
    assert compiler(proof, require_delta=True)["program_words"] == policy.AFFINE_PROGRAM_WORDS
    proof["move_linear"].append([[1]])
    proof["move_deltas"].append([0])
    assert compiler(proof)["mode"] == "tagged-affine-v1"
    assert compiler(proof, require_delta=True, limit=policy.AFFINE_PROGRAM_WORDS + 3) is None
    codec = policy.AFFINE_COORDINATES[0]
    op = policy.AFFINE_BINARY_DELTA_GENERATION if binary else policy.AFFINE_SPARSE_DELTA_GENERATION
    caps = dict.fromkeys((op.capability, policy.BITMAP_AFFINE_DELTA_ABI, policy.BITMAP_MIXED_WIDE_ABI,
                          "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1"), True)
    programs, rejected = policy._affine_generation_catalog(codec, proof, caps, {})
    assert op not in programs
    assert rejected[op] == dict(status="EXCLUDED", reason="AFFINE_GENERATION_PROGRAM_LIMIT",
                                program_words=policy.AFFINE_PROGRAM_WORDS + 3,
                                maximum_words=policy.AFFINE_PROGRAM_WORDS)


def _local_receipt(arm, layers):
    plan = arm.recipe
    rank = dict(bitmap_domain=arm.rank_domain, bitmap_coordinate_codec=plan.coordinates.receipt_codec,
                bitmap_affine_coordinates=plan.certificate, product_route_generators=len(plan.certificate["move_linear"]),
                dense_local_direct_rank=True, dense_local_direct_action="mixed", remote_records_sent=0,
                bitmap_frontier="dense", resident_codec="dense-ranked-v1", bitmap_owner_rows=arm.rank_domain,
                bitmap_owner_page=0, bitmap_logical_owner=0, bitmap_storage_bits_per_state=3,
                bitmap_storage_bytes=24 * ((arm.rank_domain + 63) // 64))
    rank[plan.operator.receipt_field] = plan.operator_certificate
    return dict(world=1, segment_memory_by_rank=[rank], status="COMPLETE", reason="FRONTIER_EXHAUSTED",
                layer_sizes=layers)


def test_program_limit_can_be_crossed_before_any_canonical_kernel_is_available():
    from multigpubfs import execution_selection as selection

    graph = _actions(2, 21, extra_labels=True)
    # The prime-sparse decoder is the only available direct implementation;
    # a local launch cannot materialize. A second rank permits materialization
    # but still cannot make an oversized canonical program executable.
    caps = {policy.BITMAP_AFFINE_BINARY_ABI: False, policy.BITMAP_AFFINE_DELTA_ABI: True}
    for world in (1, 2):
        arms = _catalog(graph, world, features=caps)
        direct = [arm for arm in arms.values() if arm.recipe.generation == "direct"]
        assert direct
        assert any(arm.recipe.generation == "materialized" for arm in arms.values()) == (world > 1)
        arm = direct[0]
        plan = arm.recipe
        assert plan.operator == policy.AFFINE_SPARSE_DELTA_GENERATION
        assert plan.coordinate_control is None and plan.unrepresentable_control not in arms
        assert selection.admission_only_execution_eligible(plan.candidate)
        assert plan.candidate not in selection._comparison_controls(tuple(arms))
        certificate = plan.certificate
        before = certificate["layout"]["canonical"]
        assert policy.affine_sparse_program(before, require_delta=True) is None
        assert policy.affine_tagged_program_bytes(before) > policy.AFFINE_PROGRAM_WORDS * 8
        barrier = plan.evidence()["coordinate_proposal"]["canonical_program_barrier"]
        assert barrier["reason"] == "AFFINE_GENERATION_PROGRAM_LIMIT"
        assert barrier["canonical_words"] > policy.AFFINE_PROGRAM_WORDS >= barrier["installed_words"]
        assert plan.operator_certificate["original_generators"] == graph.generator_count
        if world == 1:
            rank = _local_receipt(arm, [])["segment_memory_by_rank"][0]
            phase = selection._coordinate_recipe_evidence(
                dict(world=1, segment_memory_by_rank=[rank]), arm.rank_domain, plan.evidence(), candidate=plan.candidate)
            assert phase["generation"] == "local-mixed"


def test_old_auto_mode_barrier_preserves_exact_result_without_a_layout_speed_claim():
    from copy import deepcopy
    from time import monotonic
    from multigpubfs import execution_selection as selection

    # M = I + J over GF(2) has rank-one displacement but every coefficient
    # changes. A full set of independent translations gives a nontrivial
    # reference BFS. A single image axis suffices to encode all changed rows.
    width = 8
    moves = []
    for digit in range(width):
        rows = [[int(i != j) for j in range(width)] + [int(i == digit)] for i in range(width)]
        rows.append([0] * width + [1])
        moves.append(([v for row in rows for v in row], 2))
    graph = GraphDefinition.matrix(width + 1, 1, moves, [0] * width + [1])
    arms = _catalog(graph, 1)
    arm = next(arm for arm in arms.values() if arm.recipe.unrepresentable_control
               and arm.recipe.operator == policy.AFFINE_SPARSE_GENERATION)
    key = arm.recipe.candidate
    recipe = arm.recipe.evidence()
    barrier = recipe["coordinate_proposal"]["canonical_program_barrier"]
    assert barrier["reason"] == "AFFINE_AUTO_DECODER_MODE_MISMATCH"
    assert barrier["canonical_mode"] == "tagged-affine-v1" and barrier["installed_mode"] == "prime-delta-rows-v1"
    assert arm.recipe.unrepresentable_control not in arms
    layers = list(map(len, graph.exact_layers(arm.rank_domain)))
    report = _local_receipt(arm, layers)
    check = selection._coordinate_recipe_evidence
    phase = check(report, arm.rank_domain, recipe, candidate=key)
    assert phase is not None

    # The actual selector consumes the standalone kernel with no invented
    # canonical timing. The test harness supplies exact counts and a receipt.
    def launch(candidate, _target, _depth, _deadline):
        if candidate == key:
            return dict(report, bfs_seconds=1.)
        return dict(report, segment_memory_by_rank=[{}], bfs_seconds=2.)

    winner, decision = selection.choose_execution(
        graph, ("ranked_dense", key), "balanced", monotonic() + 3, launch,
        dense_domains={key: arm.rank_domain}, dense_recipes={key: recipe},
    )
    assert winner == key, (decision["status"], [(r["candidate"], r.get("reason")) for r in decision["attempts"]])
    assert key not in decision.get("coordinate_layout_comparisons", {})
    assert selection.confirms_execution(decision, report)
    assert decision["production_layout_feasibility"] == barrier
    assert decision["production_direct_rank_confirmed"] and decision["speed_status"] == "UNVERIFIED"
    missing = deepcopy(report)
    del missing["segment_memory_by_rank"][0][arm.recipe.operator.receipt_field]
    with pytest.raises(RuntimeError, match="AFFINE_STANDALONE_EXECUTION_MISMATCH"):
        selection.confirms_execution(decision, missing)
    assert not selection.confirms_execution(dict(decision, coordinate_layout_comparisons={key: {}}), report)
    # Even jointly changing the recorded recipe and every rank's receipt
    # must fail. Swap two distinct biases of the same support size.
    altered = deepcopy(recipe)
    proof = altered["coordinate_certificate"]
    biases = proof["move_deltas"]
    i, j = next((i, j) for i in range(width) for j in range(i)
                if biases[i] != biases[j] and sum(biases[i]) == sum(biases[j]))
    biases[i], biases[j] = biases[j], biases[i]
    wrong = deepcopy(report)
    wrong["segment_memory_by_rank"][0]["bitmap_affine_coordinates"] = proof
    assert arm.recipe.operator_certificate == policy.affine_sparse_program(proof)
    assert check(wrong, arm.rank_domain, altered, candidate=key) is None
    assert check(report, arm.rank_domain, dict(recipe, coordinate_request_digest="0" * 64), candidate=key) is None
    altered = deepcopy(recipe)
    altered["coordinate_proposal"]["canonical_program_barrier"]["canonical_words"] += 1
    assert check(report, arm.rank_domain, altered, candidate=key) is None

    # A new ABI can force the same sparse mode on both sides. Merely
    # omitting its canonical measurement must not create a standalone plan.
    modern = _catalog(graph, 1, features={policy.BITMAP_AFFINE_DELTA_ABI: True})
    matched = next(a for a in modern.values() if a.recipe.coordinate_control
                   and a.recipe.operator == policy.AFFINE_SPARSE_DELTA_GENERATION)
    assert matched.recipe.coordinate_control in modern
    assert not selection.admission_only_execution_eligible(matched.recipe.candidate)
    assert not any(a.recipe.unrepresentable_control for a in modern.values())
    forged = matched.recipe.evidence()
    alias = matched.recipe.candidate + "_standalone"
    forged.update(coordinate_control=None, coordinate_plan=alias, coordinate_proposal=recipe["coordinate_proposal"])
    assert check(_local_receipt(matched, layers), matched.rank_domain, forged, candidate=alias) is None


@pytest.mark.parametrize("p", [2, 3])
def test_common_flag_for_noncommuting_shears_reaches_catalog(p):
    # Translations span the hull. The two shears form a chain in the
    # opposite order to the original coordinates. Add a repeated label.
    edges = [(0, 3), (1, 3), (2, 3), (1, 0), (2, 1), (1, 0)]
    moves = [([int(i == j) + int((i, j) == edge) for i in range(4) for j in range(4)], p)
             for edge in edges]
    graph = GraphDefinition.matrix(4, 1, moves, [0, 0, 0, 1])
    source = compile_matrix_coordinates(graph, precompress=False)
    program = policy.affine_binary_program if p == 2 else policy.affine_sparse_program
    plan = compile_delta_layout(source, AffineLayoutHardware(), program=program, strategy="flag")
    changed = plan.coordinates
    assert all(m[i][j] == int(i == j) for m in changed.M for i in range(3) for j in range(i+1))
    for rank in range(source.domain):
        state = source.decode(rank)
        for label in range(len(edges)):
            assert changed.decode(changed.step(changed.encode(state), label)) == tuple(
                graph.successor(list(state), label))
    arms = _catalog(graph, 1)
    assert any("_flag" in key and arm.recipe.coordinate_control in arms for key, arm in arms.items())


@pytest.mark.parametrize("p", [2, 3])
def test_dual_flag_recovers_fixed_line_without_a_trivial_quotient(p):
    # All three output directions are changed, but no shear reads x0.
    edges = [(0, 3), (1, 3), (2, 3), (1, 2), (2, 1), (0, 1)]
    moves = [([int(i == j) + int((i, j) == edge) for i in range(4) for j in range(4)], p)
             for edge in edges]
    graph = GraphDefinition.matrix(4, 1, moves, [0, 0, 0, 1])
    source = compile_matrix_coordinates(graph, precompress=False)
    program = policy.affine_binary_program if p == 2 else policy.affine_sparse_program
    with pytest.raises(ValueError, match="NO_COMMON_LOCAL_UNITRIANGULAR_FLAG"):
        compile_delta_layout(source, AffineLayoutHardware(), program=program, strategy="flag")
    plan = compile_delta_layout(source, AffineLayoutHardware(), program=program, strategy="dual_flag")
    assert plan.search_stop_reason == "UNITRIANGULAR_SUBSPACE_DIM_1"
    changed = plan.coordinates
    assert all(tuple(row[-1] for row in m) == (0, 0, 1) for m in changed.M)
    for rank in range(source.domain):
        state = source.decode(rank)
        for label in range(len(edges)):
            assert changed.decode(changed.step(changed.encode(state), label)) == tuple(
                graph.successor(list(state), label))


@pytest.mark.parametrize("p", [2, 3, 5])
def test_triangular_stabilizer_words_distinguish_span_from_reachability(p):
    from multigpubfs.physical_coordinates import triangular_orbit_size

    # The shear alone, with a shift of y, has an affine hull of size
    # p^2. Over odd fields its p-th power is identity. A second label
    # translating y supplies an independent x direction by commutation.
    proof = dict(domain_kind="invariant-affine-hull", prime=p, domain=p**2,
                 move_linear=[[[1, 1], [0, 1]]], move_deltas=[[0, 1]])
    # In characteristic two its square translates x. Otherwise y visits
    # all p residues and the p-th power fixes both coordinates.
    assert triangular_orbit_size(proof) == (4 if p == 2 else p)
    proof["move_linear"].append([[1, 0], [0, 1]])
    proof["move_deltas"].append([0, 1])
    assert triangular_orbit_size(proof) == p**2


def test_common_flag_rejects_whole_space_stable_image():
    graph = _actions(2, 5)
    source = compile_matrix_coordinates(graph, precompress=False)
    with pytest.raises(ValueError, match="NO_COMMON_LOCAL_UNITRIANGULAR_FLAG"):
        compile_delta_layout(source, AffineLayoutHardware(), program=policy.affine_binary_program,
                             strategy="flag")


@pytest.mark.parametrize("p", [2, 3])
def test_local_flag_preserves_irreducible_block_and_triangularizes_quotient(p):
    # Opposing shears span a stable plane. Outside it a shear runs
    # against the input order. The remaining coupling goes into the plane.
    edges = [(i, 4) for i in range(4)] + [(0, 1), (1, 0), (3, 2), (0, 3), (3, 2)]
    moves = [([int(i == j) + int((i, j) == edge) for i in range(5) for j in range(5)], p)
             for edge in edges]
    graph = GraphDefinition.matrix(5, 1, moves, [0, 0, 0, 0, 1])
    source = compile_matrix_coordinates(graph, precompress=False)
    program = policy.affine_binary_program if p == 2 else policy.affine_sparse_program
    plan = compile_delta_layout(source, AffineLayoutHardware(), program=program, strategy="flag")
    assert plan.search_stop_reason == "UNITRIANGULAR_QUOTIENT_STABLE_DIM_2"
    changed = plan.coordinates
    assert all(m[i][j] == int(i == j) for m in changed.M for i in range(2, 4) for j in range(i+1))
    for rank in range(source.domain):
        state = source.decode(rank)
        for label in range(len(edges)):
            assert changed.decode(changed.step(changed.encode(state), label)) == tuple(
                graph.successor(list(state), label))


@pytest.mark.parametrize("p", [2, 3])
def test_owner_quotient_survives_a_nontriangular_local_action(p):
    from multigpubfs.affine_owner_coordinates import compile_owner_layout

    # Two opposing shears have a nonzero stable image. A separate shear
    # acts on the quotient. Translations and a repeated move retain labels.
    edges = [(i, 4) for i in range(4)] + [(0, 1), (1, 0), (2, 3), (2, 3)]
    moves = [([int(i == j) + int((i, j) == edge) for i in range(5) for j in range(5)], p)
             for edge in edges]
    graph = GraphDefinition.matrix(5, 1, moves, [0, 0, 0, 0, 1])
    source = compile_matrix_coordinates(graph, precompress=False)
    world = p**2
    plan = compile_owner_layout(source, AffineLayoutHardware(), world, quotient=True)
    changed = plan.coordinates
    cut, routes = 0, {}
    for rank in range(source.domain):
        state = changed.decode(rank)
        for label in range(len(edges)):
            child = changed.step(rank, label)
            assert changed.decode(child) == tuple(graph.successor(list(state), label))
            owner = rank % world
            assert routes.setdefault((owner, label), child % world) == child % world
            cut += owner != child % world
    assert plan.selected_cost.exact and plan.selected_cost.total == cut
    for label in range(len(edges)):
        assert len({routes[i, label] for i in range(world)}) == world
    arms = _catalog(graph, world, features={policy.BITMAP_AFFINE_CYCLIC_LAYOUT_ABI: True})
    assert any("_quotient" in key and arm.recipe.coordinate_control in arms for key, arm in arms.items())


@pytest.mark.parametrize("prime,width,world", [(2, 5, 4), (3, 4, 9), (2, 5, 7), (3, 4, 10)])
def test_cyclic_cosets_match_every_labeled_edge_on_interleaved_nodes(prime, width, world):
    from multigpubfs.affine_owner_coordinates import cyclic_measure

    source = compile_matrix_coordinates(_actions(prime, width, extra_labels=True), precompress=False)
    nodes = tuple(i % 2 for i in range(world))
    measure = cyclic_measure(source, world, rank_nodes=nodes)
    send, recv = [0]*world, [0]*world
    outgoing, incoming = [0, 0], [0, 0]
    labels = [0]*len(source.M)
    degrees, external = [], []
    for rank in range(source.domain):
        a = rank % world
        degrees.append(0)
        external.append(0)
        for label in range(len(labels)):
            b = source.step(rank, label) % world
            if a != b:
                send[a] += 1
                recv[b] += 1
                labels[label] += 1
                degrees[-1] += 1
            if nodes[a] != nodes[b]:
                external[-1] += 1
                outgoing[nodes[a]] += 1
                incoming[nodes[b]] += 1
    assert measure["by_label"] == tuple(labels)
    assert measure["by_source"] == tuple(send)
    assert measure["by_destination"] == tuple(recv)
    assert measure["inter_node"]["by_source"] == tuple(outgoing)
    assert measure["inter_node"]["by_destination"] == tuple(incoming)

    from itertools import accumulate
    from multigpubfs.resident_route import _subset_cut

    for report, counts in ((measure, degrees), (measure["inter_node"], external)):
        low = accumulate(sorted(counts), initial=0)
        high = accumulate(sorted(counts, reverse=True), initial=0)
        for work, (small, large) in enumerate(zip(low, high)):
            lower, upper = _subset_cut(report, work)
            assert 0 <= lower <= small <= large <= upper <= sum(counts)


def test_replay_cut_prefers_only_dominated_volume_improvements():
    from multigpubfs.resident_route import _prefer_replay_bounds

    def offer(rank, node):
        bounds = dict(expanded=10, rank_cut=(0, rank), node_cut=(0, node))
        return (1, None, "layout", None, dict(control="canonical", replay_cut_bounds=bounds))

    a, b, c = offer(10, 5), offer(11, 3), offer(11, 5)
    assert _prefer_replay_bounds([a, b, c]) == [a, b]
    c[4]["control"] = "other"
    assert _prefer_replay_bounds([a, c]) == [a, c]


def test_resident_basis_probe_uses_matched_timings_without_a_cut_model():
    from multigpubfs.resident_route import next_layout

    arms = _catalog(_actions(2, 21), 2)
    recipes = {key: arm.recipe.evidence() for key, arm in arms.items()}
    key = "ranked_dense_affine_matrix_layout_binary"
    parent = policy.DENSE_LAYOUT_CONTROLS[key]
    sizes = [1, 10, 100, 1000, 10000]
    leader = dict(candidate=parent, fixed_domain=dict(domain=2**21), layer_sizes=sizes,
                  native_seconds=1111., wall_seconds=1112.)
    stamps = {parent: [0., 1., 11., 111., 1111.]}
    evidence = dict(dense_plan_recipes=recipes)
    choice = next_layout(evidence, [key], {parent: leader}, leader, stamps, 1e6)
    assert choice == (key, leader)
    assert evidence["resident_layout_offer"]["observed"]["matched_siblings"] == 0


def test_losing_sibling_updates_replay_distribution_once():
    from multigpubfs.pilot_value import layout_probe_value

    sizes = [1, 10, 100, 1000, 10000]
    times = [0., 1., 11., 111., 1111.]
    args = (sizes, times, 2**21, 1112., 1e6)
    original = layout_probe_value(*args)
    loser = ([100*t for t in times], 111103.)
    updated = layout_probe_value(*args, siblings=[loser])
    assert original["probe"] and not updated["probe"]
    assert updated["observed"]["matched_siblings"] == 1
    assert updated["observed"]["replay_overhead_seconds"] == 2.
    for phase in original["posteriors"]:
        assert updated["posteriors"][phase]["decision_seconds"] < original["posteriors"][phase]["decision_seconds"]


def test_resident_restart_pays_wall_once_and_credits_only_supported_work():
    from multigpubfs.execution_selection import _beats_resident_leader

    def choose(domain, wall, times, *, reachable=None):
        base = dict(certified_reachable_states=reachable, layer_sizes=[1, 10, 100, 1000, 10000], fixed_domain=dict(domain=domain))
        leader = dict(base, candidate="a", wall_seconds=1112., native_seconds=1111.)
        rival = dict(base, candidate="b", wall_seconds=wall, native_seconds=times[-1])
        return _beats_resident_leader(rival, leader, {"a": [0., 1., 11., 111., 1111.], "b": times}, {})

    faster = [0., .5, 5.5, 55.5, 555.5]
    # Only the pending frontier remains. Its 5000 seconds of savings
    # cannot repay 5200 extra seconds of restart cost.
    assert not choose(11111, 6312., faster)
    assert choose(2**21, 6312., faster)
    assert not choose(2**21, 6312., faster, reachable=11111)
    assert choose(2**21, 6312., faster, reachable=2**21)
    # A tie in the pooled phase does not establish a robust win.
    assert not choose(2**21, 1112., [0., 2., 20., 700., 1111.])


def test_resident_probe_declines_unrecoverable_production_restart():
    from multigpubfs.pilot_value import layout_probe_value

    times = [0., 1., 11., 111., 1111.]
    sizes = [1, 10, 100, 1000, 10000]
    result = layout_probe_value(sizes, times, sum(sizes) + 1, 20000., 1e6,
                                incumbent_stamps=times, incumbent_wall=1112.)
    assert not result["probe"] and result["reason"] == "RESTART_CANNOT_PAY"



def test_cyclic_full_box_and_next_probe():
    from itertools import product
    from multigpubfs.owner_layout_evidence import affine_owner_bounds
    from multigpubfs.resident_route import _prefer_cyclic_volume

    q, world = 3, 5
    unit = [[int(i == j) for j in range(4)] for i in range(4)]
    m = [row[:] for row in unit]
    m[0][2] = m[1][2] = m[1][3] = 1
    cert = dict(prime=q, domain=q**4, layout={"schema": 2},
                move_linear=[m, unit, m],
                move_deltas=[[1, 2, 0, 0], [0, 1, 0, 2], [1, 2, 0, 0]])

    def owner(x):
        return sum(a*q**i for i, a in enumerate(x)) % world

    expected = 0
    for x in product(range(q), repeat=4):
        for matrix, bias in zip(cert["move_linear"], cert["move_deltas"]):
            y = [(sum(a*b for a, b in zip(row, x)) + c) % q
                 for row, c in zip(matrix, bias)]
            expected += owner(x) != owner(y)
    proof = affine_owner_bounds(cert, world)
    assert proof["cyclic_crossings_lower"] == proof["cyclic_crossings_upper"] == expected

    parent = {}
    ties = [(1, 1, k, parent, {"control": "base"}) for k in ("a", "b")]
    recipes = {k: dict(logical_owners=list(range(world))) for k in ("base", "a", "b")}
    recipes["a"]["coordinate_certificate"] = cert
    recipes["b"]["coordinate_certificate"] = dict(cert, move_linear=[unit]*3,
                                                    move_deltas=[[0]*4]*3)
    assert _prefer_cyclic_volume(ties, recipes, float("inf")) == ties
    parent["certified_reachable_states"] = q**4
    assert _prefer_cyclic_volume(ties, recipes, float("inf")) == [ties[1]]
    m[1][3] = 0
    unknown = affine_owner_bounds(dict(cert, move_linear=[m], move_deltas=[[0]*4]), world)
    assert unknown["cyclic_crossings_lower"] == 0
    assert unknown["cyclic_crossings_upper"] == q**4


@pytest.mark.parametrize("q,world", [(5, 3), (6, 4), (3, 8)])
def test_separable_rank_cut_with_wrapping_and_singular_outputs(q, world):
    from itertools import product
    from collections import Counter
    from multigpubfs.owner_layout_evidence import _separable_differences, affine_owner_bounds

    matrix = [[0, q-1, 0], [2, 0, 0], [0, 0, 0]]
    bias = [2, 1, q-1]
    expected = Counter()
    for x, y, z in product(range(q), repeat=3):
        before = x + q*y + q*q*z
        after = (2-y) % q + q*((2*x+1) % q) + q*q*(q-1)
        expected[(after-before) % world] += 1
    assert _separable_differences(matrix, bias, q, world, None) == expected
    proof = affine_owner_bounds(dict(prime=q, domain=q**3, move_linear=[matrix],
                                     move_deltas=[bias]), world)
    assert proof["cyclic_crossings_lower"] == proof["cyclic_crossings_upper"] == q**3-expected[0]


def test_restart_uses_one_full_launch_for_both_phase_forecasts():
    from math import log
    from multigpubfs.pilot_value import layout_probe_value

    # Equal input blocks, suffix ten times slower. Only the suffix
    # changes pace after reset. Both forecasts buy the same prefix.
    stamps = [0., 1., 11.]
    result = layout_probe_value([1, 1, 8], stamps, 100, 12., 111.,
                                incumbent_stamps=stamps, incumbent_wall=12.)
    pooled, reset = (result["posteriors"][name] for name in ("pooled", "reset"))
    assert pooled["expected_trial_seconds"] == pytest.approx(1 + 11 * log(11))
    assert reset["expected_trial_seconds"] == pooled["expected_trial_seconds"]
    assert reset["restart_prefix_gain_seconds"] == pooled["restart_prefix_gain_seconds"]
    assert result["observed"]["restart_cutoffs"] == pytest.approx([5.5])


def test_restart_charges_capped_tail_and_only_switches_on_success():
    from math import log1p
    from multigpubfs.pilot_value import layout_probe_value

    # One launch at pace 2. Incumbent pace 1 gives cutoff 1 for
    # both phases. F(1) = 1/3, E[min(X,1)] = 2 log(3/2).
    result = layout_probe_value([1, 1, 8], [0., 2., 4.], 100, 5., 111.,
                                incumbent_stamps=[0., 1., 2.], incumbent_wall=3.)
    for row in result["posteriors"].values():
        assert row["restart_prefix_gain_seconds"] == pytest.approx(2 * (1 - 2 * log1p(.5)))
        assert not result["probe"]

    # An expensive sibling times out. The cheap profile remains observable.
    mixed = layout_probe_value([1, 1, 8], [0., 2., 4.], 100, 5., 10.,
                               incumbent_stamps=[0., 1., 2.], incumbent_wall=3.,
                               siblings=[([0., 2., 4.], 104.)])
    assert mixed["observed"]["restart_cutoffs"][0] == 1.
    assert mixed["posteriors"]["pooled"]["expected_trial_seconds"] == pytest.approx(
        (10 + 1 + 2 * 4 * 4.5 / (4 + 4.5)) / 2)


def test_restart_learns_shared_cost_without_fixing_an_observed_minimum():
    from math import log
    from multigpubfs.pilot_value import _restart_predictive

    # For data (1,2), location density is 3/(3-2a)^2 on [0,1].
    # At x=1 the survival integral is 3 * integral (4-3a)^-2 da.
    # Its integral over x in [0,1] gives the capped mean below.
    predict, _ = _restart_predictive([1., 2.])
    spent, survival = predict(1.)
    assert survival == pytest.approx(3/4)
    assert spent == pytest.approx(1.5 + .75*log(3) - log(4))
    # Same total, different spread. Positive mass below the fastest
    # observation remains, but tight timings reduce that mass at x=1.
    tight, _ = _restart_predictive([1.4, 1.6])
    assert survival < tight(1.)[1] < 1
    for cap in (.5, 1., 3.):
        scaled, _ = _restart_predictive([1e-9, 2e-9])
        cost, tail = predict(cap)
        tiny, probability = scaled(cap * 1e-9)
        assert (tiny * 1e9, probability) == pytest.approx((cost, tail))


def test_partial_orbit_projection_preserves_labelled_edges_and_rejects_aliases():
    from multigpubfs.physical_coordinates import compile_partial_orbit

    # A shift and shear in hidden coordinates u=x-y, v=y.
    # In (u,v) the action is (u+1, v+u), so v=u(u-1)/2.
    p = 5
    move = [[2, 4, 0], [1, 0, 0], [0, 0, 1]]
    identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    cert = dict(domain_kind="invariant-affine-hull", prime=p, domain=p**3,
                move_linear=[move, identity, move], move_deltas=[[1, 0, 0], [0, 0, 1], [1, 0, 0]])
    codec = compile_partial_orbit(cert)
    assert codec.domain == p**2
    expected = {((u+u*(u-1)//2) % p, (u*(u-1)//2) % p, z)
                for u in range(p) for z in range(p)}
    assert {codec.decode(k) for k in range(codec.domain)} == expected
    for x, y, z in expected:
        k = codec.encode((x, y, z))
        shifted = ((2*x-y+1) % p, x, z)
        assert [codec.decode(codec.step(k, j)) for j in range(3)] == [
            shifted, (x, y, (z+1) % p), shifted]
    with pytest.raises(ValueError, match="OUTSIDE_CERTIFIED_ORBIT"):
        codec.encode((1, 1, 0))


def test_partial_projection_mixes_direct_and_lifted_labels(monkeypatch):
    from multigpubfs.physical_coordinates import compile_partial_orbit

    # y is determined by x. Only the last generator needs y to update z.
    cert = dict(domain_kind="invariant-affine-hull", prime=5, domain=125,
                move_linear=[[[1,0,0], [1,1,0], [0,0,1]],
                             [[1,0,0], [0,1,0], [0,0,1]],
                             [[1,0,0], [0,1,0], [0,1,1]]],
                move_deltas=[[1,0,0], [0,0,1], [0,0,0]])
    codec = compile_partial_orbit(cert)
    assert [a is not None for a in codec.projected_actions] == [True, True, False]
    for k in range(codec.domain):
        x, y, z = codec.decode(k)
        assert codec.decode(codec.step(k, 2)) == (x, y, (z+y) % 5)
    def forbidden(*args):
        raise AssertionError("direct label unnecessarily lifted")
    monkeypatch.setattr(type(codec), "_lift", forbidden)
    for k in range(codec.domain):
        x, z = k % 5, k // 5
        assert codec.step(k, 0) == (x+1) % 5 + 5*z
        assert codec.step(k, 1) == x + 5*((z+1) % 5)
    with pytest.raises(ValueError, match="ORBIT_RANK_OUT_OF_RANGE"):
        codec.step(codec.domain, 0)


def test_projected_orbit_enters_native_matrix_catalog_with_original_labels(tmp_path):
    from multigpubfs.physical_coordinates import compile_projected_orbit_graph

    shear = [1,0,0,1, 1,1,0,0, 0,0,1,0, 0,0,0,1]
    translation = [1,0,0,0, 0,1,0,0, 0,0,1,1, 0,0,0,1]
    source = GraphDefinition.matrix(4, 1, [(g, 5) for g in (shear, translation, shear)],
                                    [0,0,0,1], generator_names=["x", "z", "copy"])
    plan = compile_projected_orbit_graph(source)
    assert plan.graph.generator_names == source.generator_names
    assert plan.graph.exact_layer_sizes(25) == source.exact_layer_sizes(25)
    for k in range(25):
        y = [k % 5, k // 5, 1]
        x = plan.decode(y)
        assert plan.encode(x) == y
        for j in range(3):
            assert plan.decode(plan.graph.successor(y, j)) == source.successor(x, j)
    assert _catalog(plan.graph, 2)
    from hashlib import sha256
    from multigpubfs.traversal_coordinates import compile_traversal_coordinates, restore_traversal_result

    native, proof = compile_traversal_coordinates(source, preset="maxmemory", env={})
    assert native.digest() == plan.graph.digest()
    snapshot = dict(schema=2, state_encoding="signed_int64_vectors",
                    current=[native.start], previous_small=[])
    raw = json.dumps(snapshot).encode()
    (tmp_path / "states.json").write_bytes(raw)
    report = dict(graph_digest=native.digest(), layer_sizes=[1], status="INCOMPLETE",
                  states_sha256=sha256(raw).hexdigest())
    restored = restore_traversal_result(source, native, tmp_path, report, proof)
    assert restored["graph_digest"] == source.digest()
    assert json.loads((tmp_path / "states.json").read_bytes())["current"] == [source.start]
    assert json.loads(json.dumps(restored))["native_traversal_coordinates"]["reachable_states"] == 25


def test_interval_replay_bounds_cover_every_subset_and_direction():
    from bisect import bisect_right
    from itertools import combinations
    from types import SimpleNamespace
    from multigpubfs.affine_interval_measure import interval_measure
    from multigpubfs.resident_route import _replay_bounds

    # Unequal intervals, a disconnected node, a singular map and a
    # repeated label. Count labelled arcs independently of the solver.
    action = SimpleNamespace(prime=3, domain=9,
                             M=(((0, 1), (1, 0)), ((1, 0), (0, 0)), ((1, 0), (0, 0))),
                             c=((1, 2), (0, 1), (0, 1)))
    nodes = (0, 1, 0, 1, 0)
    measure = interval_measure(action, len(nodes), rank_nodes=nodes, replay_bounds=True)
    proposal = dict(basis_proof=dict(proposed_measure=measure))
    owners = [bisect_right((2, 4, 6, 8), x) for x in range(action.domain)]
    for count in range(action.domain + 1):
        bounds = _replay_bounds(proposal, count)
        for subset in combinations(range(action.domain), count):
            for scope, ids in (("rank", owners), ("node", [nodes[i] for i in owners])):
                sent, received = [0]*len(nodes), [0]*len(nodes)
                for x in subset:
                    a, b = x % 3, x // 3
                    for y in ((b+1) % 3 + 3*((a+2) % 3), a+3, a+3):
                        if ids[x] != ids[y]:
                            sent[ids[x]] += 1
                            received[ids[y]] += 1
                for kind, actual in (("cut", sum(sent)), ("send", max(sent)), ("receive", max(received))):
                    low, high = bounds[scope + "_" + kind]
                    assert 0 <= low <= actual <= high
                    if count == action.domain:
                        assert low == high


def test_replay_volume_does_not_overrule_a_peak_tradeoff():
    from multigpubfs.resident_route import _prefer_replay_bounds

    def offer(volume, sent, received):
        bounds = dict(expanded=10, rank_cut=(0, volume), rank_send=(0, sent), rank_receive=(0, received))
        return (1, None, "layout", None, dict(control="base", replay_cut_bounds=bounds))

    a, b, c, d = offer(10, 8, 7), offer(11, 6, 7), offer(11, 8, 6), offer(11, 8, 7)
    assert _prefer_replay_bounds([a, b, c, d]) == [a, b, c]


def test_cold_counts_launch_uses_only_a_certified_full_box_cut():
    from time import monotonic
    from multigpubfs import execution_selection as selection

    p = 11
    moves = [([1, 0, a, 0, 1, b, 0, 0, 1], p) for a, b in ((1, 0), (0, 1), (0, -1))]
    graph = GraphDefinition.matrix(3, 1, moves, [0, 0, 1])
    arms = _catalog(graph, 2, features=dict.fromkeys((
        policy.BITMAP_AFFINE_INTERVAL_LAYOUT_ABI, policy.BITMAP_AFFINE_INTERVAL_ABI,
        policy.BITMAP_MIXED_INTERVAL_ABI, policy.BITMAP_AFFINE_CYCLIC_LAYOUT_ABI), True))
    recipes = {key: arm.recipe.evidence() for key, arm in arms.items()}
    domains = {key: arm.rank_domain for key, arm in arms.items()}
    keys = ("current", *arms)

    class FirstLaunch(Exception):
        pass

    def launch(key, target, depth, end, **kwargs):
        raise FirstLaunch(key)

    launch.soft_capacity_checkpoint = True

    def opener(count):
        with pytest.raises(FirstLaunch) as attempt:
            selection.choose_execution(
                graph, keys, "balanced", monotonic()+60, launch, dense_domains=domains, dense_recipes=recipes,
                reference_prefix=dict(layer_sizes=[1], stop="LIMIT"),
                reference_storage=dict(optimistic_rows=p, minimum_bytes_per_row=1, total_bytes_by_rank=[5, 6]),
                orbit_bounds=dict(graph_digest=graph.digest(), certified_reachable_states=count) if count else None,
                capture_counts=lambda *_: False, retained_counts=lambda *_: False, hash_stop_supported=True)
        return attempt.value.args[0]

    baseline = opener(None)
    assert selection._direct_counts_arm(baseline)
    selected = opener(p*p)
    assert selected in selection.DENSE_LAYOUT_CONTROLS, (baseline, selected, list(arms))
    interval = selection.DENSE_LAYOUT_CONTROLS[selected]
    assert selection.DENSE_LAYOUT_CONTROLS[interval] == baseline
    bounds = recipes[interval]["coordinate_proposal"]["bounds"]
    measure = recipes[selected]["coordinate_proposal"]["basis_proof"]["proposed_measure"]
    assert max(*measure["by_source"], *measure["by_destination"]) * 2 < bounds["cyclic_crossings_lower"]

    nodes = (0, 1)
    distributed = _catalog(graph, 2, topology=(False, nodes), features=dict.fromkeys((
        policy.BITMAP_AFFINE_INTERVAL_LAYOUT_ABI, policy.BITMAP_AFFINE_INTERVAL_ABI,
        policy.BITMAP_MIXED_INTERVAL_ABI, policy.BITMAP_AFFINE_CYCLIC_LAYOUT_ABI), True))
    remote = {key: arm.recipe.evidence() for key, arm in distributed.items()}
    remote_domains = {key: arm.rank_domain for key, arm in distributed.items()}
    keys = ("balanced_default", *distributed)
    calls = []

    def timeout(key, *args, **kwargs):
        calls.append(key)
        raise RuntimeError("AUTOTUNE_PILOT_WALL_DEADLINE")

    from multigpubfs.distributed_launch import _external_launch_schedule
    timeout.rank_nodes = nodes
    schedule = _external_launch_schedule([{}, {}], keys, remote_domains, remote, {}, rank_nodes=nodes)
    assert schedule["candidates"] == [keys[0], baseline]
    _, evidence = selection._compare_execution(
        graph, keys, "balanced", monotonic()+60, timeout, dense_domains=remote_domains, dense_recipes=remote,
        reference_prefix=dict(layer_sizes=[1], stop="LIMIT"),
        inherited_bounds=dict(graph_digest=graph.digest(), certified_reachable_states=p*p),
        capture_counts=lambda *_: False, retained_screen=lambda *_: False,
        pull_cohort=schedule)
    cut = evidence["external_cut_comparison"]
    assert cut["speed_status"] == "UNVERIFIED"
    assert calls[:4] == [baseline, keys[0], cut["control"], cut["candidate"]]
    assert cut["network"]["interval_peak"] * len(nodes) < cut["network"]["cyclic_lower"]
    # Restrict the stencil hypothetically, without changing the graph's orbit certificate.
    def restricted(count):
        return selection._cold_cut_opening(
            baseline, [cut["candidate"]], remote, remote_domains, selection._comparison_controls(keys),
            count, rank_nodes=nodes)

    subset = restricted(p*p - 1)
    assert subset["scope"] == "REACHABLE_SUBSET"
    assert subset["interval_counts"] == "UPPER_BOUNDS"
    assert subset["cyclic_lower"] == cut["cyclic_lower"] - len(moves)
    assert subset["network"]["cyclic_lower"] == cut["network"]["cyclic_lower"] - len(moves)
    assert restricted(1) is None and restricted(p*p + 1) is None
    remote[cut["control"]]["coordinate_proposal"]["bounds"]["rank_runs"] = ()
    assert selection._cold_cut_opening(
        baseline, [cut["candidate"]], remote, remote_domains, selection._comparison_controls(keys),
        p*p, rank_nodes=nodes) is None


def test_uneven_large_radix_and_singular_maps():
    from types import SimpleNamespace
    from multigpubfs.affine_owner_coordinates import cyclic_measure

    # Enumerate the oracle only. The production path groups by residues.
    p, world = 17, 3
    chart = SimpleNamespace(prime=p, domain=p*p, M=(((0, 13), (7, 0)), ((0, 0), (9, 0))),
                            c=((5, 12), (7, 4)))
    result = cyclic_measure(chart, world)
    send, receive = [0]*world, [0]*world
    for x in range(chart.domain):
        u, v = x % p, x // p
        for y in ((13*v+5) % p + p*((7*u+12) % p), 7 + p*((9*u+4) % p)):
            send[x % world] += x % world != y % world
            receive[y % world] += x % world != y % world
    assert result["by_source"] == tuple(send)
    assert result["by_destination"] == tuple(receive)
    chart.M, chart.c = (((1, 1), (1, 2)),), ((0, 0),)
    assert cyclic_measure(chart, world) is None


@pytest.mark.parametrize("p,world", [(17, 3), (11, 2)])
def test_factored_shears_match_labeled_routes_after_permuting_outputs(p, world):
    from types import SimpleNamespace
    from multigpubfs.affine_owner_coordinates import cyclic_measure

    # Two independent shears sharing neither inputs nor outputs. Include
    # nonzero bias, negative coefficients, wraps, and interleaved nodes.
    matrix = ((0, 0, 0, 1), (1, p-1, 0, 0), (0, 0, 1, p//2), (0, 1, 0, 0))
    bias = (p-2, 1, p-1, p//2)
    source = SimpleNamespace(domain=p**4, prime=p, M=(matrix,), c=(bias,))
    nodes = tuple(i % 2 for i in range(world))
    result = cyclic_measure(source, world, rank_nodes=nodes)
    sent, network = [0]*world, [0, 0]
    for x in range(source.domain):
        u, v, s, t = x % p, x//p % p, x//(p*p) % p, x//(p**3)
        dest = ((t-2) % p + p*((u-v+1) % p) + p*p*((s+(p//2)*t-1) % p)
                + p**3*((v+p//2) % p)) % world
        src = x % world
        sent[src] += src != dest
        network[nodes[src]] += nodes[src] != nodes[dest]
    assert result["by_source"] == result["by_destination"] == tuple(sent)
    assert result["inter_node"]["by_source"] == result["inter_node"]["by_destination"] == tuple(network)


def test_fresh_basis_probe_updates_only_on_matched_launch():
    from multigpubfs.execution_selection import _basis_replay_value

    peer = "ranked_dense_affine_matrix_layout_binary"
    control = policy.DENSE_LAYOUT_CONTROLS[peer]
    target = "ranked_dense_affine_matrix_layout_moves_binary"
    assert policy.DENSE_LAYOUT_CONTROLS[target] == control
    proposal = dict(construction="basis")
    recipe = dict(generation="direct", coordinate_proposal=proposal, logical_owners=[0, 1])
    recipes = dict.fromkeys((control, peer, target), recipe)
    times = [0., 1., 11., 111., 1111.]
    row = dict(scope="MATCHED_PREFIX", reason="PROFILE_LAYER_LIMIT", layer_sizes=[1, 10, 100, 1000, 10000],
               rank_geometry=[1, 1], admitted_batches=[1, 1], admitted_queue_capacities=[8, 8],
               pilot_launch_mode="fresh")
    base = dict(candidate=control, **row, native_seconds=1111., wall_seconds=1112.,
                cyclic_phase_rank=dict(certificate={"domain": 2**21}, generation="compact-mixed"))
    changed = dict(candidate=peer, **row, native_seconds=111100., wall_seconds=111103.,
                   cyclic_phase_rank=dict(certificate={"layout": {"canonical": {"domain": 2**21}}},
                                          generation="compact-mixed"))

    def price():
        return _basis_replay_value(target, control, proposal, {control: base, peer: changed},
                                   {control: times, peer: [100*t for t in times]},
                                   dict.fromkeys(recipes, 2**21), 1e6, recipes=recipes)

    priced = price()
    assert not priced["probe"] and priced["observed"]["matched_siblings"] == 1
    changed["admitted_queue_capacities"] = [8, 9]
    isolated = price()
    assert isolated["observed"]["matched_siblings"] == 0
    assert isolated["observed"]["incumbent_wall_seconds"] == base["wall_seconds"]
    assert isolated["posteriors"]["pooled"]["decision_seconds"] > priced["posteriors"]["pooled"]["decision_seconds"]


@pytest.mark.parametrize("p", [5, 7])
@pytest.mark.parametrize("free_axis", [2, 3])
def test_partial_orbit_invariant_projection_cancels_hidden_shear(p, free_axis):
    from multigpubfs.physical_coordinates import compile_partial_orbit

    # Swapping the last two axes leaves the linear map unchanged.
    # A separate translation makes z free. In raw pivots (x,z),
    # z' needs the omitted second digit. z - binom(x,3) cancels it.
    shift = [[1,0,0,0], [1,1,0,0], [0,1,1,0], [0,1,0,1]]
    unit = [[int(i == j) for j in range(4)] for i in range(4)]
    cert = dict(domain_kind="invariant-affine-hull", prime=p, domain=p**4,
                move_linear=[shift, unit, shift], move_deltas=[[1,0,0,0], unit[free_axis], [1,0,0,0]])
    codec = compile_partial_orbit(cert)
    assert codec.domain == p*p
    assert all(action is not None for action in codec.projected_actions)
    for rank in range(codec.domain):
        state = codec.decode(rank)
        x, y = state[:2]
        w = state[5-free_axis]
        assert codec.encode(state) == rank
        assert y == x*(x-1)//2 % p and w == x*(x-1)*(x-2)//6 % p
        moved = ((x+1)%p, (y+x)%p, (state[2]+y)%p, (state[3]+y)%p)
        translated = tuple((v + (i == free_axis)) % p for i, v in enumerate(state))
        assert [codec.decode(codec.step(rank, j)) for j in range(3)] == [
            moved, translated, moved]


def test_permutation_projection_through_balanced_traversal():
    from multigpubfs.traversal_coordinates import compile_traversal_coordinates

    # A single marked symbol rotates on four positions. Each copy of
    # the generator is a separate label, including the inverse move.
    move = [1, 2, 3, 0]
    graph = GraphDefinition.permutation([move, [3, 0, 1, 2], move], [1, 0, 0, 0])
    deferred, bounds = [], {}
    original, proof = compile_traversal_coordinates(
        graph, preset="balanced", env={}, certify_projection=lambda _: False,
        deferred_projection=deferred, orbit_bounds=bounds)
    assert original is graph and proof is None and bounds["certified_reachable_states"] == 4
    (native, receipt), = deferred
    assert native.action_kind == "matrix" and receipt["hull_states"] == 8
    assert native.generator_names == graph.generator_names
    for k in range(4):
        row = [k % 2, k // 2, 1]
        state = receipt.plan.decode(row)
        assert receipt.plan.encode(state) == row
        for label in range(graph.generator_count):
            assert receipt.plan.decode(native.successor(row, label)) == graph.successor(state, label)


def test_permutation_characteristic_uses_seed_period_and_every_label():
    from multigpubfs.physical_coordinates import _permutation_orbit_prime, _Budget
    cycle = [1, 2, 3, 4, 5, 0]
    seed = [1, 0, 0] * 2
    def characteristic(moves):
        graph = GraphDefinition.permutation(moves, seed)
        return _permutation_orbit_prime(graph, _Budget(None, None, None))
    assert characteristic([cycle]) == 3
    assert characteristic([cycle, [1, 0, 2, 3, 4, 5]]) is None


@pytest.mark.parametrize("free", [2, 3])
def test_projected_orbit_width_is_independent_of_optional_u64_hint(free):
    from multigpubfs.traversal_coordinates import compile_traversal_coordinates

    p = 65537
    n = free + 3
    moves = []
    for axis in [0, *range(2, n-1)]:
        matrix = [int(i == j) for i in range(n) for j in range(n)]
        matrix[axis*n+n-1] = 1
        if axis == 0:
            matrix[n] = 1
        moves.append((matrix, p))
    source = GraphDefinition.matrix(n, 1, moves, [0]*(n-1)+[1])
    deferred = []
    compile_traversal_coordinates(source, preset="balanced", env={}, certify_projection=lambda _: False,
                                  deferred_projection=deferred)
    (native, proof), = deferred
    size = p**(free+1)
    assert proof["hull_states"] == p*size > 1 << 64
    assert proof["reachable_states"] == size
    assert native.to_dict()["expected_max_unique_states"] == (size if size < 1 << 64 else None)
    last = [p-1]*(free+1)+[1]
    state = proof.plan.decode(last)
    assert proof.plan.encode(state) == last
    for j in range(len(moves)):
        assert proof.plan.decode(native.successor(last, j)) == source.successor(state, j)


@pytest.mark.parametrize("seed", [[-7, 42, 911, 2000], [0, 0, -9, 73]])
def test_large_alphabet_projects_through_binary_symbol_planes(seed):
    from multigpubfs.traversal_coordinates import compile_traversal_coordinates

    graph = GraphDefinition.permutation([[1,2,3,0], [3,0,1,2]], seed)
    native, proof = compile_traversal_coordinates(graph, preset="balanced", env={},
                                                  certify_projection=lambda _: True)
    assert proof["original_state_elements"] == len(seed)
    assert proof["reachable_states"] == 4 and native.state_elements == 3
    assert proof.plan.orbit.prime == 2
    assert native.exact_layer_sizes(4) == graph.exact_layer_sizes(4)
    for k in range(4):
        state = seed[k:] + seed[:k]
        row = proof.plan.encode(state)
        assert proof.plan.decode(row) == state
        for j in range(graph.generator_count):
            assert proof.plan.decode(native.successor(row, j)) == graph.successor(state, j)


def test_joint_position_obstruction_before_dense_maps():
    from multigpubfs.physical_coordinates import _Budget, _permutation_orbit_prime
    # Both involutions separately have binary order on the seed. Together
    # they act transitively on three distinct positions.
    graph = GraphDefinition.permutation([[1,0,2], [0,2,1]], [0,1,2])
    assert _permutation_orbit_prime(graph, _Budget(None, None, None)) is None

    # The six positions form one orbit, but the order-three rotation is
    # invisible on reachable states. Rejecting by component size loses it.
    graph = GraphDefinition.permutation([[1,2,3,4,5,0]], [0,1,0,1,0,1])
    assert _permutation_orbit_prime(graph, _Budget(None, None, None)) == 2


def test_synchronized_orbit_composes_and_restores_from_json(tmp_path):
    import json
    from multigpubfs.traversal_coordinates import compile_traversal_coordinates
    from multigpubfs.traversal_receipt import _restore_orbit_plan

    graph = GraphDefinition.permutation([[1,2,3,0,4], [3,0,1,2,4]], [-7,42,911,2000,17])
    base, sync = compile_traversal_coordinates(graph, preset="balanced", env={},
                                               certify_projection=lambda _: False)
    assert base.state_elements == 4 and sync["kind"] == "synchronized_permutation"
    native, proof = compile_traversal_coordinates(graph, preset="balanced", env={},
                                                  certify_projection=lambda _: True)
    assert native.state_elements == 3 and proof["synchronized"] == sync
    from multigpubfs.traversal_coordinates import projection_publisher
    output = tmp_path / "published"
    with projection_publisher(graph, output, save_all_states=True) as select:
        old, _ = select(base, sync)
        pending, release = select(native, proof)
        assert not old.parent.exists() and not output.exists()
        pending.mkdir()
        release()
    assert output.is_dir()
    receipt = json.loads(json.dumps(proof))
    plan = _restore_orbit_plan(graph, receipt)
    assert plan.graph.digest() == native.digest()
    assert native.exact_layer_sizes(4) == graph.exact_layer_sizes(4)
    state = graph.start
    for _ in range(4):
        row = plan.encode(state)
        assert plan.decode(row) == state
        for j in range(graph.generator_count):
            assert plan.decode(native.successor(row, j)) == graph.successor(state, j)
        state = graph.successor(state, 0)
    receipt["synchronized"]["constant_positions"][0][1] += 1
    with pytest.raises(RuntimeError, match="STATE_ARCHIVE_COLUMN_CERTIFICATE"):
        _restore_orbit_plan(graph, receipt)


@pytest.mark.parametrize("prime", [2, 3])
def test_permutation_compiler_and_basis_proof_do_not_expand_unit_rows(monkeypatch, prime):
    from multigpubfs.affine_coordinates import _PermutationMap, _identity, AffineCoordinates
    from multigpubfs.physical_coordinates import certify_affine_basis

    def forbidden(*args):
        pytest.fail("dense physical permutation row requested")

    monkeypatch.setattr(_PermutationMap, "__getitem__", forbidden)
    # A repeated simultaneous cycle has growing ambient width but fixed
    # affine dimension. Both the binary and generic proof must use gathers.
    seed = list(range(prime)) * 12
    move = [i - i % prime + (i + 1) % prime for i in range(len(seed))]
    graph = GraphDefinition.permutation([move, move], seed)
    source = compile_permutation_coordinates(graph, prime=prime)
    assert len(source.basis) == 1 and len(source.linear_maps) == 2
    proved = certify_affine_basis(source, _identity(1))
    assert proved.M == source.M and proved.c == source.c
    assert source.linear_maps[0].gather(seed) == tuple(graph.successor(seed, 0))
    with pytest.raises(ValueError, match="AFFINE_GENERATOR_SHAPE"):
        AffineCoordinates.compile(prime, [_PermutationMap((0, 0))], [(0, 0)], (0, 1))


def test_affine_storage_admission_counts_outstanding_slots_together(monkeypatch):
    import sys
    from struct import calcsize
    from multigpubfs import host_memory

    if sys.implementation.name != "cpython":
        pytest.skip("pointer lower bound is CPython-specific")
    seed = [0, 1] * 12
    move = [i ^ 1 for i in range(len(seed))]
    graph = GraphDefinition.permutation([move], seed)
    # With a one-dimensional binary hull, the newly decoded basis and
    # the one restricted operator coexist. The physical map is already live.
    required = (len(seed) + 1) * calcsize("P")
    monkeypatch.setattr(host_memory, "inventory", lambda: {"available_bytes": required - 1})
    with pytest.raises(AffineBudgetExceeded) as error:
        compile_permutation_coordinates(graph)
    assert error.value.required_bytes == required
    monkeypatch.setattr(host_memory, "inventory", lambda: {"available_bytes": required})
    assert compile_permutation_coordinates(graph).domain == 2


def test_wide_matrix_full_hull_can_restore_native_dense_eligibility():
    from multigpubfs.traversal_coordinates import compile_traversal_coordinates, capacity_projection

    columns = policy.AFFINE_DENSE_PHYSICAL_ELEMENTS // 2 + 1
    source = GraphDefinition.matrix(2, columns, [([1, 1, 0, 1], 3), ([1, 2, 0, 1], 3)],
                                    [0] * columns + [1] * columns)
    deferred = []
    original, proof = compile_traversal_coordinates(
        source, preset="balanced", env={}, certify_projection=lambda _: False,
        deferred_projection=deferred)
    assert original is source and proof is None
    (native, receipt), = deferred
    assert receipt["reachable_states"] == receipt["hull_states"] == 3
    assert native.state_elements == 2
    for label in range(source.generator_count):
        assert receipt.plan.decode(native.successor(native.start, label)) == source.successor(source.start, label)
    caps = dict.fromkeys(("permutation_bitmap_v1", "bitmap_dense_frontier_v1",
                          "permutation_bitmap_position_orbits_v1", policy.BITMAP_AFFINE_ABI,
                          policy.LOCAL_DIRECT_RANK_ABI, "bitmap_dense_product_rank_v1",
                          "bitmap_dense_mixed_rank_v1", policy.BITMAP_MIXED_WIDE_ABI), True)
    inventory = [{"free_bytes": 3 << 30}]
    assert capacity_projection(deferred[0], inventory, caps, {}, None, False)
    assert not capacity_projection(deferred[0], inventory, caps, {}, None, True)


def test_full_chart_unprojects_noncanonical_flag_without_word_replay(monkeypatch):
    from multigpubfs import physical_coordinates as pc

    # The first coordinate depends on the second. The full orbit therefore
    # uses flag order (1, 0), despite storing physical digits in order (0, 1).
    charts = []
    size = pc.triangular_orbit_size(
        dict(domain_kind="invariant-affine-hull", prime=3, domain=9,
             move_linear=(((1,1),(0,1)), ((1,0),(0,1))),
             move_deltas=((0,1), (1,0))), _codecs=charts, _include_full=True)
    chart, = charts
    assert size == 9 and chart.complete_axes == (1, 0)
    monkeypatch.setattr(pc, "_product", lambda *args: pytest.fail("unexpected word replay"))
    for rank in range(size):
        assert chart.decode(rank) == (rank // 3, rank % 3)
        assert chart.encode(chart.decode(rank)) == rank


def test_owner_admission_rejects_only_the_incompatible_layout():
    from multigpubfs.owner_layout import _admit_owner_alternative

    choices = ["lex-rank-interval", {"suffix_length": 1}, {"suffix_length": 2}, {"suffix_length": 3}]
    receipt = dict(proposed=choices[0], ranked_alternatives=choices)
    baseline = dict(plan=dict(batch=8))
    calls = []

    def query(index, option):
        calls.append(option)
        return [None, dict(plan=dict(batch=4)), baseline][index]

    assert _admit_owner_alternative(choices[0], receipt, baseline, query, float("inf")) == (choices[2], baseline)
    assert calls == choices[:3] and receipt["proposed"] == choices[2]
    assert [r["option"] for r in receipt["owner_admission_rejections"]] == choices[:2]


def test_owner_front_uses_cut_regret_independently_of_iteration_order():
    from itertools import permutations
    from multigpubfs.owner_layout import _fronts

    def layout(option, node, rank, planes):
        return dict(option=option, bitmap_bytes_by_rank=planes, generator_support_bound=dict(
            cross_node_candidates_upper_bound=node, cross_rank_candidates_upper_bound=rank))

    rows = [layout("a", 0, 20, [2, 2]), layout("b", 8, 8, [2, 2]),
            layout("c", 3, 12, [2, 4]), layout("d", 3, 12, [4, 2])]
    for order in permutations(rows):
        ranked = list(_fronts(order, [4, 8]))
        assert [r["option"] for r in ranked] == ["c", "d", "b", "a"]
        assert [r["worst_cut_envelope_gap"] for r in ranked] == [4, 4, 8, 12]


def test_owner_continuation_reprices_after_matched_collective():
    from multigpubfs.owner_layout import _continue_owner_trials, select_measured_owner

    def rows(scale):
        return [dict(layer_sizes=[1, 10, 100, 1000, 10000], reason="PROFILE_LAYER_LIMIT",
                     layer_seconds=[scale*x for x in (1, 10, 100, 1000)]) for _ in range(2)]

    first = "lex-rank-interval"
    next_map = {"suffix_length": 1}
    receipt = dict(pilot_attempts=[dict(layout="cyclic", wall_seconds=1112),
                                   dict(layout=first, wall_seconds=2223)],
                   forecasts=[dict(generator_support_bound=dict(reachable_states_upper_bound=1000000))],
                   ranked_alternatives=[first, next_map, {"suffix_length": 2}])
    base, other = rows(1), rows(2)
    selected, receipt = select_measured_owner(base, other, first, receipt)
    calls = []

    def launch(layout, net):
        calls.append(layout)
        assert net > 0
        return rows(0.001), dict(layout=layout, wall_seconds=2), 0

    winner, result = _continue_owner_trials(receipt, selected, [base, other], lambda: 100000, 0, launch)
    assert winner == next_map and calls == [next_map]
    assert result["owner_continuation"][-1]["value"]["observations"] == [0, 1, 2]
    assert not result["owner_continuation"][-1]["value"]["probe"]
    assert [a["layout"] for a in result["pilot_attempts"]] == ["cyclic", next_map]


def test_owner_switch_charges_measured_startup_at_the_purchased_horizons():
    from multigpubfs.owner_layout import owner_replay_value, select_measured_owner

    def rows(scale):
        return [dict(layer_sizes=[1, 10, 100, 1000, 10000], reason="PROFILE_LAYER_LIMIT",
                     layer_seconds=[scale*x for x in (1, 10, 100, 1000)])]

    base, trial = rows(1), rows(0.5)
    receipt = dict(pilot_attempts=[dict(layout="cyclic", wall_seconds=1112)],
                   forecasts=[dict(generator_support_bound=dict(reachable_states_upper_bound=1000000))])
    price = receipt["owner_replay_value"] = owner_replay_value(base, receipt, 100000)
    assert price["probe"]
    # Slower on the prefix, faster on every forecast available at purchase.
    option = "lex-rank-interval"
    receipt["pilot_attempts"].append(dict(layout=option, wall_seconds=1200))
    winner, evidence = select_measured_owner(base, trial, option, receipt)
    assert winner == option and evidence["status"] == "OWNER_LAYOUT_REPLAY_FORECAST"
    assert min(evidence["replay_margins_seconds"]) > 0
    # An observed setup overrun can exhaust the entire predicted gain.
    receipt["pilot_attempts"][1]["wall_seconds"] = max(
        row["incumbent_seconds"] for row in price["replay_comparisons"])
    assert select_measured_owner(base, trial, option, receipt)[0] == "cyclic"


def test_owner_followup_keeps_joint_decision_when_only_reset_pays():
    from multigpubfs.execution_selection import _owner_replay_value

    base, witness, option = "ranked_dense", "ranked_dense_owner_1", "ranked_dense_owner_2"
    rows = {key: dict(scope="MATCHED_PREFIX", reason="PROFILE_LAYER_LIMIT",
                      layer_sizes=[1, 10, 100, 1000, 10000], rank_geometry=[1, 1],
                      wall_seconds=112001) for key in (base, witness)}
    stamps = {key: [0, 1000, 11000, 111000, 112000] for key in rows}
    domains = dict.fromkeys([base, witness, option], 1000000)
    price = _owner_replay_value(option, base, rows, stamps, domains, 10000000, witness=witness)
    assert price["posteriors"]["reset"]["decision_seconds"] > 0
    assert price["posteriors"]["pooled"]["decision_seconds"] < 0
    assert not price["probe"]
    rows[witness]["rank_geometry"] = [2, 1]
    assert _owner_replay_value(option, base, rows, stamps, domains, 10000000, witness=witness) is None
