"""Lossless coordinates for native traversals, archives and retained prefixes."""

from contextlib import ExitStack, contextmanager
import errno
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory, TemporaryFile, mkdtemp
from time import monotonic

from . import host_memory
from .execution_cache import coordinate_scope
from .graph_definition import I64_MAX, I64_MIN
from .memory_admission import AFFINE_DENSE_PHYSICAL_ELEMENTS, TraversalOutput, explicit_frontier_environment
from .path_coordinates import compile_path_coordinates, restore_path_state
from .synchronized_coordinates import compile_synchronized, restore_synchronized, verified_synchronized_graph


CERTIFIED_ORBIT_BOUND_ENV = "MGBFS_CERTIFIED_ORBIT_BOUND"


def certified_orbit_environment(graph, env, bounds):
    """Lower a coordinator proof to a native memory-only ceiling.

    Do not rewrite the public graph or its caller-supplied sizing hint.
    A rank may own the whole orbit; no uniformity is assumed. Unknown,
    stale, non-integer or non-representable certificates give no bound.
    """
    result = dict(env)
    result.pop(CERTIFIED_ORBIT_BOUND_ENV, None)
    if not isinstance(bounds, dict):
        return result
    count = bounds.get("certified_reachable_states")
    if type(count) is not int or not 0 < count < 1 << 64:
        return result
    hint = graph._data["expected_max_unique_states"]
    binding = bounds.get("graph_digest")
    if (hint is None or count < hint) and binding == graph.digest():
        result[CERTIFIED_ORBIT_BOUND_ENV] = f"{binding}:{count}"
    return result


class _EncodedProof(dict):
    """A certified decoder with a source and native graph binding."""


class _OrbitProof(_EncodedProof):
    """Keep the decoder local. Only graph identities enter public JSON."""
    def __init__(self, plan):
        super().__init__(schema=1, kind="unitriangular-orbit-v1",
                         original_graph_sha256=plan.source_digest, native_graph_sha256=plan.graph.digest(),
                         reachable_states=plan.orbit.domain, hull_states=plan.coordinates.domain,
                         original_state_elements=len(plan.decode(plan.graph.start)),
                         native_state_elements=plan.graph.state_elements)
        self.plan = plan
        if plan.synchronized is not None:
            self["synchronized"] = plan.synchronized
        decoder = (plan.orbit.prime, plan.orbit.inverse, plan.orbit.witnesses,
                   plan.coordinates.origin, plan.coordinates.basis)
        self["decoder_sha256"] = sha256(json.dumps(decoder, separators=(",", ":")).encode()).hexdigest()

class _ModuleProof(_EncodedProof):
    """Reversible module chart with a bound, not an orbit-size claim."""
    def __init__(self, plan):
        dict.__init__(self, plan.proof())
        self.plan = plan

class _FiniteDomainProof(_EncodedProof):
    """Invariant finite product with optional independent reachability proof."""
    def __init__(self,plan):
        dict.__init__(self,plan.proof())
        self.plan=plan


class _SchreierProof(_EncodedProof):
    """Exact reachable product of certified transversal digit blocks."""
    def __init__(self, plan):
        dict.__init__(self, plan.proof())
        self.plan = plan



def compile_traversal_coordinates(graph, *, preset, save_all_states=False, tune="auto",
                                  native_options=None, env=None, registry=None, deadline=None,
                                  output=None, certify_projection=None, orbit_bounds=None,
                                  deferred_projection=None):
    """Lower before device planning. The coordinator alone publishes decoded rows."""
    env = os.environ if env is None else env
    if (preset not in ("balanced", "maxmemory") or tune != "auto" or native_options
            or registry is not None or "MGBFS_PROFILE_REGISTRY" in env
            or explicit_frontier_environment(env)
            or any(k.startswith("MGBFS_DENSE_") for k in env)
            or "MGBFS_PROFILE_TERMINAL_EVIDENCE_DEPTH" in env
            or deadline is not None and monotonic() >= deadline):
        return graph, None
    native, proof = graph, None
    pending_word = None
    if graph.action_kind == "permutation":
        native, proof = compile_synchronized(graph, deadline=deadline)
    elif graph.action_kind == "matrix" and preset == "maxmemory":
        native, _, proof = compile_path_coordinates(graph, (), deadline=deadline)
    fallback = native, proof
    if ((graph.action_kind == "permutation" or graph.action_kind == "matrix" and proof is None)
            and (preset == "maxmemory" or certify_projection is not None)
            and (deadline is None or monotonic() < deadline)):
        from .physical_coordinates import compile_projected_orbit_graph
        from .affine_coordinates import AffineBudgetExceeded

        try:
            plan = compile_projected_orbit_graph(native, deadline=deadline)
        except AffineBudgetExceeded:
            plan = None
        if plan is not None and plan.graph.state_elements < native.state_elements:
            if proof is not None:
                plan = plan.compose_synchronized(proof)
            native, proof = plan.graph, _OrbitProof(plan)
    rooted_offers=[]
    if (preset=="maxmemory" and graph.action_kind=="matrix"
            and not isinstance(proof,_OrbitProof) and native.state_elements>1
            and (deadline is None or monotonic()<deadline)):
        from .rooted_sparse_packed import compile_rooted_sparse_certificate
        from .rooted_crt_coordinates import compile_rooted_crt_graph
        from .rooted_flat_module import compile_rooted_flat_module
        from .affine_coordinates import AffineBudgetExceeded
        from .structural_storage import ProofUnavailable
        # Acquire a single checked sparse rooted program; these are
        # complementary exact reductions, not graph-name special cases.
        try:source=compile_rooted_sparse_certificate(graph,deadline)
        except (AffineBudgetExceeded,ProofUnavailable,MemoryError):source=None
        if source is not None:
            for compiler in (compile_rooted_crt_graph,compile_rooted_flat_module):
                if deadline is not None and monotonic()>=deadline:break
                candidate=compiler(graph,deadline,source=source)
                if candidate is None or candidate.graph.digest()==native.digest():continue
                if deferred_projection is not None and not save_all_states:
                    offer=(candidate.graph,_FiniteDomainProof(candidate))
                    same=next((i for i,(g,_) in enumerate(rooted_offers)
                               if g.digest()==candidate.graph.digest()),None)
                    if same is None:rooted_offers.append(offer)
                    elif candidate.lower_bound>rooted_offers[same][1].plan.lower_bound:
                        rooted_offers[same]=offer
                elif (candidate.graph.state_elements<native.state_elements and
                      candidate.graph._data["action"]["rows"]*candidate.graph.state_elements
                      <= native._data["action"]["rows"]*native.state_elements):
                    native,proof=candidate.graph,_ModuleProof(candidate)
    if (preset == "maxmemory" and graph.action_kind == "matrix"
            and not isinstance(proof, _OrbitProof)
            and (deadline is None or monotonic() < deadline)):
        # Both row proposals share the same independently verified column
        # witness. Do not repeat its extraction or the old column search.
        from .affine_coordinates import _Budget, AffineBudgetExceeded
        from .root_module_coordinates import (compile_root_module_graph,
            compile_column_chart, JointRootModuleGraph)
        from .affine_module_coordinates import (compile_affine_module_graph,
            JointAffineModuleGraph, enables_existing_word_packing)
        from .structural_storage import ProofUnavailable
        from math import isqrt
        base, column_proof = fallback
        chart = None
        if column_proof is not None:
            try:
                chart = compile_column_chart(graph, base, column_proof, _Budget(None, deadline, None))
            except (AffineBudgetExceeded, ProofUnavailable, MemoryError):
                pass
        source = chart.graph if chart is not None else graph
        columns = source._data["action"]["cols"]

        def geometry(candidate):
            return (candidate.state_elements,
                    candidate._data["action"]["rows"] * candidate.state_elements)

        raw, work = geometry(native)
        if raw > columns:
            module = compile_root_module_graph(source, deadline=deadline)
            if module is not None:
                if chart is not None:
                    module = JointRootModuleGraph(chart, module)
                width, terms = geometry(module.graph)
                if width < raw and terms <= work:
                    native, proof = module.graph, _ModuleProof(module)
                    raw, work = width, terms

        # A nontrivial affine module needs at least one variable and one
        # fixed anchor row. Derive the row budget from the already admitted
        # alternative, not a magic dimension or graph family.
        max_rows = min(raw // columns, isqrt(work // columns))
        old_word = native._data["action"]["generators"][0]["modulo"] == 0
        if max_rows * columns == raw and not old_word:
            max_rows -= 1
        if max_rows >= 2 and (deadline is None or monotonic() < deadline):
            affine = compile_affine_module_graph(source, deadline=deadline, max_native_rows=max_rows)
            if affine is not None:
                if chart is not None:
                    affine = JointAffineModuleGraph(chart, affine)
                width, terms = geometry(affine.graph)
                # No larger raw fallback. For equal widths only add a
                # genuinely new checked packed-word option; live native
                # admission and the usual capacity selector still govern.
                if terms <= work and width < raw:
                    native, proof = affine.graph, _ModuleProof(affine)
                elif (terms <= work and width == raw and old_word
                      and affine.graph._data["action"]["generators"][0]["modulo"]):
                    if deferred_projection is not None:
                        # A modulus change at equal raw width is not a
                        # physical capacity win until a real worker catalog
                        # supports the new encoding. Keep the old graph
                        # until that one live check; do not compile twice.
                        pending_word = (affine.graph, _ModuleProof(affine))
                    elif enables_existing_word_packing(native, affine.graph, deadline):
                        # Pure host API: expose the independently checked
                        # proposal without claiming device admission.
                        native, proof = affine.graph, _ModuleProof(affine)
    if (preset == "maxmemory" and graph.action_kind == "matrix"
            and not isinstance(proof, _OrbitProof) and pending_word is None
            and (deadline is None or monotonic() < deadline)):
        # Physical equality survives arbitrary signed wrapping and mixed
        # final moduli. Do not treat the uniform-ring refusal as a graph
        # obstruction. The ordinary path chart remains an exact alternative.
        from .tied_matrix_rows import compile_tied_matrix_graph
        tied = compile_tied_matrix_graph(
            graph, deadline=deadline, maximum_elements=native.state_elements-1,
            maximum_terms=native._data["action"]["rows"]*native.state_elements)
        if (tied is not None and tied.graph.state_elements < native.state_elements
                and tied.graph._data["action"]["rows"] * tied.graph.state_elements
                    <= native._data["action"]["rows"] * native.state_elements):
            native, proof = tied.graph, _ModuleProof(tied)
    if (preset=="maxmemory" and graph.action_kind=="permutation"
            and deferred_projection is not None and not isinstance(proof,_OrbitProof)
            and (deadline is None or monotonic()<deadline)):
        # Unlike unitriangular orbit coordinates, an arbitrary invariant
        # binary hull can retain noncommuting and mixed-period labels.
        # Only a live native comparison may select this capacity offer.
        from .permutation_binary_hull import compile_permutation_binary_hull
        chart=compile_permutation_binary_hull(graph,deadline)
        if chart is not None and chart.graph.state_elements<native.state_elements:
            rooted_offers.append((chart.graph,_FiniteDomainProof(chart)))
    pending_schreier = None
    if (preset == "maxmemory" and deferred_projection is not None
            and pending_word is None and native.state_elements > 1
            and (deadline is None or monotonic() < deadline)):
        # A different native action representation is only a proposal.
        # The ordinary selector keeps the previous chart until the live
        # rank inventory and supported ranked codec show a capacity gain.
        from .schreier_digits import compile_schreier_product_graph
        from .structural_storage import ProofStorage, ProofUnavailable
        def check_schreier():
            if deadline is not None and monotonic() >= deadline:
                raise ProofUnavailable("SCHREIER_COORDINATE_DEADLINE")
        chart = compile_schreier_product_graph(
            graph, ProofStorage(check_schreier), maximum_elements=native.state_elements-1)
        if chart is not None and chart.graph.state_elements < native.state_elements:
            pending_schreier = (chart.graph, _SchreierProof(chart))
    pending_finite=[]
    if pending_word is None and pending_schreier is None:
        for candidate in rooted_offers:
            if candidate[0].digest()!=native.digest() and candidate[1].plan.bits<64*native.state_elements:
                pending_finite.append(candidate)
    if (preset=="maxmemory" and deferred_projection is not None and graph.action_kind=="matrix"
            and pending_word is None and pending_schreier is None and native.state_elements>1
            and (deadline is None or monotonic()<deadline)):
        from .finite_domain_coordinates import compile_finite_domain_portfolio
        finite=compile_finite_domain_portfolio(graph,deadline=deadline)
        if finite is not None:
            for chart in finite.charts:
                if chart.graph.digest()==native.digest() or chart.bits>=64*native.state_elements:continue
                receipt=_FiniteDomainProof(chart)
                receipt.acquisition_attempts=finite.attempts
                pending_finite.append((chart.graph,receipt))
    if ((proof is None and pending_word is None and pending_schreier is None and not pending_finite)
            or deadline is not None and monotonic() >= deadline):
        return graph, None
    if output is not None:
        # The workers transfer compact vectors. Only the coordinator needs
        # space for the original-width public snapshots and graph definition.
        try:
            host_memory.admit(graph, output=output)
        except (host_memory.HostMemoryAdmissionError, host_memory.HostDiskAdmissionError):
            return graph, None
        if deadline is not None and monotonic() >= deadline:
            return graph, None
    if pending_word is not None:
        deferred_projection.append(pending_word)
        if orbit_bounds is not None:
            # Only the identity is known here, not a reachable count.
            orbit_bounds["graph_digest"] = native.digest()
    elif pending_schreier is not None:
        deferred_projection.append(pending_schreier)
        if orbit_bounds is not None:
            # Exact rooted cardinality is invariant under both charts.
            orbit_bounds.update(graph_digest=native.digest(),
                                certified_reachable_states=pending_schreier[1]["reachable_states"])

    elif pending_finite:
        # A box alone is not an orbit count. A matching independent
        # lower certificate is an exact count in every exact chart.
        deferred_projection.extend(pending_finite)
        for _,receipt in pending_finite:
            count=receipt.get("reachable_states")
            if orbit_bounds is not None and count is not None:
                previous=orbit_bounds.get("certified_reachable_states",count)
                if previous!=count:
                    raise RuntimeError("FINITE_DOMAIN_CONFLICTING_ORBIT_CERTIFICATES")
                orbit_bounds.update(graph_digest=native.digest(),certified_reachable_states=count)
                diameter=receipt.get("diameter_bound")
                if diameter is not None:
                    orbit_bounds["certified_diameter_bound"]=min(diameter,orbit_bounds.get("certified_diameter_bound",diameter))

    # Smaller vectors alone do not justify changing the balanced GPU plan.
    if preset == "balanced" and isinstance(proof, _OrbitProof):
        if orbit_bounds is not None:
            # The isomorphism proves cardinality even if no layer formula
            # exists. Keep no decoder or target timing in the original plan.
            orbit_bounds.update(graph_digest=proof.plan.source_digest,
                                certified_reachable_states=proof.plan.orbit.domain)
        if not certify_projection(native):
            if deferred_projection is not None and (
                    proof["reachable_states"] < proof["hull_states"] or _recovers_width(proof)):
                deferred_projection.append((native, proof))
            if orbit_bounds is not None:
                orbit_bounds["graph_digest"] = fallback[0].digest()
            return fallback
    if orbit_bounds is not None and isinstance(proof,_ModuleProof) and proof.get("reachable_states") is not None:
        count=proof["reachable_states"]
        if orbit_bounds.get("certified_reachable_states",count)!=count:
            raise RuntimeError("INCONSISTENT_MODULE_ORBIT_CERTIFICATE")
        orbit_bounds["certified_reachable_states"]=count
    if orbit_bounds is not None and "certified_reachable_states" in orbit_bounds:
        orbit_bounds["graph_digest"] = native.digest()
    return native, proof


def _recovers_width(proof):
    # The baseline may already be synchronized. Only its actual worker
    # width can establish a refusal, not the original public state width.
    sync = proof.get("synchronized")
    baseline = sync["native_state_elements"] if sync else proof["original_state_elements"]
    return proof["native_state_elements"] <= AFFINE_DENSE_PHYSICAL_ELEMENTS < baseline


def _schreier_sparse_capacity(native, proof, baseline, inventory, capabilities, env,
                              deadline, save_all_states, topology, preset, dense_detail, outcome, native_plan_query=None):
    """Offer inline exact HASH when the current catalog has no comparable arm.

    Native Batch uses a variable-width resident byte arena, but the inline
    route record reserves 24 payload bytes. This screen proves a change in
    route geometry, not a physical capacity, throughput or completion claim.
    """
    from .memory_admission import (automatic_dense, automatic_coordinate_arms,
        distributed_rotation_arm, permutation_state_bytes, bounded_hash_available, _dense_rank_budgets)
    from .affine_packed import PackedAffineHashRecipe, NATIVE_PACKED_PROGRAM_LIMIT

    common = dict(compact_allowed=len(inventory)>1, save_all_states=save_all_states)
    # The optional default-plan contrast has no separately certified
    # archive storage envelope. Keep earlier archive selection semantics.
    if save_all_states:native_plan_query=None
    if (not bounded_hash_available(capabilities, env)
            or explicit_frontier_environment(env)
            or len(inventory)>1 and capabilities.get("segmented_packet_transport_v1") is not True):
        return outcome("RETAINED_BASELINE", "SCHREIER_PACKED_HASH_ABI_UNAVAILABLE", candidate=dense_detail)
    if deadline is not None and monotonic() >= deadline:
        return outcome("RETAINED_BASELINE", "SCHREIER_PROJECTION_DEADLINE", candidate=dense_detail)
    # The native baseline may already use inline route records without a codec.
    if (baseline.action_kind == "permutation" and baseline.state_elements <= 24
            and permutation_state_bytes(baseline) == 1):
        return outcome("RETAINED_BASELINE", "BASELINE_ALREADY_HAS_INLINE_HASH", candidate=dense_detail)
    # Every existing ranked codec uses a scalar u64. An exact projection with
    # N >= 2**64 excludes those *catalogued* codecs, not all possible storage.
    reachable = proof["reachable_states"]
    scalar_rank_excluded = reachable >= 1 << 64
    # All catalogued bitmap variants allocate at least one bit per
    # rank-domain state (colored storage needs two). No owner partition
    # can reduce that aggregate floor. This excludes only these fully
    # resident bitmap plans; it says nothing about sparse HASH or other
    # future representations.
    dense_domain_floor = (reachable + 7) // 8
    dense_budget = sum(_dense_rank_budgets(inventory))
    dense_storage_excluded = dense_domain_floor > dense_budget
    ranked_excluded = scalar_rank_excluded or dense_storage_excluded
    prior, old_coordinates, new_coordinates = {}, {}, {}
    if ranked_excluded:
        prior.update(status="EXCLUDED", reason=("EXACT_ORBIT_EXCEEDS_SCALAR_RANK" if scalar_rank_excluded
                     else "EXACT_ORBIT_VISITED_PLANE_EXCEEDS_AGGREGATE_VRAM"),
                     dense_domain_floor_bytes=dense_domain_floor, dense_available_bytes=dense_budget)
    else:
        old_memory, old_rank = automatic_dense(baseline, capabilities, env, {}, lambda:inventory,
            diagnostics=prior, rank_nodes=topology[1] if topology else None, **common)
        if old_memory is not None and old_rank is not None:
            return outcome("RETAINED_BASELINE", "BASELINE_ALREADY_ADMITS_RANK", candidate=dense_detail, baseline=prior)
        rotation = distributed_rotation_arm(baseline,preset,capabilities,env,world=len(inventory),**common)
        if rotation is not None:
            return outcome("RETAINED_BASELINE", "BASELINE_ALREADY_HAS_ROTATION_COORDINATES", candidate=dense_detail)
    # Acquire the new packed arm first. Only pay for baseline extraction if
    # the new representation is actually supported for this output contract.
    new = automatic_coordinate_arms(native,preset,capabilities,env,{},lambda:inventory,
        diagnostics=new_coordinates,deadline=deadline,topology=topology,packed_only=True,stop_after_first=True,**common)
    new_packed = [a for a in new if isinstance(a.recipe,PackedAffineHashRecipe)]
    if not new_packed:
        return outcome("RETAINED_BASELINE", "SCHREIER_NO_PACKED_HASH_CANDIDATE", candidate=dense_detail,
                       candidate_coordinates=new_coordinates)
    # Dynamic host storage depends on a fresh worker allocation: do not
    # stop on the first extended program and miss a legacy-compatible arm.
    def comparable(arm):
        if not isinstance(arm.recipe,PackedAffineHashRecipe):return True
        stats=old_coordinates[arm.recipe.candidate]
        return stats.get("proof_full_program_bytes",stats["native_program_bytes"])<=NATIVE_PACKED_PROGRAM_LIMIT
    new_stats=new_coordinates[new_packed[0].recipe.candidate]
    def potential(arm):
        if not isinstance(arm.recipe,PackedAffineHashRecipe):return False
        stats=old_coordinates[arm.recipe.candidate]
        return (native.generator_count==baseline.generator_count
            and new_stats["resident_elements"]<=stats["resident_elements"]
            and new_stats["native_generator_bytes"]<=stats["native_generator_bytes"]
            and (new_stats["resident_elements"]<stats["resident_elements"] or
                 new_stats["native_generator_bytes"]<stats["native_generator_bytes"]))
    def stop_baseline(arm):
        if native_plan_query is not None and potential(arm):return False
        return comparable(arm)
    old = automatic_coordinate_arms(baseline,preset,capabilities,env,{},lambda:inventory,
        diagnostics=old_coordinates,deadline=deadline,topology=topology,packed_only=ranked_excluded,stop_after_first=stop_baseline,**common)
    def summarize(catalog):
        # Diagnostics bind the actual recipe but do not duplicate entire
        # transition programmes/decoders into the public selection receipt.
        result={}
        for name,status in catalog.items():
            row={k:status[k] for k in ("status","reason","key_bytes","supported","rank_domain",
                    "resident_elements","resident_state_bytes","source_state_elements","native_program_bytes",
                    "native_program_minimum_bytes","native_generator_bytes","supported_program_bytes","proof_full_program_bytes","transition_layout","transition_rows") if k in status}
            certificate=status.get("coordinate_certificate")
            if isinstance(certificate,dict) and "key_bytes" in certificate:
                row.update(key_bytes=certificate["key_bytes"], program_digest=certificate["program_digest"])
            result[name]=row
        return result
    fields=dict(candidate=dense_detail,baseline=prior,candidate_coordinates=summarize(new_coordinates),
                baseline_coordinates=summarize(old_coordinates),scalar_rank_excluded=scalar_rank_excluded,
                dense_storage_excluded=dense_storage_excluded)
    if deadline is not None and monotonic() >= deadline:
        return outcome("RETAINED_BASELINE", "SCHREIER_PROJECTION_DEADLINE", **fields)
    if any(a.memory.backend=="permutation_bitmap" for a in old):
        return outcome("RETAINED_BASELINE", "BASELINE_ALREADY_ADMITS_COORDINATES", **fields)
    old_packed=[v for a in old for v in (a,*a.alternatives) if isinstance(v.recipe,PackedAffineHashRecipe)]
    if any(v.get("status")=="ANALYSIS_UNVERIFIED" for v in old_coordinates.values()):
        return outcome("RETAINED_BASELINE", "BASELINE_PACKED_HASH_ANALYSIS_UNVERIFIED", **fields)
    witness=new_packed[0].recipe
    if old_packed:
        new_stats=new_coordinates[witness.candidate]
        # Robust preference only when all existing packed alternatives need
        # extra host admission and the new legacy program has no greater
        # resident width or immutable native charge. No GPU speed inference.
        # An ordinary comparable inline arm still retains the baseline.
        safer=(new_stats.get("proof_full_program_bytes",new_stats["native_program_bytes"])<=NATIVE_PACKED_PROGRAM_LIMIT
            and native.generator_count==baseline.generator_count
            and all(not comparable(a)
                and new_stats["resident_elements"]<=old_coordinates[a.recipe.candidate]["resident_elements"]
                and new_stats["native_generator_bytes"]<=old_coordinates[a.recipe.candidate]["native_generator_bytes"]
                for a in old_packed))
        if not safer:
            if native_plan_query is None or not all(potential(a) for a in old_packed):
                return outcome("RETAINED_BASELINE", "BASELINE_ALREADY_HAS_PACKED_HASH", **fields)
            from .packed_projection_admission import compare_packed_projection
            comparison=compare_packed_projection(native_plan_query,baseline,old_packed,native,new_packed[0],
                inventory,reachable,deadline,old_coordinates)
            fields["native_capacity_comparison"]=comparison
            if comparison["status"]!="CANDIDATE":
                return outcome("RETAINED_BASELINE",comparison["reason"],**fields)
            fields["comparison"]=comparison["reason"]
        else:
            fields["comparison"]="LEGACY_PROGRAM_AVOIDS_EXTRA_HOST_ADMISSION_WITH_NO_LARGER_NATIVE_CHARGE"
    return outcome("CANDIDATE", "SCHREIER_PACKED_HASH_CAPACITY_SCREEN", **fields,
                   packed_candidate=witness.candidate, key_bytes=witness.certificate["key_bytes"],
                   baseline_raw_row_bytes=baseline.state_elements*(permutation_state_bytes(baseline)
                       if baseline.action_kind=="permutation" else 8), native_admission_required=True)


def capacity_projection(candidate, inventory, capabilities, env, deadline, save_all_states, *,
                        topology=None, baseline=None, preset="balanced", diagnostics=None,native_plan_query=None):
    """Recover a certified packed option or a previously excluded dense option.

    A visited plane and two frontier planes need three uint64 words
    per 64 positions even without metadata. Allow arbitrary owner cuts
    for this impossibility proof. Actual compact admission is stricter.
    """
    from .memory_admission import _dense_rank_budgets, automatic_affine_coordinates

    native, proof = candidate
    def outcome(status, reason, **fields):
        if diagnostics is not None:
            diagnostics.update(outcome=status, reason=reason, **fields)
        return status=="CANDIDATE"
    if not inventory or any(k.startswith("MGBFS_DENSE_") for k in env):
        return outcome("RETAINED_BASELINE","LIVE_INVENTORY_OR_EXPLICIT_COORDINATES")
    if isinstance(proof,_FiniteDomainProof):
        if preset!="maxmemory" or baseline is None or save_all_states or native_plan_query is None:
            return outcome("RETAINED_BASELINE","FINITE_DOMAIN_NATIVE_COMPARISON_UNAVAILABLE")
        from .finite_domain_projection import compare_finite_domain_projection
        result=compare_finite_domain_projection(baseline,native,proof.plan,inventory,capabilities,env,
                                        deadline,topology,native_plan_query)
        return outcome(result["status"],result["reason"],comparison=result)
    if isinstance(proof, _SchreierProof):
        if (preset != "maxmemory" or baseline is None or native.action_kind != "permutation"
                or native.state_elements >= baseline.state_elements
                or deadline is not None and monotonic() >= deadline):
            return outcome("RETAINED_BASELINE","SCHREIER_PROJECTION_CONTRACT")
        if save_all_states and capabilities.get("graph_save_all_states_v1") is not True:
            return outcome("RETAINED_BASELINE","SCHREIER_ARCHIVE_ABI_UNAVAILABLE")
        from .memory_admission import (automatic_dense, automatic_coordinate_arms,
                                       uniform_matrix_rank_domain_possible)
        # Screen exactly the native ranked graph and output mode.
        common = dict(compact_allowed=len(inventory)>1, save_all_states=save_all_states)
        detail={}
        memory, rank = automatic_dense(native,capabilities,env,{},lambda:inventory,
                                      diagnostics=detail,rank_nodes=topology[1] if topology else None,**common)
        if memory is None or rank is None or rank[0] != proof["reachable_states"]:
            return _schreier_sparse_capacity(native,proof,baseline,inventory,capabilities,env,
                deadline,save_all_states,topology,preset,detail,outcome,native_plan_query)
        if deadline is not None and monotonic() >= deadline:
            return outcome("RETAINED_BASELINE","SCHREIER_PROJECTION_DEADLINE")
        prior={}
        # Both graphs have the same certified N reachable states.
        # A comparable ranked domain cannot be smaller than N, so it
        # must be exactly N. The current uniform matrix ranked codecs
        # have q-power domains. Exclude only this comparison if the
        # exact N has a different arithmetic shape; unranked HASH
        # fallback is still supported on the selected graph.
        if uniform_matrix_rank_domain_possible(baseline,rank[0]) is False:
            return outcome("CANDIDATE","SCHREIER_EXACT_RANK_CAPACITY_SCREEN",
                rank_domain=rank[0],candidate=detail,baseline_coordinates=dict(
                    status="EXCLUDED",reason="EXACT_RANK_DOMAIN_NOT_MATRIX_MODULUS_POWER",
                    modulus=baseline._data["action"]["generators"][0]["modulo"]),
                native_admission_required=True)
        old_memory,old_rank=automatic_dense(baseline,capabilities,env,{},lambda:inventory,
                                      diagnostics=prior,rank_nodes=topology[1] if topology else None,**common)
        if old_memory is not None and old_rank is not None and old_rank[0] <= rank[0]:
            return outcome("RETAINED_BASELINE","BASELINE_ALREADY_ADMITS_COMPARABLE_RANK",
                           candidate=detail,baseline=prior)
        # Affine/cyclic codecs may fit even when the ordinary dense
        # screen declines. Do not mistake that decline for a general
        # capacity obstruction. Use the same live catalog as the
        # subsequent native selector, with its existing deadline.
        old_coordinates={}
        alternatives=automatic_coordinate_arms(
            baseline,preset,capabilities,env,{},lambda:inventory,
            diagnostics=old_coordinates,deadline=deadline,topology=topology,dense_only=True,**common)
        if deadline is not None and monotonic() >= deadline:
            return outcome("RETAINED_BASELINE","SCHREIER_PROJECTION_DEADLINE",
                           candidate=detail,baseline=prior,baseline_coordinates=old_coordinates)
        if any(a.memory.backend=="permutation_bitmap" and a.rank_domain is not None
               and a.rank_domain <= rank[0] for a in alternatives):
            return outcome("RETAINED_BASELINE","BASELINE_ALREADY_ADMITS_COMPARABLE_COORDINATES",
                           candidate=detail,baseline=prior,baseline_coordinates=old_coordinates)
        return outcome("CANDIDATE","SCHREIER_EXACT_RANK_CAPACITY_SCREEN",
                       rank_domain=rank[0],candidate=detail,baseline=prior,
                       baseline_coordinates=old_coordinates,native_admission_required=True)
    if isinstance(proof, _ModuleProof):
        # This path is created only for equal-width word->residue
        # transformations. Recheck the *actual* baseline and native ABI.
        if (preset != "maxmemory" or baseline is None
                or baseline.action_kind != "matrix" or native.action_kind != "matrix"
                or baseline._data["action"]["generators"][0]["modulo"] != 0
                or not native._data["action"]["generators"][0]["modulo"]
                or native.state_elements != baseline.state_elements
                or native._data["action"]["rows"] > baseline._data["action"]["rows"]
                or deadline is not None and monotonic() >= deadline):
            return outcome("RETAINED_BASELINE","WORD_PROJECTION_CONTRACT")
        from .memory_admission import automatic_packed_affine_hash
        # Both adapters use the ordinary native catalog, including archive
        # and packet capability gating. Return only a checked candidate;
        # the later normal selector still performs actual native admission.
        attempts=[]
        for adapter in ("matrix", "matrix-residue"):
            detail={}
            arm = automatic_packed_affine_hash(
                native, preset, capabilities, env, {}, lambda: inventory,
                adapter=adapter, compact_allowed=len(inventory)>1,
                save_all_states=save_all_states, deadline=deadline, diagnostics=detail)
            attempts.append(dict(adapter=adapter,status=detail.get("status"),reason=detail.get("reason")))
            if arm is not None and arm.recipe.certificate["key_bytes"] < 8*baseline.state_elements:
                certificate=arm.recipe.certificate
                return outcome("CANDIDATE","LIVE_PACKED_CATALOG_CERTIFIED",
                    adapter=adapter,key_bytes=certificate["key_bytes"],program_digest=certificate["program_digest"],
                    native_admission_required=True,attempts=attempts)
        return outcome("RETAINED_BASELINE","NO_PACKED_CANDIDATE",attempts=attempts)
    capacity = sum((budget // (3 * 8)) * 64 for budget in _dense_rank_budgets(inventory))
    if proof["reachable_states"] > capacity:
        return outcome("RETAINED_BASELINE","DENSE_FLOOR_EXCEEDS_CAPACITY")
    if capacity >= proof["hull_states"] and not _recovers_width(proof):
        return outcome("RETAINED_BASELINE","NO_CERTIFIED_DENSE_CAPACITY_ADVANTAGE")
    arm = automatic_affine_coordinates(
        native, "balanced", capabilities, env, {}, lambda: inventory, adapter="matrix",
        compact_allowed=len(inventory) > 1, save_all_states=save_all_states, deadline=deadline, topology=topology,
    )
    if arm is not None and arm.rank_domain == proof["reachable_states"]:
        return outcome("CANDIDATE","CERTIFIED_DENSE_CAPACITY",native_admission_required=True)
    return outcome("RETAINED_BASELINE","NO_DENSE_CANDIDATE")


def _decode_samples(original, native, proof, raw, sizes, *, analytic_sample_timeout=False):
    snapshot = json.loads(raw)
    if (not isinstance(snapshot, dict) or snapshot.get("schema") != 2
            or snapshot.get("state_encoding") != "signed_int64_vectors"
            or any(snapshot.get(k, 1000) != 1000 for k in ("current_sample_limit", "current_sample_global_limit"))
            or not isinstance(sizes, (list, tuple)) or not sizes or sizes[0] != 1
            or any(type(size) is not int or size < 1 for size in sizes)):
        raise RuntimeError("TRAVERSAL_COORDINATES_SNAPSHOT")
    previous = sizes[-2] if len(sizes) > 1 and sizes[-2] < 1000 else 0
    if isinstance(proof, _EncodedProof):
        decode = lambda row, receipt: receipt.plan.decode(row)
    elif original.action_kind == "permutation":
        positions = proof["representative_positions"]
        decode = restore_synchronized
    else:
        positions = [i + j for i in range(0, original.state_elements, proof["original_columns"])
                     for j in proof["representative_columns"]]
        decode = restore_path_state
    seed, original_seed = native.start, original.start
    seen = set()
    for field, expected, depth in (("current", min(1000, sizes[-1]), len(sizes) - 1),
                                   ("previous_small", previous, len(sizes) - 2)):
        rows = snapshot.get(field)
        # Only the local analytic iterator can time out after proving the
        # counts. Never relax a native snapshot or a sealed archive.
        if (not isinstance(rows, list) or len(rows) > expected or
                len(rows) < expected and not (analytic_sample_timeout and (field == "current" or not rows))):
            raise RuntimeError("TRAVERSAL_COORDINATES_SAMPLE_COUNT")
        decoded = []
        for row in rows:
            if (not isinstance(row, list) or len(row) != native.state_elements
                    or any(type(x) is not int or not I64_MIN <= x <= I64_MAX for x in row)
                    or tuple(row) in seen):
                raise RuntimeError("TRAVERSAL_COORDINATES_SAMPLE")
            seen.add(tuple(row))
            full = decode(row, proof)
            if (len(full) != original.state_elements
                    or (proof.plan.encode(full) if isinstance(proof, _EncodedProof) else [full[i] for i in positions]) != row
                    or depth == 0 and full != original_seed
                    or depth > 0 and row == seed):
                raise RuntimeError("TRAVERSAL_COORDINATES_ROUND_TRIP")
            decoded.append(full)
        snapshot[field] = decoded
    return json.dumps(snapshot, separators=(",", ":")).encode()


def _replace_files(output, payloads):
    """Stage every byte first. On a rename error restore the prior generation."""
    with TemporaryDirectory(prefix=".columns-", dir=output) as temp:
        staging = Path(temp)
        for name, data in payloads.items():
            if data is not None:
                (staging / name).write_bytes(data)
        changed = []
        try:
            for name in payloads:
                dest, previous = output / name, staging / (name + ".previous")
                if dest.exists():
                    dest.rename(previous)
                changed.append((dest, previous))
                if payloads[name] is not None:
                    (staging / name).replace(dest)
        except BaseException:
            for dest, previous in reversed(changed):
                if previous.exists():
                    previous.replace(dest)
                else:
                    dest.unlink(missing_ok=True)
            raise


def _restore(original, native, output, report, proof, *, persist_report, save_all_states,
             analytic_sample_timeout=False):
    original_digest, native_digest = original.digest(), native.digest()
    original_action, native_action = original.action, native.action
    columns = proof.get("representative_columns")
    synchronized = original.action_kind == "permutation"
    orbit = isinstance(proof, _EncodedProof)
    if orbit:
        if (proof != type(proof)(proof.plan)
                or original_digest != proof.plan.source_digest or native_digest != proof.plan.graph.digest()
                or proof.plan.decode(native.start) != original.start):
            raise RuntimeError("TRAVERSAL_COORDINATES_IDENTITY")
        reached = sum(report.get("layer_sizes") or ())
        # A closed module is only a cardinality upper bound. Never require
        # its entire domain to be reached by a complete traversal.
        exact = proof.get("reachable_states")
        bound = proof.plan.hull_size if exact is None else exact
        if reached > bound or (exact is not None and report.get("status") == "COMPLETE"
                              and reached != exact):
            raise RuntimeError("INCONSISTENT_PREFIX_REACHABILITY")
    elif synchronized:
        lowered = verified_synchronized_graph(original, proof)
        if lowered is None or lowered.to_dict() != native.to_dict():
            raise RuntimeError("TRAVERSAL_COORDINATES_IDENTITY")
    elif (proof.get("original_graph_sha256") != original_digest or proof.get("native_graph_sha256") != native_digest
            or proof.get("original_state_elements") != original.state_elements
            or proof.get("native_state_elements") != native.state_elements
            or proof.get("rows") != original_action["rows"]
            or proof.get("original_columns") != original_action["cols"]
            or proof.get("native_columns") != native_action["cols"]
            or not isinstance(columns, list) or len(columns) != native_action["cols"]
            or any(type(c) is not int or not 0 <= c < original_action["cols"] for c in columns)
            or len(set(columns)) != len(columns)
            or native.state_elements >= original.state_elements
            or native_action != dict(original_action, cols=proof["native_columns"])
            or native.generator_names != original.generator_names
            or restore_path_state(native.start, proof) != original.start):
        raise RuntimeError("TRAVERSAL_COORDINATES_IDENTITY")
    if (report.get("graph_digest") != native_digest or report.get("status") not in ("COMPLETE", "INCOMPLETE")
            or (report.get("state_archive") is not None) != save_all_states
            or report.get("save_all_states", save_all_states) is not save_all_states
            or (not synchronized and not orbit and report.get("terminal_states_sha256") is not None) or report.get("path_targets") is not None
            or report.get("path_window") is not None or (output / "state-archive.json").exists() != save_all_states):
        raise RuntimeError("TRAVERSAL_COORDINATES_CONTRACT")
    graph_file = output / "graph.json"
    if graph_file.exists() and json.loads(graph_file.read_bytes()) not in (native.to_dict(), original.to_dict()):
        raise RuntimeError("TRAVERSAL_COORDINATES_GRAPH_FILE")
    raw = (output / "states.json").read_bytes()
    if sha256(raw).hexdigest() != report.get("states_sha256"):
        raise RuntimeError("TRAVERSAL_COORDINATES_CHECKSUM")
    states = _decode_samples(original, native, proof, raw, report.get("layer_sizes"),
                             analytic_sample_timeout=analytic_sample_timeout and not save_all_states)
    # Rank receipts, admission, pilot observations and capacity profiles keep
    # their native identities. Only the merged public artifact is expanded.
    evidence = dict(proof, native_states_sha256=report["states_sha256"],
                    result_contract=TraversalOutput.requested(save_all_states).value)
    restored = dict(report, graph_digest=original_digest, states_sha256=sha256(states).hexdigest(),
                    native_traversal_coordinates=evidence)
    files = {"graph.json": original.to_json().encode(), "states.json": states}
    if report.get("terminal_states_sha256") is not None:
        from .traversal_receipt import read_terminal_evidence, merge_terminal_evidence

        terminal = read_terminal_evidence(output, report)
        for field in ("current", "previous_small"):
            terminal[field] = [proof.plan.decode(row) if orbit else restore_synchronized(row, proof)
                               for row in terminal[field]]
        data = merge_terminal_evidence(restored, [terminal]).encode()
        # Optional full evidence has a 1 MiB reader limit even after expansion.
        if len(data) > 1 << 20:
            restored.pop("terminal_states_sha256")
            data = None
        files["terminal_states.json"] = data
    if save_all_states:
        from .traversal_receipt import wrap_projected_archive

        restored["state_archive"], files["state-archive.json"] = wrap_projected_archive(
            output, original, native, report, proof,
        )
    if persist_report:
        files["report.json"] = json.dumps(restored, separators=(",", ":")).encode()
    _replace_files(output, files)
    return restored


def restore_traversal_result(original, native, output, report, coordinates, *, save_all_states=False,
                             analytic_sample_timeout=False):
    """The normal session finalizer writes the resulting report exactly once."""
    if coordinates is None:
        return report
    return _restore(original, native, Path(output), report, coordinates,
                    persist_report=False, save_all_states=save_all_states,
                    analytic_sample_timeout=analytic_sample_timeout)


def restore_capacity_prefix(original, native, output, error, coordinates, *, save_all_states=False):
    """A failed retry bypasses session finalization. Publish only the retained run."""
    prefix = getattr(error, "capacity_best_prefix", None)
    if coordinates is None or prefix is None:
        return
    output = Path(output).absolute()
    if prefix.get("output") != str(output) or prefix.get("graph_digest") != native.digest():
        raise RuntimeError("TRAVERSAL_COORDINATES_PREFIX_IDENTITY")
    report = json.loads((output / "report.json").read_bytes())
    sizes = report.get("layer_sizes")
    if (report.get("status") != "INCOMPLETE" or not sizes or sizes != prefix.get("layer_sizes")
            or len(sizes) - 1 != prefix.get("completed_depth")
            or report.get("states_sha256") != prefix.get("states_sha256")):
        raise RuntimeError("TRAVERSAL_COORDINATES_PREFIX_MISMATCH")
    if save_all_states:
        retained = report.get("state_archive")
        if (not isinstance(retained, dict) or not retained.get("manifest_sha256")
                or retained["manifest_sha256"] != prefix.get("archive_manifest_sha256")
                or "archive_completed_through_depth" not in prefix
                or retained.get("completed_through_depth") != prefix["archive_completed_through_depth"]):
            raise RuntimeError("TRAVERSAL_COORDINATES_ARCHIVE_PREFIX_MISMATCH")
    restored = _restore(original, native, output, report, coordinates,
                        persist_report=True, save_all_states=save_all_states)
    error.capacity_best_prefix = dict(
        prefix, graph_digest=restored["graph_digest"], states_sha256=restored["states_sha256"],
        native_traversal_coordinates=restored["native_traversal_coordinates"],
    )
    if save_all_states:
        error.capacity_best_prefix["archive_manifest_sha256"] = restored["state_archive"]["manifest_sha256"]


@contextmanager
def _publication_space(root, original, native, proof, archive):
    # The rank writers can use nearly all remaining disk. Hold only the
    # coordinator's extra bytes, on the same volume, until all writers drain.
    if not archive:
        yield lambda: None
        return
    size = (host_memory.archive_finalization_reserve(original.state_elements)
            - host_memory.archive_finalization_reserve(native.state_elements)
            + len(original.to_json().encode()) + 3 * len(json.dumps(proof)) + (2 << 20))
    with TemporaryFile(dir=root) as space:
        try:
            if hasattr(os, "posix_fallocate"):
                try:
                    os.posix_fallocate(space.fileno(), 0, size)
                    size = 0
                except OSError as exc:
                    if exc.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL):
                        raise
            if size:
                chunk = bytes(64 << 10)
                while size:
                    size -= space.write(chunk[:size])
                space.flush()
                os.fsync(space.fileno())
        except OSError as exc:
            if exc.errno not in (errno.ENOSPC, errno.EDQUOT):
                raise
            raise host_memory.HostDiskAdmissionError("Insufficient space for original snapshots") from exc
        yield space.close


@contextmanager
def projection_publisher(original, output, *, save_all_states):
    """Replace an unstarted plan without publishing or retaining its reserve."""
    with ExitStack() as active:
        pending = None
        replacing = False

        def select(native, proof):
            nonlocal pending, replacing
            if pending is not None:
                if pending.exists():
                    raise RuntimeError("PROJECTION_ALREADY_STARTED")
                replacing = True
                active.close()
                replacing = False
            pending, release = active.enter_context(projected_output(
                original, native, output, proof, save_all_states=save_all_states,
                superseded=lambda: replacing))
            return pending, release

        yield select


@contextmanager
def projected_output(original, native, output, proof, *, save_all_states, superseded=lambda: False):
    """Publish only original-coordinate snapshots, including retained stops."""
    output.parent.mkdir(parents=True, exist_ok=True)
    root = Path(mkdtemp(prefix=".mgbfs-columns-", dir=output.parent))
    pending = root / "result"
    token = coordinate_scope.set((proof["schema"], proof["kind"], proof["original_graph_sha256"]))
    keep = False

    def publish():
        if output.exists():
            raise FileExistsError(output)
        pending.rename(output)

    try:
        with _publication_space(root, original, native, proof, save_all_states) as release:
            yield pending, release
        if not superseded():
            publish()
    except BaseException as error:
        if getattr(error, "capacity_best_prefix", None) is not None:
            try:
                restore_capacity_prefix(original, native, pending, error, proof, save_all_states=save_all_states)
                publish()
                error.capacity_best_prefix["output"] = str(output)
            except Exception as cause:
                error.capacity_best_prefix = None
                error.capacity_prefix_restore_error = str(cause)
        # On a failed decode, retain native rank files for recovery. They
        # cannot appear at the public output with the wrong graph identity.
        if save_all_states and any(root.iterdir()):
            keep = True
            error.archive_recovery_directory = str(root)
        raise
    finally:
        coordinate_scope.reset(token)
        if not keep:
            shutil.rmtree(root)



class ProjectedAnalyticArchive:
    """Reuse a completed physical layer proof while storing only its
    certified synchronized representative positions.
    """
    def __init__(self,orbit,proof):
        self.orbit=orbit
        self.positions=tuple(proof["representative_positions"])

    def __getattr__(self,name):
        if name in ("archive_blocks","packed_archive_reader"):raise AttributeError(name)
        return getattr(self.orbit,name)

    def iter_layer_states(self,depth):
        for row in self.orbit.iter_layer_states(depth):
            yield tuple(row[i] for i in self.positions)
