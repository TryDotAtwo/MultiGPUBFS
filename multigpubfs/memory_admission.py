"""Storage policy shared by local and external BFS sessions."""

from collections import Counter
from dataclasses import dataclass, replace
from enum import Enum
import json
from math import factorial, prod
from hashlib import sha256
from time import monotonic
from typing import Literal, TypeAlias, TypedDict

from .host_memory import (
    ColdHistoryBudget, HISTORY_TMPFS_CGROUP_ENV, HISTORY_TMPFS_ENV, HISTORY_TMPFS_GROUPS_ENV, STATE_ARCHIVE_DISK_ENV,
)
from .affine_packed import (
    PACKED_AFFINE_ABI, PACKED_AFFINE_OUTPUT_ABI, PACKED_AFFINE_ARCHIVE_ABI,
    PACKED_AFFINE_STRUCTURAL_ABI, PACKED_RESIDUE_ABI, PACKED_ROOTED_BOX_ABI, PACKED_ROOTED_SPARSE_ABI, PACKED_ROOTED_SYNCHRONY_ABI, PACKED_IDEAL_ABI,
    PACKED_AFFINE_ENV, PACKED_AFFINE_EXPECTED_ENV, PACKED_SPARSE_ROWS_ENV, PackedAffineHashRecipe,
)


class TraversalOutput(Enum):
    LAYER_COUNTS = "LAYER_COUNTS"
    STATE_ARCHIVE = "STATE_ARCHIVE"

    @classmethod
    def requested(cls, save_all_states: bool) -> "TraversalOutput":
        return cls.STATE_ARCHIVE if save_all_states else cls.LAYER_COUNTS

    @property
    def allows_layer_count_pilots(self) -> bool:
        return self is TraversalOutput.LAYER_COUNTS

    def pilot_refusal(self, capabilities: dict) -> str | None:
        if self.allows_layer_count_pilots or all(capabilities.get(feature) is True for feature in (
            "graph_save_all_states_v1", "graph_profile_state_archive_v1",
        )):
            return None
        return "STATE_ARCHIVE_PILOT_UNAVAILABLE"


@dataclass(frozen=True)
class TraversalRequest:
    """Immutable semantic input to the local/external traversal catalog.

    JSON snapshots preserve the lossless graph/start and nested policy values
    without retaining mutable dictionaries owned by either launcher. Inventory
    is ordered by physical rank; acquisition and any later live re-admission
    remain launcher responsibilities. A missing snapshot is acquired lazily
    only if a supported coordinate catalog needs it.
    """

    graph_json: str
    capabilities_json: str
    environment_json: str
    options_json: str
    preset: Literal["balanced", "maxmemory"]
    tune: Literal["auto", "full", "off"]
    output: TraversalOutput
    world: int
    compact_allowed: bool
    same_host: bool
    rank_nodes: tuple | None
    max_seconds: float | None
    deadline: float | None
    inventory_json: str | None = None

    @classmethod
    def build(cls, graph, preset, tune, output, capabilities, env, options, *, world,
              compact_allowed, same_host=False, rank_nodes=None, max_seconds=None,
              deadline=None, inventory=None):
        if (preset not in ("balanced", "maxmemory") or tune not in ("auto", "full", "off")
                or not isinstance(output, TraversalOutput) or type(world) is not int or world < 1
                or rank_nodes is not None and len(rank_nodes) != world):
            raise ValueError("TRAVERSAL_REQUEST_SHAPE")
        if inventory is not None and len(inventory) != world:
            raise ValueError("TRAVERSAL_RANK_INVENTORY_SHAPE")
        snapshot = lambda value: json.dumps(value, sort_keys=True, separators=(",", ":"))
        return cls(graph.to_json(), snapshot(capabilities), snapshot(env), snapshot(options),
                   preset, tune, output, world, compact_allowed, same_host,
                   None if rank_nodes is None else tuple(rank_nodes), max_seconds, deadline,
                   None if inventory is None else snapshot(inventory))

    @property
    def graph(self):
        from .graph_definition import GraphDefinition

        return GraphDefinition.from_dict(json.loads(self.graph_json))

    @property
    def capabilities(self):
        return json.loads(self.capabilities_json)

    @property
    def environment(self):
        return json.loads(self.environment_json)

    @property
    def options(self):
        return json.loads(self.options_json)

    @property
    def inventory(self):
        return None if self.inventory_json is None else json.loads(self.inventory_json)

    @property
    def automatic(self):
        return self.tune == "auto" and not self.options


@dataclass(frozen=True)
class PreliminaryTraversal:
    """Shared compatibility/domain screen; native workspace admission is final."""

    request: TraversalRequest
    dense: "TraversalMemory | None"
    dense_geometry: tuple | None
    coordinate_arms: tuple
    rotation_arm: "TraversalArm | None"
    excluded_json: str

    @property
    def excluded(self):
        return json.loads(self.excluded_json)

    def compile(self, baseline, resolve, *, balanced_key, host_budget=None, cold_budget=None,
                tmpfs_budget=None, excluded=None):
        request = self.request
        if excluded is not None:
            excluded.update(self.excluded)
        return compile_traversal_arms(
            request.graph, request.preset, baseline, resolve, request.capabilities, request.environment,
            balanced_key=balanced_key, automatic=request.automatic,
            compact_allowed=request.automatic and request.compact_allowed,
            save_all_states=request.output is TraversalOutput.STATE_ARCHIVE, world=request.world,
            dense=self.dense, dense_geometry=self.dense_geometry, dense_inventory=request.inventory,
            host_budget=host_budget, cold_budget=cold_budget, tmpfs_budget=tmpfs_budget,
            same_host=request.same_host, rank_nodes=request.rank_nodes, rotation_arm=self.rotation_arm,
            coordinate_arms=self.coordinate_arms, excluded=excluded, deadline=request.deadline,
        )


def preliminary_traversal_candidates(request, load_inventory):
    """Construct the same supported exact candidates for both launchers.

    Capabilities/environment are already negotiated across the assigned ranks.
    This function owns no rendezvous, process launch, pilot or fresh deadline.
    All coordinate compilers consume the caller's single absolute deadline.
    """
    graph = request.graph
    capabilities, env, options = request.capabilities, request.environment, request.options
    snapshot = request.inventory_json

    def inventory():
        nonlocal snapshot
        if snapshot is None:
            ranks = load_inventory()
            if not ranks:
                return ranks
            if len(ranks) != request.world:
                raise ValueError("TRAVERSAL_RANK_INVENTORY_SHAPE")
            snapshot = json.dumps(ranks, sort_keys=True, separators=(",", ":"))
        return json.loads(snapshot)

    excluded, dense_status = {}, {}
    dense, geometry = automatic_dense(
        graph, capabilities, env, options, inventory, compact_allowed=request.compact_allowed,
        certified_only=request.tune != "auto", save_all_states=request.output is TraversalOutput.STATE_ARCHIVE,
        diagnostics=dense_status, rank_nodes=request.rank_nodes,
    )
    if dense is None and dense_status:
        excluded["ranked_dense"] = dense_status
    coordinate_status = {}
    coordinates = (automatic_coordinate_arms(
        graph, request.preset, capabilities, env, options, inventory,
        compact_allowed=request.compact_allowed, save_all_states=request.output is TraversalOutput.STATE_ARCHIVE,
        diagnostics=coordinate_status, deadline=request.deadline,
        topology=(request.same_host, request.rank_nodes),
    ) if request.automatic else ())
    from .affine_semantic_cache import active_scope
    scope=active_scope()
    if scope is not None:
        scope.release_for(graph)
    for key, status in coordinate_status.items():
        excluded.update(status.get("plans_excluded", {}))
        if status and status.get("status") != "CANDIDATE":
            excluded[key] = status
    rotation = (distributed_rotation_arm(
        graph, request.preset, capabilities, env, world=request.world,
        compact_allowed=request.compact_allowed, save_all_states=request.output is TraversalOutput.STATE_ARCHIVE,
    ) if request.automatic else None)
    return PreliminaryTraversal(replace(request, inventory_json=snapshot), dense, geometry, coordinates, rotation,
                                json.dumps(excluded, sort_keys=True, separators=(",", ":")))


class BitmapSuffixInterval(TypedDict):
    suffix_length: int


BitmapOwnerLayout: TypeAlias = Literal["auto", "cyclic", "lex-rank-interval"] | BitmapSuffixInterval
BITMAP_OWNER_LAYOUT_ENV = (
    "MGBFS_SEGMENT_BITMAP_OWNER_PAGE",
    "MGBFS_SEGMENT_BITMAP_OWNER_ORDER",
    "MGBFS_SEGMENT_BITMAP_OWNER_SUFFIX",
)
BITMAP_MULTISET_INTERVAL_ABI = "bitmap_dense_multiset_rank_interval_v1"
BITMAP_RELATIVE_ADJACENT_ABI = "bitmap_dense_relative_adjacent_rank_v1"
BITMAP_MIXED_WIDE_ABI = "bitmap_dense_mixed_wide_states_v1"
BITMAP_CYCLIC_PHASE_ABI = "bitmap_dense_cyclic_phase_v1"
DENSE_CYCLIC_PHASE_ENV = "MGBFS_DENSE_CYCLIC_PHASE"
DENSE_CYCLIC_PHASE_ARM = "ranked_dense_cyclic_phase"
DENSE_PHASE_INTERVAL_ARM = DENSE_CYCLIC_PHASE_ARM + "_interval"
BITMAP_PRIME_PHASE_ABI = "bitmap_dense_prime_phase_span_v1"
DENSE_PRIME_PHASE_ENV = "MGBFS_DENSE_PRIME_PHASE_SPAN"
DENSE_PRIME_PHASE_ARM = "ranked_dense_prime_phase_span"
BITMAP_AFFINE_ABI = "bitmap_dense_affine_coordinates_v1"
# Width of the worker's physical affine state, not the host graph or rank.
AFFINE_DENSE_PHYSICAL_ELEMENTS = 256
DENSE_AFFINE_ENV = "MGBFS_DENSE_AFFINE_COORDINATES"
BITMAP_AFFINE_LAYOUT_ABI = "bitmap_dense_affine_layout_v1"
BITMAP_AFFINE_CYCLIC_LAYOUT_ABI = "bitmap_dense_affine_cyclic_layout_v2"
BITMAP_AFFINE_INTERVAL_LAYOUT_ABI = "bitmap_dense_affine_interval_layout_v3"
DENSE_AFFINE_LAYOUT_ENV = "MGBFS_DENSE_AFFINE_LAYOUT"
DENSE_AFFINE_BINARY_ENV = "MGBFS_DENSE_AFFINE_BINARY"
BITMAP_AFFINE_BINARY_ABI = "bitmap_dense_affine_binary_v1"
DENSE_AFFINE_SPARSE_ENV = "MGBFS_DENSE_AFFINE_SPARSE"
BITMAP_AFFINE_SPARSE_ABI = "bitmap_dense_affine_sparse_v1"
DENSE_AFFINE_PROGRAM_ENV = "MGBFS_DENSE_AFFINE_PROGRAM"
BITMAP_AFFINE_DELTA_ABI = "bitmap_dense_affine_delta_v1"
# Both CUDA decoders bound the final absolute offset, header included.
AFFINE_PROGRAM_WORDS = 8192
AFFINE_LAYOUT_REQUEST_BYTES = 24 << 10


@dataclass(frozen=True)
class DenseGenerationOperator:
    key: str
    capability: str
    environment: str
    worker_field: str
    receipt_field: str
    candidate_suffix: str = "binary"
    supports_xor_pull: bool = False


AFFINE_BINARY_GENERATION = DenseGenerationOperator(
    "affine-binary-v1", BITMAP_AFFINE_BINARY_ABI, DENSE_AFFINE_BINARY_ENV,
    "affine_binary", "bitmap_affine_binary_generation", supports_xor_pull=True,
)
AFFINE_SPARSE_GENERATION = DenseGenerationOperator(
    "affine-sparse-v1", BITMAP_AFFINE_SPARSE_ABI, DENSE_AFFINE_SPARSE_ENV,
    "affine_sparse", "bitmap_affine_sparse_generation", candidate_suffix="sparse",
)
# Keep the old operator IDs and wire contracts for older workers. The new
# operators require the very same device decoders plus a Rust lowering ABI.
AFFINE_BINARY_DELTA_GENERATION = replace(
    AFFINE_BINARY_GENERATION, key="affine-binary-delta-v1", candidate_suffix="binary_delta",
    supports_xor_pull=False,
)
AFFINE_SPARSE_DELTA_GENERATION = replace(
    AFFINE_SPARSE_GENERATION, key="affine-sparse-delta-v1", candidate_suffix="sparse_delta",
)
_AFFINE_DELTA_DECODERS = {
    AFFINE_BINARY_DELTA_GENERATION: AFFINE_BINARY_GENERATION,
    AFFINE_SPARSE_DELTA_GENERATION: AFFINE_SPARSE_GENERATION,
}
_AFFINE_GENERATORS = (AFFINE_BINARY_GENERATION, AFFINE_SPARSE_GENERATION, *_AFFINE_DELTA_DECODERS)


@dataclass(frozen=True)
class DenseCoordinateCodec:
    """One negotiated exact coordinate ABI, independent of generation/storage."""

    candidate: str
    capability: str
    environment: str
    worker_field: str
    receipt_codec: str
    selection_reason: str
    certificate_field: str | None = None
    worker_value: str = "1"
    request_environment: str | None = None
    request_worker_field: str | None = None
    canonical_candidate: str | None = None
    generation_operators: tuple[DenseGenerationOperator, ...] = ()


@dataclass(frozen=True)
class DenseTraversalRecipe:
    """An executable coordinate x generation x frontier plan and its receipt contract."""

    candidate: str
    coordinates: DenseCoordinateCodec
    generation: Literal["direct", "materialized"] | None
    frontier_bits: Literal[2, 3] = 3
    control: str | None = None
    color_control: bool = False
    logical_owners: tuple[int, ...] = ()
    certificate: dict | None = None
    request: str | None = None
    coordinate_control: str | None = None
    proposal: dict | None = None
    compilation: dict | None = None
    operator: DenseGenerationOperator | None = None
    operator_certificate: dict | None = None
    expansion: Literal["push", "xor-pull-auto"] = "push"
    execution_control: str | None = None
    grouped_pull: bool = False
    pull_grouping: tuple[int, int, int] | None = None
    route_geometry: Literal["requested", "balanced"] = "requested"
    owner_layout: Literal["cyclic", "mixed-rank-interval"] = "cyclic"
    # A distinct direct implementation, only when the same native program
    # cannot be installed on the canonical basis. Never a missing timing.
    unrepresentable_control: str | None = None

    def evidence(self):
        evidence = {
            "coordinate_codec": self.coordinates.receipt_codec,
            "generation": self.generation, "frontier_bits": self.frontier_bits,
            "logical_owners": list(self.logical_owners),
            "route_geometry": self.route_geometry,
        }
        if self.owner_layout == "mixed-rank-interval":
            evidence.update(owner_layout=self.owner_layout, coordinate_plan=self.candidate,
                            coordinate_control=self.coordinate_control, coordinate_proposal=self.proposal)
        if self.coordinates.certificate_field is not None:
            evidence.update(coordinate_certificate_field=self.coordinates.certificate_field,
                            coordinate_certificate=self.certificate)
        if self.operator is not None:
            evidence["generation_operator"] = dict(
                key=self.operator.key, receipt_field=self.operator.receipt_field,
                certificate=self.operator_certificate,
            )
            evidence["expansion_policy"] = self.expansion
            evidence["xor_pull_grouped"] = self.grouped_pull
            if self.grouped_pull:
                evidence["xor_pull_grouping"] = self.pull_grouping
        if self.compilation is not None:
            evidence["coordinate_compilation"] = self.compilation
        if self.coordinates.request_environment is not None:
            actual = "MIXED_AFFINE_PUSH" if self.generation == "direct" else "MATERIALIZED_AFFINE_PUSH"
            if self.operator_certificate is not None:
                actual = {"xor-masks-v1": "XOR_MASK_PUSH", "binary-delta-rows-v1": "SPARSE_BINARY_AFFINE_PUSH",
                          "prime-delta-rows-v1": "SPARSE_PRIME_AFFINE_PUSH",
                          "tagged-affine-v1": "TAGGED_AFFINE_PUSH"}[self.operator_certificate["mode"]]
                if self.expansion == "xor-pull-auto":
                    actual = "XOR_GROUPED_PULL_AUTO" if self.grouped_pull else "XOR_PULL_AUTO"
            proposal = None if self.proposal is None else dict(self.proposal, actual_generation=actual)
            if self.unrepresentable_control is not None and proposal is not None:
                proposal["unavailable_control"] = self.unrepresentable_control
            evidence.update(coordinate_plan=self.candidate,
                            coordinate_request_digest=(sha256(self.request.encode("utf-8")).hexdigest()
                                                       if self.request is not None else None),
                            coordinate_control=self.coordinate_control, coordinate_proposal=proposal)
        return evidence

    def lower(self, memory):
        workers = replace(memory.workers, **{self.coordinates.worker_field: self.coordinates.worker_value},
                          direct_rank="1" if self.generation == "direct" else "0")
        if self.operator is not None:
            workers = replace(workers, **{self.operator.worker_field: "1"},
                              affine_program="delta" if self.operator in _AFFINE_DELTA_DECODERS else None,
                              xor_pull="auto" if self.expansion == "xor-pull-auto" else "0",
                              xor_pull_grouped="1" if self.grouped_pull else "0")
        if self.coordinates.request_worker_field is not None:
            if self.request is None:
                raise ValueError("COORDINATE_NATIVE_REQUEST_REQUIRED")
            workers = replace(workers, **{self.coordinates.request_worker_field: self.request})
        if self.frontier_bits == 2 or self.color_control:
            workers = replace(workers, dense_color_bits=str(self.frontier_bits), xor_pull="0",
                              dense_prefix="flat", dense_active_index="0")
        if self.owner_layout == "mixed-rank-interval":
            options = dict(memory.launch_options)
            options.pop("bitmap_owner_layout", None)
            memory = replace(memory, launch_options=options)
            workers = replace(workers, dense_mixed_interval="1")
        return replace(memory, workers=workers)


CYCLIC_PHASE_COORDINATES = DenseCoordinateCodec(
    DENSE_CYCLIC_PHASE_ARM, BITMAP_CYCLIC_PHASE_ABI, DENSE_CYCLIC_PHASE_ENV, "cyclic_phase",
    "cyclic-phase-product-v1", "CERTIFIED_CYCLIC_PHASE_PRODUCT",
)
PRIME_PHASE_COORDINATES = DenseCoordinateCodec(
    DENSE_PRIME_PHASE_ARM, BITMAP_PRIME_PHASE_ABI, DENSE_PRIME_PHASE_ENV, "prime_phase_span",
    "prime-phase-span-v1", "CERTIFIED_PRIME_PHASE_SPAN", "bitmap_prime_phase_span",
)
AFFINE_COORDINATES = tuple(
    DenseCoordinateCodec(
        f"ranked_dense_affine_{adapter}", BITMAP_AFFINE_ABI, DENSE_AFFINE_ENV, "affine_coordinates",
        "affine-coordinates-v1", "CERTIFIED_INVARIANT_AFFINE_HULL", "bitmap_affine_coordinates", adapter,
        generation_operators=_AFFINE_GENERATORS,
    ) for adapter in ("matrix", "cyclic", "permutation")
)
MATRIX_STRUCTURAL_COORDINATES = DenseCoordinateCodec(
    "ranked_dense_matrix_structural", "bitmap_dense_matrix_structural_v1", DENSE_AFFINE_ENV,
    "affine_coordinates", "matrix-structural-affine-v1", "CERTIFIED_MATRIX_STRUCTURAL_PHYSICAL_CODEC",
    "bitmap_affine_coordinates", "matrix-structural",
    generation_operators=_AFFINE_GENERATORS,
)
MATRIX_RESIDUE_COORDINATES = DenseCoordinateCodec(
    "ranked_dense_matrix_residue", "bitmap_dense_matrix_residue_v1", DENSE_AFFINE_ENV,
    "affine_coordinates", "matrix-residue-v1", "CERTIFIED_MODULAR_COORDINATE_BOX",
    "bitmap_affine_coordinates", "matrix-residue",
)
MATRIX_RESIDUE_SPAN = DenseCoordinateCodec(
    "ranked_dense_matrix_residue_span", "bitmap_dense_matrix_residue_span_v1", DENSE_AFFINE_ENV,
    "affine_coordinates", "matrix-residue-span-v1", "CERTIFIED_FREE_MODULAR_SUBMODULE",
    "bitmap_affine_coordinates", "matrix-residue-span",
)
MATRIX_QUADRATIC = DenseCoordinateCodec(
    "ranked_dense_matrix_quadratic", "bitmap_dense_matrix_quadratic_v1", DENSE_AFFINE_ENV,
    "affine_coordinates", "matrix-quadratic-v1", "CERTIFIED_QUADRATIC_PROJECTION",
    "bitmap_affine_coordinates", "matrix-quadratic",
)
RESIDUE_COORDINATES = (MATRIX_RESIDUE_COORDINATES, MATRIX_RESIDUE_SPAN, MATRIX_QUADRATIC)
AFFINE_NATIVE_COORDINATES = (*AFFINE_COORDINATES, MATRIX_STRUCTURAL_COORDINATES, *RESIDUE_COORDINATES)
AFFINE_LAYOUT_COORDINATES = tuple(
    DenseCoordinateCodec(
        f"{codec.candidate}_layout", BITMAP_AFFINE_LAYOUT_ABI, codec.environment, codec.worker_field,
        "affine-layout-v1", "CERTIFIED_AFFINE_LAYOUT_PROPOSAL", codec.certificate_field, codec.worker_value,
        DENSE_AFFINE_LAYOUT_ENV, "affine_layout", codec.candidate,
        generation_operators=_AFFINE_GENERATORS,
    ) for codec in (*AFFINE_COORDINATES, MATRIX_STRUCTURAL_COORDINATES)
)


# These are distinct algebraic objectives of the native layout ABI.
# Their control is always the original representation with the same operator.
# The shape of this registry does not depend on the graph or the device name.
_AFFINE_BASIS_ALTERNATIVES = {
    (codec.canonical_candidate, objective): replace(codec, candidate=codec.candidate + "_" + objective)
    for codec in AFFINE_LAYOUT_COORDINATES
    # The original structural layout identifier belongs to the central extension.
    for objective in (("image", "sources", "moves", "bias", "dual", "flag", "dual_flag", "owner", "quotient")
                      if codec.worker_value == "matrix-structural" else ("moves", "bias", "dual", "flag", "dual_flag", "owner", "quotient"))
}

# A distinct control graph for the joint action: compare Q to the
# *same interval map*, and compare that map to its cyclic control.
_INTERVAL_OBJECTIVES = {"interval_aggregate": "aggregate", "interval_busiest": "busiest",
                        "interval_support": "support"}
_AFFINE_INTERVAL_LAYOUTS = {
    (codec.canonical_candidate, objective): replace(codec, candidate=codec.candidate + "_" + objective)
    for codec in AFFINE_LAYOUT_COORDINATES for objective in _INTERVAL_OBJECTIVES
}


def coordinate_environment_keys():
    return frozenset({DENSE_AFFINE_PROGRAM_ENV}).union(key for codec in DENSE_COORDINATE_CODECS
                     for key in (codec.environment, codec.request_environment,
                                 *(operator.environment for operator in codec.generation_operators)) if key is not None)


# The legacy identity allows either generation only for old callers/receipts.
# Newly compiled plans always bind one concrete generation before any pilot.


def _normal_geometry_recipe(recipe):
    """Keep the exact program/control cohort while varying only route sizing."""
    suffix = "_normal_geometry"
    return replace(
        recipe, candidate=recipe.candidate + suffix, route_geometry="balanced",
        control=None if recipe.control is None else recipe.control + suffix,
        execution_control=None if recipe.execution_control is None else recipe.execution_control + suffix,
        coordinate_control=None if recipe.coordinate_control is None else recipe.coordinate_control + suffix,
        unrepresentable_control=(None if recipe.unrepresentable_control is None
                                 else recipe.unrepresentable_control + suffix),
    )


def coordinate_dense_recipes(codec):
    """Finite executable generation/frontier products for a negotiated exact codec."""
    if codec in RESIDUE_COORDINATES:
        direct = DenseTraversalRecipe(codec.candidate, codec, "direct")
        interval = replace(direct, candidate=direct.candidate + "_interval",
                           owner_layout="mixed-rank-interval", coordinate_control=direct.candidate)
        return {plan.candidate: plan for plan in (direct, interval, _normal_geometry_recipe(direct),
                                                   _normal_geometry_recipe(interval))}
    templates = (
        DenseTraversalRecipe(codec.candidate, codec, None),
        DenseTraversalRecipe(f"{codec.candidate}_materialized", codec, "materialized"),
        DenseTraversalRecipe(f"{codec.candidate}_colors_control", codec, "direct", color_control=True),
        DenseTraversalRecipe(f"{codec.candidate}_colors", codec, "direct", 2,
                             f"{codec.candidate}_colors_control"),
    )
    for operator in codec.generation_operators:
        base = f"{codec.candidate}_{operator.candidate_suffix}"
        templates += (
            DenseTraversalRecipe(base, codec, "direct", operator=operator),
            DenseTraversalRecipe(f"{base}_colors_control", codec, "direct", color_control=True, operator=operator),
            DenseTraversalRecipe(f"{base}_colors", codec, "direct", 2, f"{base}_colors_control", operator=operator),
        )
        if operator.supports_xor_pull:
            templates += (
                DenseTraversalRecipe(f"{base}_pull", codec, "direct", operator=operator,
                                     expansion="xor-pull-auto", execution_control=base),
                DenseTraversalRecipe(f"{base}_pull_grouped", codec, "direct", operator=operator,
                                     expansion="xor-pull-auto", execution_control=f"{base}_pull", grouped_pull=True),
            )
    if codec in AFFINE_NATIVE_COORDINATES:
        # Keep the same generated operator, frontier and route geometry
        # on both sides. Only the logical partition may change.
        templates += tuple(
            replace(plan, candidate=plan.candidate + "_interval", generation="direct",
                    coordinate_control=plan.candidate, owner_layout="mixed-rank-interval",
                    control=plan.control + "_interval" if plan.control else None)
            for plan in templates if plan.expansion == "push" and plan.generation != "materialized")
    if codec == CYCLIC_PHASE_COORDINATES:
        templates += (DenseTraversalRecipe(DENSE_PHASE_INTERVAL_ARM, codec, "direct",
                                           coordinate_control=codec.candidate,
                                           owner_layout="mixed-rank-interval"),)
    if codec in _AFFINE_INTERVAL_LAYOUTS.values():
        # A mixed interval is direct Push. Its peer has the same decoder
        # and frontier, but uses the untransformed coordinates.
        templates = tuple(replace(
            recipe, control=None, generation="direct", owner_layout="mixed-rank-interval",
            coordinate_control=codec.canonical_candidate + recipe.candidate[len(codec.candidate):] + "_interval",
        ) for recipe in templates if recipe.expansion == "push" and recipe.generation != "materialized")
    elif codec.canonical_candidate is not None:
        templates = tuple(replace(
            recipe, control=None,
            coordinate_control=codec.canonical_candidate + recipe.candidate[len(codec.candidate):],
        ) for recipe in templates)
    # Register both geometries before constructing the proof/control maps. The
    # automatic maxmemory catalog alone offers the normal-routing alternatives;
    # balanced and explicit requests retain their existing candidate portfolio.
    templates += tuple(_normal_geometry_recipe(recipe) for recipe in templates)
    return {recipe.candidate: recipe for recipe in templates}


DENSE_COORDINATE_CODECS = (CYCLIC_PHASE_COORDINATES, PRIME_PHASE_COORDINATES,
                           *AFFINE_NATIVE_COORDINATES, *AFFINE_LAYOUT_COORDINATES,
                           *_AFFINE_BASIS_ALTERNATIVES.values(), *_AFFINE_INTERVAL_LAYOUTS.values())
DENSE_COORDINATE_RECIPES = {
    key: recipe for codec in DENSE_COORDINATE_CODECS for key, recipe in coordinate_dense_recipes(codec).items()
}


def _standalone_layout_templates(recipes):
    """Register identities separately so the matched comparison graph stays strict."""
    for plan in recipes.values():
        if (not plan.coordinates.canonical_candidate or plan.operator is None
                or plan.expansion != "push" or plan.route_geometry != "requested"):
            continue
        original = recipes[plan.coordinate_control]
        # A two-bit frontier still needs its own three-bit control on this
        # same Q, subject to the existing per-rank capacity refusal rules.
        color = None
        if original.control:
            suffix = original.control[len(original.coordinates.candidate):]
            if plan.owner_layout == "mixed-rank-interval":
                # The interval is part of this codec's name, not of its
                # decoder suffix. Only the canonical peer uses the suffix.
                suffix = suffix.removesuffix("_interval")
            color = plan.coordinates.candidate + suffix + "_standalone"
        standalone = replace(plan, candidate=plan.candidate + "_standalone", control=color,
                             unrepresentable_control=plan.coordinate_control, coordinate_control=None)
        yield standalone
        yield _normal_geometry_recipe(standalone)


DENSE_COORDINATE_RECIPES.update({
    plan.candidate: plan for plan in _standalone_layout_templates(DENSE_COORDINATE_RECIPES)
})
DENSE_COORDINATE_PULL_CONTROLS = {
    key: recipe.execution_control for key, recipe in DENSE_COORDINATE_RECIPES.items()
    if recipe.execution_control is not None
}
DENSE_LAYOUT_CONTROLS = {
    key: recipe.coordinate_control for key, recipe in DENSE_COORDINATE_RECIPES.items()
    if recipe.coordinate_control is not None
}

BITMAP_MIXED_INTERVAL_ABI = "bitmap_dense_mixed_rank_interval_v1"
BITMAP_AFFINE_INTERVAL_ABI = "bitmap_dense_affine_interval_v1"
BITMAP_WEIGHTED_INTERVAL_ABI = "bitmap_dense_weighted_interval_v1"
BITMAP_WEIGHTED_GENERATION_ABI = "bitmap_dense_weighted_generation_v1"
BITMAP_WEIGHTED_ADJACENT_ABI = "bitmap_dense_weighted_adjacent_v1"
BITMAP_WEIGHTED_ORDINAL_ABI = "bitmap_dense_weighted_ordinal_v1"
BITMAP_WEIGHTED_ROTATION_ABI = "segmented_dense_weighted_rotation_v1"
BITMAP_WEIGHTED_ROTATION_ARCHIVE_ABI = "segmented_dense_weighted_rotation_archive_v1"
BITMAP_WEIGHTED_ROTATION_BASIS_ABI = "segmented_dense_weighted_rotation_shift_basis_v2"
BITMAP_WEIGHTED_ROTATION_COMPOSED_ABI = "segmented_dense_weighted_rotation_composed_cycle_v1"
BITMAP_WEIGHTED_ROTATION_MAX_DEGREE = "segmented_dense_weighted_rotation_max_degree"
BITMAP_WEIGHTED_ROTATION_MULTISET_MAX_DEGREE = "segmented_dense_weighted_rotation_multiset_max_degree"
WEIGHTED_INTERVAL_ENV = "MGBFS_SEGMENT_DENSE_WEIGHTED_INTERVAL"
WEIGHTED_ORDINAL_ENV = "MGBFS_SEGMENT_DENSE_WEIGHTED_ORDINAL"
WEIGHTED_ROTATION_ENV = "MGBFS_SEGMENT_DENSE_WEIGHTED_ROTATION"
WEIGHTED_ROTATION_MULTISET_ENV = "MGBFS_SEGMENT_DENSE_WEIGHTED_ROTATION_MULTISET"
BITMAP_MIXED_INTERVAL_GENERATION_ABI = "bitmap_dense_mixed_interval_generation_v1"
BITMAP_MIXED_INTERVAL_GENERATION_OVERLAP_ABI = "bitmap_dense_mixed_interval_generation_overlap_v1"
BITMAP_MIXED_INTERVAL_GENERATION_V2_ABI = "bitmap_dense_mixed_interval_generation_v2"
BITMAP_MIXED_INTERVAL_COLOR_ABI = "bitmap_dense_mixed_interval_colors_v1"
BITMAP_MIXED_UNEVEN_PULL_ABI = "bitmap_dense_mixed_uneven_pull_v1"
MIXED_INTERVAL_ENV = "MGBFS_SEGMENT_DENSE_MIXED_INTERVAL"
MIXED_INTERVAL_GENERATION_ENV = "MGBFS_SEGMENT_DENSE_MIXED_INTERVAL_GENERATION"
BITMAP_XOR_I64_ABI = "bitmap_dense_xor_i64_states_v1"
BITMAP_BINARY_MATRIX_ABI = "bitmap_dense_binary_matrix_v1"
BITMAP_BINARY_MATRIX_WIDE_ABI = "bitmap_dense_binary_matrix_wide_v1"
DENSE_COLOR_BITS_ENV = "MGBFS_DENSE_COLOR_BITS"
DENSE_COLOR_ABI = "bitmap_dense_ranked_colors_v1"
DENSE_COLOR_ARCHIVE_ABI = "bitmap_dense_ranked_colors_archive_v1"
DENSE_GROUPED_COLOR_ABI = "bitmap_dense_grouped_colors_v1"
DENSE_LOCAL_COLOR_ABI = "bitmap_dense_local_ranked_colors_v1"
LOCAL_DIRECT_RANK_ABI = "bitmap_dense_local_direct_rank_v1"
LOCAL_DIRECT_ARCHIVE_ABI = "bitmap_dense_local_direct_archive_v1"
LOCAL_DIRECT_RANK_ENV = "MGBFS_DENSE_LOCAL_DIRECT_RANK"
LOCAL_DIRECT_RANK_ARM = "ranked_dense_local_rank"
LOCAL_XOR_PULL_ARM = "ranked_dense_local_xor_pull"
LOCAL_MIXED_PULL_ARM = "ranked_dense_local_mixed_pull"
LOCAL_PULL_ARMS = frozenset((LOCAL_XOR_PULL_ARM, LOCAL_MIXED_PULL_ARM))
COLD_HISTORY_ARM = "hash_cold_history"
TMPFS_HISTORY_ARM = "hash_tmpfs_history"
_COLD_HISTORY_CONTROLS = {COLD_HISTORY_ARM: "disk", TMPFS_HISTORY_ARM: "tmpfs"}
COLD_HISTORY_REDUCED_ARMS = {control: f"{control}_reduced" for control in _COLD_HISTORY_CONTROLS}
COLD_HISTORY_MEDIA = {
    **_COLD_HISTORY_CONTROLS,
    **{folded: _COLD_HISTORY_CONTROLS[control] for control, folded in COLD_HISTORY_REDUCED_ARMS.items()},
}
COLD_HISTORY_TMPFS_ABI = "segmented_exact_cold_history_tmpfs_v1"
COLD_HISTORY_TMPFS_CGROUP_ABI = "segmented_exact_cold_history_tmpfs_cgroup_v1"
COLD_HISTORY_TMPFS_GROUPS_ABI = "segmented_exact_cold_history_tmpfs_groups_v1"
COLD_HISTORY_TMPFS_ARCHIVE_ABI = "segmented_exact_cold_history_tmpfs_archive_v1"
LOOP_FREE_HASH_ARM = "hash_loop_free"
WIDE_SENDER_FILTER_ARM = "hash_wide_sender_filter"
WIDE_SENDER_FILTER_CONTROL = "hash_generation_control"
REDUCED_WIDE_FILTER_ARM = "hash_reduced_wide_sender_filter"
REDUCED_WIDE_FILTER_CONTROL = "hash_reduced_wide_sender_control"
WIDE_SENDER_FILTER_ENV = "MGBFS_SEGMENT_WIDE_SENDER_FILTER"
WIDE_SENDER_FILTER_AUTO_ABI = "segmented_wide_sender_filter_auto_v1"
BOUNDARY_WIDE_FILTER_ARM = "hash_boundary_wide_filter"
BOUNDARY_WIDE_FILTER_CONTROL = "hash_boundary_control"
BOUNDARY_WIDE_FILTER_ABI = "segmented_compact_boundary_wide_filter_v1"
WIDE_SENDER_FILTER_CONTROLS = {
    WIDE_SENDER_FILTER_ARM: WIDE_SENDER_FILTER_CONTROL,
    BOUNDARY_WIDE_FILTER_ARM: BOUNDARY_WIDE_FILTER_CONTROL,
    REDUCED_WIDE_FILTER_ARM: REDUCED_WIDE_FILTER_CONTROL,
}
MAX_DENSE_PULL_WORKSPACE_BYTES = 32 << 20
DENSE_PULL_SPARSE_ENV = "MGBFS_DENSE_XOR_PULL_SPARSE_EXCHANGE"
COMPACT_CAROUSEL_ARM = "segmented_exchange_compact_carousel"
BALANCED_COMPACT_CONTROL_ARM = "balanced_exchange_compact_control"


def compact_carousel_control(candidates):
    # A hash generation control replaces the ordinary compact recipe when
    # both would execute the same work. Neither uses adaptive delegation.
    return next((key for key in (BALANCED_COMPACT_CONTROL_ARM, "segmented_exchange_compact", BOUNDARY_WIDE_FILTER_CONTROL,
                                 WIDE_SENDER_FILTER_CONTROL)
                 if key in candidates), None)


def compact_hash_pilot_group(candidates):
    """Matched compact mechanisms that can share one launch geometry."""
    control = compact_carousel_control(candidates)
    folded_pair = ((REDUCED_WIDE_FILTER_CONTROL, REDUCED_WIDE_FILTER_ARM)
                   if REDUCED_WIDE_FILTER_CONTROL in candidates and REDUCED_WIDE_FILTER_ARM in candidates else ())
    if control is None:
        return folded_pair
    arms = (COMPACT_CAROUSEL_ARM,)
    if control == BOUNDARY_WIDE_FILTER_CONTROL:
        arms += (BOUNDARY_WIDE_FILTER_ARM,)
    if control == WIDE_SENDER_FILTER_CONTROL:
        arms += (WIDE_SENDER_FILTER_ARM, "hash_generation_adaptive")
    return (control, *(arm for arm in arms if arm in candidates), *folded_pair)


def bitmap_owner_interval_kind(graph) -> Literal["ordinal", "multiset"] | None:
    degree = graph.state_elements
    if not 2 <= degree <= 16 or graph.action["kind"] != "permutation":
        return None
    symbols = set(graph.start)
    if symbols != set(range(len(symbols))):
        return None
    return "ordinal" if len(symbols) == degree else "multiset"


def require_bitmap_owner_interval_capability(graph, capabilities):
    if capabilities.get("bitmap_dense_rank_interval_v1") is not True:
        raise RuntimeError("BITMAP_OWNER_INTERVAL_NATIVE_ABI_MISSING")
    if (bitmap_owner_interval_kind(graph) == "multiset"
            and capabilities.get(BITMAP_MULTISET_INTERVAL_ABI) is not True):
        raise RuntimeError("BITMAP_OWNER_MULTISET_INTERVAL_NATIVE_ABI_MISSING")


def bitmap_owner_interval_suffix(graph, layout: BitmapOwnerLayout | None) -> int | None:
    if layout is None or isinstance(layout, str) and layout in ("auto", "cyclic"):
        return None
    if isinstance(layout, str) and layout == "lex-rank-interval":
        suffix = 0
    elif isinstance(layout, dict) and layout.keys() == {"suffix_length"}:
        suffix = layout["suffix_length"]
        if type(suffix) is not int or not 1 <= suffix <= graph.state_elements:
            raise ValueError("INVALID_BITMAP_OWNER_SUFFIX_LENGTH")
    else:
        raise ValueError("INVALID_BITMAP_OWNER_LAYOUT")
    if bitmap_owner_interval_kind(graph) is None:
        raise ValueError("BITMAP_OWNER_INTERVAL_REQUIRES_ORDINAL_PERMUTATION_OR_CONTIGUOUS_MULTISET")
    return suffix


def configure_bitmap_owner_layout(graph, options):
    layout = options.get("bitmap_owner_layout")
    if layout is None:
        options.pop("bitmap_owner_layout", None)
        return
    if layout == "auto":
        return
    suffix = bitmap_owner_interval_suffix(graph, layout)
    if options.get("bitmap_owner_page", 0) != 0:
        raise ValueError("BITMAP_OWNER_LAYOUT_CONFLICT: bitmap_owner_page")
    if suffix is None:
        return
    if options.get("segment_rows") is not None:
        raise ValueError("BITMAP_OWNER_LAYOUT_CONFLICT: segment_rows")
    for key, value in (
        ("memory_backend", "permutation_bitmap"),
        ("segment_strategy", "atomic"),
        ("bitmap_frontier", "dense"),
        ("bitmap_pack4", True),
        ("transport", "compact"),
    ):
        selected = options.setdefault(key, value)
        if type(selected) is not type(value) or selected != value:
            raise ValueError("BITMAP_OWNER_LAYOUT_CONFLICT: " + key)


def bitmap_pack4_bits(graph):
    elements = graph.state_elements
    if not 1 <= elements <= 64:
        return None
    distinct = len(set(graph.start))
    bits = 4 if elements <= 16 else max(1, (distinct - 1).bit_length())
    return bits if distinct <= 16 and elements * bits <= 64 else None


def _pack4_supported(graph, capabilities):
    return (
        bitmap_pack4_bits(graph) is not None
        and capabilities.get("bitmap_pack4_experimental_v1") is True
        and (graph.state_elements <= 16 or capabilities.get("bitmap_pack4_adaptive_v2") is True)
    )


def _default_pack4(graph, preset, capabilities, env, options):
    return (
        preset == "maxmemory"
        and _pack4_supported(graph, capabilities)
        and options.get("bitmap_frontier", env.get("MGBFS_BITMAP_FRONTIER")) != "dense"
        and "bitmap_pack4" not in options
        and "MGBFS_SEGMENT_PACK4" not in env
    )


def bitmap_frontier_row_bytes(elements, state_bytes, pack4):
    # Adaptive Pack4 changes the dictionary slot width, but all versions
    # store one u64 per row.
    return 8 if pack4 else elements * state_bytes


def permutation_state_bytes(graph):
    # Match Rust's preferred_state_bytes. A permutation preserves the input alphabet.
    return 1 if all(0 <= value <= 255 for value in graph.start) else 8


def mixed_rank_requires_wide_abi(graph):
    # The wide mixed ABI covers unpacked states, including short signed rows.
    # Candidate routing and deduplication operate on ranks of either row format.
    return graph.state_elements > 24 or permutation_state_bytes(graph) == 8


def bitmap_frontier_banks(env, *, maxmemory=False):
    if env.get("MGBFS_BITMAP_FRONTIER") == "dense":
        return 2
    banks = env.get("MGBFS_BITMAP_BANKS", "2" if maxmemory else "3")
    if banks not in ("2", "3"):
        raise ValueError("BITMAP_BANK_COUNT")
    return int(banks)


def bitmap_domain(graph, *, position_orbits=False):
    from .permutation_coordinates import multiset_domain, position_components

    start = graph.start
    components = (position_components(len(start), graph.action["generators"])
                  if position_orbits else (range(len(start)),))
    domain = 1
    for component in components:
        domain *= multiset_domain(Counter(start[index] for index in component).values())
        if domain >= 1 << 64:
            return None
    return domain


def _hash_frontier_exceeds_budget(graph, bound, total_budget):
    if bound is None:
        return False
    if bound["kind"] == "CERTIFIED_INDEPENDENT_SWAPS":
        # History needs three equal rolling banks or an append-only orbit.
        # Even a byte codec and sorted runs need at least this much memory.
        rows = min(3 * bound["maximum_frontier"], bound["order"])
        return rows * (graph.state_elements + 12) > total_budget
    return bound["maximum_live_states"] * (20 + graph.state_elements) > total_budget


def bitmap_bytes_by_rank(domain, ranks):
    rows, tail = divmod(domain, ranks)
    return [8 * max(1, (rows + (rank < tail) + 63) // 64) for rank in range(ranks)]


def _dense_rank_budgets(inventory):
    return [max(0, row["free_bytes"] - row.get("additional_reserve_bytes", 0)) for row in inventory]


def weighted_reduces_weak_rank_planes(plan, inventory):
    """Compare rounded plane sizes using the cuts returned by native graph-plan."""
    ends = plan.get("weighted_dense_owner_ends")
    if not isinstance(ends, list) or len(ends) != len(inventory) or len(ends) < 2:
        return False
    starts = [0, *ends[:-1]]
    if any(type(end) is not int for end in ends) or any(end <= start for start, end in zip(starts, ends)):
        return False
    budgets = _dense_rank_budgets(inventory)
    weakest = min(budgets)
    smallest_even_plane = min(bitmap_bytes_by_rank(ends[-1], len(ends)))
    return all(8 * ((end - start + 63) // 64) < smallest_even_plane
               for start, end, budget in zip(starts, ends, budgets) if budget == weakest)


def _bitmap_fits(bitmap_bytes, budgets):
    # The seed owner can be moved to physical rank 0, so check the weakest GPU
    # against the largest logical allocation.
    return max(bitmap_bytes) <= min(budgets) // 4


def explicit_frontier_environment(env):
    infrastructure = {
        "MGBFS_GENERIC_SESSION_LOG_ROOT", "MGBFS_SEGMENT_PACKET_BIND_ADDR",
        # A global memory allowance applies to every admitted candidate.
        "MGBFS_GENERIC_VRAM_RESERVE_BYTES",
        "MGBFS_SEGMENT_LAYER_STATS", "MGBFS_SEGMENT_LAYER_STATS_MIN_DEPTH",
        "MGBFS_SEGMENT_LAYER_STATS_MAX_DEPTH",
    }
    return any(key.startswith(("MGBFS_BITMAP_", "MGBFS_SEGMENT_", "MGBFS_GENERIC_", "MGBFS_EXPERIMENTAL_"))
               or key in ("MGBFS_MEMORY_PRESET", LOCAL_DIRECT_RANK_ENV, DENSE_COLOR_BITS_ENV,
                          "MGBFS_DENSE_XOR_PULL_GROUPED")
               for key in env if key not in infrastructure) or any(
                   env.get(key) not in (None, "0")
                   for key in (DENSE_AFFINE_LAYOUT_ENV, DENSE_AFFINE_BINARY_ENV, DENSE_AFFINE_SPARSE_ENV)) or (
                       env.get(DENSE_AFFINE_PROGRAM_ENV) not in (None, "auto"))


def _explicit_dense_coordinate_action(env):
    """Existing native action overrides competing with affine Dense or HASH."""
    return (any(env.get(key) == "1" for key in (
        DENSE_CYCLIC_PHASE_ENV, DENSE_PRIME_PHASE_ENV, "MGBFS_DENSE_ADJACENT_RANK"))
        or env.get("MGBFS_DENSE_XOR_PULL") not in (None, "0"))


def mixed_interval_generation_version(ranks):
    """Recognize a generation receipt for this world, including legacy V1."""
    if not isinstance(ranks, list) or not 2 <= len(ranks) <= 128:
        return None
    expected = 1 if len(ranks) == 2 else 2
    for rank in ranks:
        if not isinstance(rank, dict) or rank.get("generation_parent_format") != "dense-local-rank-u64":
            return None
        version = rank.get("bitmap_mixed_interval_generation_version", 1)
        if type(version) is not int or version != expected:
            return None
    return expected


def dense_grouped_prefix_bytes(tile_count):
    # A u16 offset per tile and a u64 prefix per group of 128 tiles.
    return 2 * tile_count + 8 * ((tile_count + 127) // 128 + 1)


def _grouped_dense_prefix_candidate(domain, budgets, capabilities):
    if capabilities.get("bitmap_dense_grouped_prefix_v1") is not True:
        return False
    if not budgets or domain <= 0:
        return False
    # Balance by quotient/remainder. The native seed swap can permute
    # owners. Sorted matching is an optimistic feasibility test over ALL
    # permutations, not a promise that the actual placement will fit.
    rows, tail = divmod(domain, len(budgets))
    required = []
    savings = 0
    for rank in range(len(budgets)):
        count = rows + (rank < tail)
        tiles = (count + 511) // 512
        if tiles > (1 << 31) - 1:
            return False  # The native flat scan requires a signed tile count.
        planes = 3 * 8 * max(1, (count + 63) // 64)
        flat = 8 * (tiles + 1)
        grouped = dense_grouped_prefix_bytes(tiles)
        required.append(planes + max(flat, grouped))
        savings += flat - grouped
    # Positive storage savings qualify a proposal, never a timing win.
    # Live preflight handles scratch, routes and the actual owner order.
    return savings > 0 and all(need <= free for need, free in zip(sorted(required), sorted(budgets)))


def _native_xor_orbit(graph, capabilities):
    orbit = graph.xor_orbit()
    if (orbit is not None and capabilities.get("bitmap_dense_xor_constant_orbits_v1") is not True
            and any(component.radix == 1 and len(component.positions) > 1
                    for component in orbit.coordinates.components)):
        return None
    return orbit


def _native_xor_state_supported(graph, capabilities):
    return ((graph.state_elements <= 24 or capabilities.get("bitmap_dense_xor_wide_states_v1") is True)
            and (permutation_state_bytes(graph) == 1 or capabilities.get(BITMAP_XOR_I64_ABI) is True))


def automatic_dense(graph, capabilities, env, options, load_inventory, *, compact_allowed=False,
                    certified_only=False, save_all_states=False, diagnostics=None, rank_nodes=None):
    """Screen mandatory storage for ranked Dense before native admission."""
    def reject(reason, **details):
        if diagnostics is not None:
            diagnostics.update(status="EXCLUDED", reason=reason, **details)
        return None, None

    if env.get(DENSE_AFFINE_ENV) not in (None, "0"):
        return reject("EXPLICIT_AFFINE_COORDINATES")
    if env.get(DENSE_PRIME_PHASE_ENV) == "1":
        return reject("EXPLICIT_PRIME_PHASE_COORDINATES")
    if env.get(DENSE_CYCLIC_PHASE_ENV) == "1":
        return reject("EXPLICIT_CYCLIC_PHASE_COORDINATES")
    if options or explicit_frontier_environment(env):
        return reject("EXPLICIT_CONFIGURATION")
    if (capabilities.get("permutation_bitmap_v1") is not True
            or capabilities.get("bitmap_dense_frontier_v1") is not True):
        return reject("NATIVE_ABI_UNAVAILABLE")
    if graph.action["kind"] == "matrix":
        from .permutation_coordinates import binary_matrix_rank_domain

        if (certified_only or capabilities.get(BITMAP_BINARY_MATRIX_ABI) is not True
                or capabilities.get("permutation_bitmap_position_orbits_v1") is not True
                or env.get("MGBFS_DENSE_PRODUCT_RANK", "auto") not in ("auto", "1")
                or env.get("MGBFS_DENSE_ADJACENT_RANK") == "1"
                or env.get("MGBFS_DENSE_XOR_SPAN") == "0"
                or env.get("MGBFS_DENSE_XOR_PULL") not in (None, "0")):
            return reject("BINARY_MATRIX_RANK_UNAVAILABLE")
        if graph.state_elements > 64 and capabilities.get(BITMAP_BINARY_MATRIX_WIDE_ABI) is not True:
            return reject("BINARY_MATRIX_WIDE_RANK_UNAVAILABLE")
        domain = binary_matrix_rank_domain(graph)
        if domain is None:
            return reject("NO_BINARY_MATRIX_AFFINE_CERTIFICATE")
        inventory = load_inventory()
        if not inventory:
            return reject("LIVE_INVENTORY_UNAVAILABLE")
        budgets = _dense_rank_budgets(inventory)
        local = len(budgets) == 1
        if local:
            if not _local_rank_options_compatible(capabilities, env, save_all_states):
                return reject("BINARY_MATRIX_LOCAL_RANK_UNAVAILABLE")
        elif (not compact_allowed or capabilities.get("segmented_packet_transport_v1") is not True
              or save_all_states and capabilities.get("bitmap_dense_product_archive_v1") is not True):
            return reject("BINARY_MATRIX_COMPACT_RANK_UNAVAILABLE")
        reason = "CERTIFIED_BINARY_MATRIX_RANK"
        options = {"bitmap_frontier": "dense", "bitmap_pack4": False, "bitmap_owner_layout": "cyclic"}
        if not local:
            options["transport"] = "compact"
        workers = WorkerPlan(direct_rank="1", local_direct_rank="1" if local else None)
        candidate = TraversalMemory("permutation_bitmap", "atomic", reason, options, workers)
        world = len(budgets)
        planes = [3 * size for size in bitmap_bytes_by_rank(domain, world)]
        whole, extra = divmod(domain, world)
        archive_bytes = ([(item or {}).get("scratch_bytes", 0) for item in dense_archive_layout(
            graph.state_elements, [whole + (rank < extra) for rank in range(world)],
        )] if save_all_states else [0] * world)
        required_planes = [size + output for size, output in zip(planes, archive_bytes)]
        # The binary affine codec encodes the start as zero, so its cyclic
        # owners are already in physical rank order.
        if any(budget < required for budget, required in zip(budgets, required_planes)):
            if _dense_color_archive_allowed(capabilities, world, save_all_states):
                product = RankedDenseArm(candidate, domain)
                color = _dense_color_arms(
                    graph, candidate, domain, product, capabilities, env, world, save_all_states=save_all_states,
                ).get(DENSE_COLOR_ARM)
                if color is not None:
                    whole, extra = divmod(domain, world)
                    owner_rows = [whole + (rank < extra) for rank in range(world)]
                    storage = _dense_color_storage_floor(owner_rows, budgets, capabilities,
                                                         archive_bytes=archive_bytes)
                    if storage is not None:
                        arena, floor, prefix = storage
                        if diagnostics is not None:
                            diagnostics.update(status="CANDIDATE", reason="DENSE_COLOR_ONLY_CAPACITY", rank_domain=domain,
                                               color_arena_bytes_by_rank=arena, minimum_storage_bytes_by_rank=floor,
                                               color_prefix=prefix, native_admission_required=True)
                        workers = replace(color.memory.workers, dense_prefix=prefix)
                        return replace(color.memory, workers=workers, reason="DENSE_COLOR_ONLY_CAPACITY"), (domain, False)
            return reject("DENSE_PLANES_EXCEED_RANK_VRAM", rank_domain=domain,
                          plane_bytes_by_rank=planes, available_bytes_by_rank=budgets)
        if diagnostics is not None:
            diagnostics.update(status="CANDIDATE", reason=reason, rank_domain=domain,
                               plane_bytes_by_rank=planes, native_admission_required=True)
        return candidate, (domain, False)
    if graph.action["kind"] != "permutation" or not 2 <= graph.state_elements <= 64:
        return reject("RANK_CODEC_UNAVAILABLE")
    position_orbits = capabilities.get("permutation_bitmap_position_orbits_v1") is True
    domain = bitmap_domain(graph, position_orbits=position_orbits)
    if domain is None:
        return reject("RANK_DOMAIN_UNAVAILABLE")
    from .workload_geometry import transposition_geometry

    geometry = transposition_geometry(graph)
    if certified_only and (geometry is None or geometry["rank_domain"] != domain):
        return reject("NO_CERTIFIED_DENSE_WORKLOAD")
    inventory = load_inventory()
    if not inventory:
        return reject("LIVE_INVENTORY_UNAVAILABLE")
    budgets = _dense_rank_budgets(inventory)
    bitmap = bitmap_bytes_by_rank(domain, len(budgets))
    ambient_domain = domain
    # Keep the ordinary candidate and its A/B geometry when it can pass
    # the plane screen. A capacity-only candidate must pin the cyclic layout
    # that the native compressed route actually supports.
    local_direct = len(budgets) == 1 and _local_rank_options_compatible(capabilities, env, save_all_states)
    remote_direct = (compact_allowed and len(budgets) > 1
                     and capabilities.get("segmented_packet_transport_v1") is True
                     and (not save_all_states or capabilities.get("bitmap_dense_product_archive_v1") is True))
    archive_minimum = ((dense_archive_layout(graph.state_elements, [domain // len(budgets)])[0] or {}).get("scratch_bytes", 0)
                       if save_all_states else 0)
    if (min(budgets) < 3 * min(bitmap) + archive_minimum and not certified_only and (local_direct or remote_direct)
            and position_orbits
            and capabilities.get("bitmap_dense_xor_span_v1") is True
            and capabilities.get("bitmap_dense_product_rank_v1") is True
            and env.get("MGBFS_DENSE_PRODUCT_RANK", "auto") in ("auto", "1")
            and env.get("MGBFS_DENSE_ADJACENT_RANK", "auto") != "1"
            and env.get("MGBFS_DENSE_XOR_SPAN") != "0"
            and _native_xor_state_supported(graph, capabilities)):
        orbit = _native_xor_orbit(graph, capabilities)
        if orbit is not None and orbit.domain < domain:
            compressed = bitmap_bytes_by_rank(orbit.domain, len(budgets))
            export = ((dense_archive_layout(
                graph.state_elements, [(orbit.domain + len(budgets) - 1) // len(budgets)],
            )[0] or {}).get("scratch_bytes", 0) if save_all_states else 0)
            if 3 * max(compressed) + export <= min(budgets):
                domain, bitmap = orbit.domain, compressed
    xor_span = domain != ambient_domain
    packed = (_pack4_supported(graph, capabilities) and graph.state_elements <= 16
              and sorted(set(graph.start)) == list(range(len(set(graph.start)))))
    launch_options = {"bitmap_frontier": "dense", "bitmap_pack4": packed}
    if xor_span:
        launch_options["bitmap_owner_layout"] = "cyclic"
        if remote_direct:
            launch_options["transport"] = "compact"
    elif (compact_allowed and len(budgets) > 1 and packed
            and capabilities.get("bitmap_dense_rank_interval_v1") is True
            and capabilities.get("segmented_packet_transport_v1") is True):
        launch_options["transport"] = "compact"
    # Even the smallest logical owner needs this much. Check compressed XOR
    # above first so a fitting ordinary three-plane recipe keeps its priority.
    archive_minimum = ((dense_archive_layout(graph.state_elements, [domain // len(budgets)])[0] or {}).get("scratch_bytes", 0)
                       if save_all_states else 0)
    if min(budgets) < 3 * min(bitmap) + archive_minimum:
        if (not certified_only and _dense_color_archive_allowed(capabilities, len(budgets), save_all_states)
                and (remote_direct or local_direct)):
            base = TraversalMemory("permutation_bitmap", "atomic", "DENSE_COLOR_ONLY_CAPACITY", launch_options)
            colors = _dense_color_capacity(graph, base, domain, capabilities, env, budgets,
                                           rank_nodes=rank_nodes, save_all_states=save_all_states)
            if colors is not None:
                arm, arena_bytes, storage_floor = colors
                if diagnostics is not None:
                    diagnostics.update(status="CANDIDATE", reason=base.reason, rank_domain=arm.domain,
                                       ambient_domain=ambient_domain, color_arena_bytes_by_rank=arena_bytes,
                                       minimum_storage_bytes_by_rank=storage_floor,
                                       color_prefix=arm.memory.workers.dense_prefix, native_admission_required=True)
                return arm.memory, (arm.domain, False)
        if not certified_only and not save_all_states and remote_direct:
            weighted = _weighted_dense_candidate(graph, domain, budgets, capabilities, env)
            if weighted is not None:
                if diagnostics is not None:
                    diagnostics.update(status="CANDIDATE", reason=weighted.reason, rank_domain=domain,
                                       available_bytes_by_rank=budgets, native_admission_required=True)
                return weighted, (domain, False)
        return reject("DENSE_PLANES_EXCEED_RANK_VRAM", rank_domain=domain,
                      minimum_plane_bytes=3 * min(bitmap), available_bytes_by_rank=budgets)
    certified = False
    if geometry is not None and geometry["rank_domain"] == domain:
        row_bytes = bitmap_frontier_row_bytes(
            graph.state_elements, permutation_state_bytes(graph), packed)
        # A provably reached layer alone would occupy at least as much
        # payload as all three Dense planes. This favors dense storage even
        # before queue scratch and the hash-table index are accounted for.
        certified = geometry["minimum_peak_frontier"] * row_bytes >= 3 * sum(bitmap)
    if certified_only and not certified:
        return reject("NO_CERTIFIED_DENSE_WORKLOAD")
    reason = "CERTIFIED_DENSE_LAYER" if certified else "MEASURED_DENSE_PREFIX"
    if xor_span:
        reason = "CERTIFIED_XOR_SPAN_STORAGE"
    if diagnostics is not None:
        diagnostics.update(status="CANDIDATE", reason=reason, rank_domain=domain, ambient_domain=ambient_domain,
                           plane_bytes_by_rank=[3 * size for size in bitmap])
    workers = WorkerPlan(
        direct_rank="1" if xor_span else None,
        local_direct_rank="1" if xor_span and local_direct else None,
        dense_prefix="auto" if not xor_span and _grouped_dense_prefix_candidate(
            domain, budgets, capabilities,
        ) else None,
    )
    return TraversalMemory("permutation_bitmap", "atomic", reason, launch_options, workers), (domain, certified)


class _CoordinateAnalysisExpired(TimeoutError):
    """Stop analysis before publishing a partial phase certificate."""


def _coordinate_analysis_check(deadline, reason):
    if deadline is None:
        return None

    def check():
        if monotonic() >= deadline:
            raise _CoordinateAnalysisExpired(reason)

    return check


def automatic_cyclic_phase(graph, preset, capabilities, env, options, load_inventory, *,
                           compact_allowed=False, save_all_states=False, diagnostics=None, deadline=None,
                           rank_nodes=None):
    """Compile a closed phase/multiset product independently of ambient Dense.

    The certificate preserves each component under every original action. It
    does not assert that coupled generators reach the entire product. Native
    admission still accounts for transport, scratch and the actual row codec.
    """
    def reject(reason, *, status="EXCLUDED", **details):
        if diagnostics is not None:
            diagnostics.update(status=status, reason=reason, **details)
        return None

    if (options or explicit_frontier_environment(env)
            or env.get(DENSE_CYCLIC_PHASE_ENV) not in (None, "auto", "1")
            or env.get(DENSE_PRIME_PHASE_ENV) == "1"
            or env.get(DENSE_AFFINE_ENV) not in (None, "0")
            or env.get("MGBFS_DENSE_ADJACENT_RANK") == "1"
            or env.get("MGBFS_DENSE_XOR_PULL") not in (None, "0")):
        return reject("EXPLICIT_CONFIGURATION")
    if (graph.action["kind"] != "permutation" or not 2 <= graph.state_elements <= 64
            or graph.state_elements * graph.generator_count > 262_144):
        return reject("CYCLIC_PHASE_ACTION_UNSUPPORTED")
    if not all(capabilities.get(feature) is True for feature in (
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1",
        "permutation_bitmap_position_orbits_v1", BITMAP_CYCLIC_PHASE_ABI,
    )):
        return reject("CYCLIC_PHASE_NATIVE_ABI_UNAVAILABLE")

    from .permutation_coordinates import PermutationCoordinates

    check = _coordinate_analysis_check(deadline, "CYCLIC_PHASE_COMPILE_DEADLINE")
    try:
        if check is not None:
            check()
        coordinates = PermutationCoordinates.compile(graph, cyclic_phases=True, check=check)
        if check is not None:
            check()
    except _CoordinateAnalysisExpired as error:
        return reject(str(error), status="ANALYSIS_UNVERIFIED")
    if not coordinates.has_cyclic_phases or not 1 < coordinates.domain < 1 << 64:
        return reject("NO_SMALLER_CYCLIC_PHASE_DOMAIN")
    ranks = load_inventory()
    world = len(ranks)
    if not 1 <= world <= min(128, coordinates.domain):
        return reject("CYCLIC_PHASE_RANK_COUNT_UNSUPPORTED")
    local = world == 1
    if not local and (not compact_allowed or capabilities.get("segmented_packet_transport_v1") is not True):
        return reject("CYCLIC_PHASE_COMPACT_TRANSPORT_UNAVAILABLE")
    archive_abi = LOCAL_DIRECT_ARCHIVE_ABI if local else "bitmap_dense_product_archive_v1"
    if save_all_states and capabilities.get(archive_abi) is not True:
        return reject("CYCLIC_PHASE_STATE_ARCHIVE_UNAVAILABLE")
    direct = (
        capabilities.get("bitmap_dense_product_rank_v1") is True
        and capabilities.get("bitmap_dense_mixed_rank_v1") is True
        and (not mixed_rank_requires_wide_abi(graph) or capabilities.get(BITMAP_MIXED_WIDE_ABI) is True)
        and env.get("MGBFS_DENSE_PRODUCT_RANK", "auto") in ("auto", "1")
        and coordinates.rank_transition_words() is not None
    )
    if local and (not direct or capabilities.get(LOCAL_DIRECT_RANK_ABI) is not True):
        return reject("CYCLIC_PHASE_LOCAL_DIRECT_UNAVAILABLE")
    if env.get("MGBFS_DENSE_PRODUCT_RANK") == "1" and not direct:
        return reject("EXPLICIT_CYCLIC_PHASE_DIRECT_UNAVAILABLE")
    if diagnostics is not None:
        diagnostics["reachability"] = "CLOSED_PRODUCT_NOT_FULL_ORBIT_CERTIFICATE"
    return _coordinate_dense_catalog(
        graph, preset, CYCLIC_PHASE_COORDINATES, coordinates, capabilities, env, ranks,
        direct=direct, save_all_states=save_all_states, diagnostics=diagnostics,
        rank_nodes=rank_nodes, check=check,
        storage_refusal="CYCLIC_PHASE_PLANES_EXCEED_RANK_VRAM",
    )


def _prime_phase_transition_words(coordinates, limit=8192):
    """The exact bound of native PrimePhaseSpan::transition_program, including original labels."""
    words = len(coordinates.move_deltas) + 1
    tables = set()
    for vector in coordinates.move_deltas:
        for delta in vector:
            if delta:
                words += 3
                if delta not in tables:
                    tables.add(delta)
                    words += coordinates.prime
        if words > limit:
            return None
    return words if words <= limit else None


def automatic_prime_phase(graph, preset, capabilities, env, options, load_inventory, *,
                          compact_allowed=False, save_all_states=False, diagnostics=None, deadline=None):
    """Offer the certified reachable prime-field translation span through the common catalog."""
    def reject(reason, *, status="EXCLUDED", **details):
        if diagnostics is not None:
            diagnostics.update(status=status, reason=reason, **details)
        return None

    if (options or explicit_frontier_environment(env)
            or env.get(DENSE_PRIME_PHASE_ENV) not in (None, "auto", "1")
            or env.get(DENSE_CYCLIC_PHASE_ENV) == "1"
            or env.get(DENSE_AFFINE_ENV) not in (None, "0")
            or env.get("MGBFS_DENSE_ADJACENT_RANK") == "1"
            or env.get("MGBFS_DENSE_XOR_PULL") not in (None, "0")):
        return reject("EXPLICIT_CONFIGURATION")
    if not all(capabilities.get(feature) is True for feature in (
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1",
        "permutation_bitmap_position_orbits_v1", BITMAP_CYCLIC_PHASE_ABI, BITMAP_PRIME_PHASE_ABI,
    )):
        return reject("PRIME_PHASE_NATIVE_ABI_UNAVAILABLE")
    from .permutation_coordinates import PrimePhaseCoordinates

    check = _coordinate_analysis_check(deadline, "PRIME_PHASE_COMPILE_DEADLINE")
    try:
        if check is not None:
            check()
        coordinates = PrimePhaseCoordinates.compile(graph, check=check)
        if check is not None:
            check()
    except _CoordinateAnalysisExpired as error:
        return reject(str(error), status="ANALYSIS_UNVERIFIED")
    if coordinates is None or not 1 < coordinates.domain < 1 << 64:
        return reject("NO_PRIME_PHASE_TRANSLATION_CERTIFICATE")
    ranks = load_inventory()
    world = len(ranks)
    if not 1 <= world <= min(128, coordinates.domain):
        return reject("PRIME_PHASE_RANK_COUNT_UNSUPPORTED")
    local = world == 1
    if not local and (not compact_allowed or capabilities.get("segmented_packet_transport_v1") is not True):
        return reject("PRIME_PHASE_COMPACT_TRANSPORT_UNAVAILABLE")
    archive_abi = LOCAL_DIRECT_ARCHIVE_ABI if local else "bitmap_dense_product_archive_v1"
    if save_all_states and capabilities.get(archive_abi) is not True:
        return reject("PRIME_PHASE_STATE_ARCHIVE_UNAVAILABLE")
    direct = (
        capabilities.get("bitmap_dense_product_rank_v1") is True
        and capabilities.get("bitmap_dense_mixed_rank_v1") is True
        and (not mixed_rank_requires_wide_abi(graph) or capabilities.get(BITMAP_MIXED_WIDE_ABI) is True)
        and env.get("MGBFS_DENSE_PRODUCT_RANK", "auto") in ("auto", "1")
        and _prime_phase_transition_words(coordinates) is not None
    )
    if local and (not direct or capabilities.get(LOCAL_DIRECT_RANK_ABI) is not True):
        return reject("PRIME_PHASE_LOCAL_DIRECT_UNAVAILABLE")
    if env.get("MGBFS_DENSE_PRODUCT_RANK") == "1" and not direct:
        return reject("EXPLICIT_PRIME_PHASE_DIRECT_UNAVAILABLE")
    certificate = {
        "prime": coordinates.prime, "rank": len(coordinates.basis),
        "component_indices": list(coordinates.component_indices),
        "pivot_columns": list(coordinates.pivot_columns),
        "basis": [list(row) for row in coordinates.basis],
        "move_deltas": [list(row) for row in coordinates.move_deltas],
        "domain": coordinates.domain, "full_reachable_orbit_certified": True,
    }
    if diagnostics is not None:
        diagnostics.update(reachability="FULL_PRIME_TRANSLATION_ORBIT_CERTIFICATE",
                           ambient_phase_domain=coordinates.coordinates.domain)
    return _coordinate_dense_catalog(
        graph, preset, PRIME_PHASE_COORDINATES, coordinates, capabilities, env, ranks,
        direct=direct, save_all_states=save_all_states, diagnostics=diagnostics,
        storage_refusal="PRIME_PHASE_PLANES_EXCEED_RANK_VRAM", certificate=certificate,
    )


def _affine_tagged_words(width, labels):
    # [tag, p, rank, labels] then one bias vector and one full matrix per label.
    return 4 + labels * (width + width * width)


def affine_tagged_program_bytes(certificate):
    """The common shape is certified for canonical and transformed coordinates."""
    return 8 * _affine_tagged_words(len(certificate["basis"]), len(certificate["move_linear"]))


def _affine_binary_description(certificate, *, force_delta):
    """Exact wire size before testing the decoder's physical limit."""
    if (not isinstance(certificate, dict) or type(certificate.get("prime")) is not int
            or certificate["prime"] != 2):
        return None
    maps, deltas = certificate.get("move_linear"), certificate.get("move_deltas")
    basis = certificate.get("basis")
    if not isinstance(basis, (tuple, list)) or not 1 <= len(basis) <= 63:
        return None
    width = len(basis)
    if (not isinstance(maps, (tuple, list)) or not maps or not isinstance(deltas, (tuple, list))
            or len(maps) != len(deltas)):
        return None
    changed = []
    for matrix, delta in zip(maps, deltas):
        if (not isinstance(matrix, (tuple, list)) or not isinstance(delta, (tuple, list))
                or len(matrix) != width or len(delta) != width
                or any(type(value) is not int or value not in (0, 1) for value in delta)
                or any(not isinstance(row, (tuple, list)) or len(row) != width
                       or any(type(value) is not int or value not in (0, 1) for value in row)
                       for row in matrix)):
            return None
        changed.append(sum(any(value != int(i == j) for j, value in enumerate(row))
                           for i, row in enumerate(matrix)))
    count = len(maps)
    if not force_delta and not any(changed):
        mode, words, mixed = "xor-masks-v1", count, False
    else:
        sparse, tagged = 4 + 3 * count + 2 * sum(changed), _affine_tagged_words(width, count)
        mode, words, mixed = (("tagged-affine-v1", tagged, True) if not force_delta and tagged <= sparse else
                              ("binary-delta-rows-v1", sparse, True))
    return dict(schema=1, mode=mode, prime=2, rank_bits=width, original_generators=count,
                program_words=words, program_bytes=8 * words, changed_rows=changed, mixed_rank_action=mixed,
                labels="original-order-including-zero-and-duplicates",
                source_semantics="all-rows-read-original-rank", measured_speed_status="UNVERIFIED")


def _affine_sparse_description(certificate, *, force_delta):
    """Count sparse biases and coefficients in every field, including GF(2)."""
    if not isinstance(certificate, dict):
        return None
    prime = certificate.get("prime")
    basis, maps, deltas = (certificate.get(key) for key in ("basis", "move_linear", "move_deltas"))
    if (type(prime) is not int or not 2 <= prime < 1 << 31
            or not isinstance(basis, (tuple, list)) or not 1 <= len(basis) <= 63
            or not isinstance(maps, (tuple, list)) or not maps
            or not isinstance(deltas, (tuple, list)) or len(maps) != len(deltas)):
        return None
    width = len(basis)
    if prime ** width >= 1 << 64:
        return None
    changed, biases, coefficients = [], [], []
    for matrix, delta in zip(maps, deltas):
        if (not isinstance(matrix, (tuple, list)) or len(matrix) != width
                or not isinstance(delta, (tuple, list)) or len(delta) != width
                or any(type(value) is not int or not 0 <= value < prime for value in delta)
                or any(not isinstance(row, (tuple, list)) or len(row) != width
                       or any(type(value) is not int or not 0 <= value < prime for value in row)
                       for row in matrix)):
            return None
        row_counts = [sum(value != int(i == j) for j, value in enumerate(row))
                      for i, row in enumerate(matrix)]
        changed.append(sum(bool(count) for count in row_counts))
        coefficients.append(sum(row_counts))
        biases.append(sum(value != 0 for value in delta))
    count = len(maps)
    sparse = 5 + count + sum(2 + 2 * (bias + rows + terms)
                             for bias, rows, terms in zip(biases, changed, coefficients))
    tagged = _affine_tagged_words(width, count)
    mode, words = (("tagged-affine-v1", tagged) if not force_delta and tagged <= sparse else
                   ("prime-delta-rows-v1", sparse))
    return dict(schema=1, mode=mode, prime=prime, rank_digits=width, original_generators=count,
                program_words=words, program_bytes=8 * words, changed_rows=changed,
                nonzero_biases=biases, nonzero_coefficients=coefficients, mixed_rank_action=True,
                labels="original-order-including-zero-and-duplicates",
                source_semantics="all-rows-read-original-rank", measured_speed_status="UNVERIFIED")


def _bounded_affine_program(description, limit):
    if description is None or description["program_words"] > min(limit, AFFINE_PROGRAM_WORDS):
        return None
    return description


def affine_binary_program(certificate, limit=AFFINE_PROGRAM_WORDS, *, require_delta=False):
    """Predict the actual legacy or explicitly required GF(2) encoding."""
    return _bounded_affine_program(_affine_binary_description(certificate, force_delta=require_delta), limit)


def affine_sparse_program(certificate, limit=AFFINE_PROGRAM_WORDS, *, require_delta=False):
    """Predict the actual legacy or explicitly required GF(p) encoding."""
    return _bounded_affine_program(_affine_sparse_description(certificate, force_delta=require_delta), limit)


def _coordinate_generation_description(operator, certificate):
    decoder = _AFFINE_DELTA_DECODERS.get(operator, operator)
    if decoder == AFFINE_BINARY_GENERATION:
        return _affine_binary_description(certificate, force_delta=operator != decoder)
    if decoder == AFFINE_SPARSE_GENERATION:
        return _affine_sparse_description(certificate, force_delta=operator != decoder)
    return None


def coordinate_generation_program(operator, certificate):
    """Replay the requested operator, including the native bounds and fallback policy."""
    return _bounded_affine_program(_coordinate_generation_description(operator, certificate), AFFINE_PROGRAM_WORDS)



def affine_binary_pull_groups(certificate, world):
    """The native source program's exact tuple, never a measured traffic saving."""
    program = affine_binary_program(certificate)
    if (program is None or program["mode"] != "xor-masks-v1" or type(world) is not int
            or not 1 <= world <= 128 or world & (world - 1)):
        return None
    masks = [sum(value << bit for bit, value in enumerate(row)) for row in certificate["move_deltas"]]
    if 6 * len(masks) + 1 > 128 * 1024:
        return None
    groups = len({(mask & (world - 1), (mask // world) >> 11) for mask in masks})
    if groups == len(masks):
        return None
    # load_xor appends the full compiled program after the original G masks.
    return groups, len(masks), 8 * (2 * len(masks) + 1 + 4 * groups)

def _affine_decoder_available(operator, capabilities, env):
    other = DENSE_AFFINE_SPARSE_ENV if operator.environment == DENSE_AFFINE_BINARY_ENV else DENSE_AFFINE_BINARY_ENV
    return (env.get(operator.environment) != "0" and env.get(other) != "1"
            and env.get("MGBFS_DENSE_PRODUCT_RANK", "auto") in ("auto", "1")
            and all(capabilities.get(cap) is True for cap in (
                operator.capability, "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1",
                BITMAP_MIXED_WIDE_ABI)))


def _affine_generation_catalog(codec, certificate, capabilities, env):
    """Keep each distinct wire program once with a stable identity across Q.

    Old decoders choose the shorter encoding. For new workers use the explicit
    delta key on both sides of a basis change, even if one side would also
    choose delta by default. A tagged fallback executes the direct control.
    """
    programs, excluded = {}, {}
    explicit = capabilities.get(BITMAP_AFFINE_DELTA_ABI) is True
    for op in codec.generation_operators:
        force = op in _AFFINE_DELTA_DECODERS
        if not _affine_decoder_available(op, capabilities, env):
            reason = "BINARY_GENERATION_UNAVAILABLE" if op.environment == DENSE_AFFINE_BINARY_ENV else (
                "SPARSE_GENERATION_UNAVAILABLE")
        elif force and not explicit:
            reason = "BITMAP_AFFINE_DELTA_NATIVE_ABI_MISSING"
        else:
            proposal = _coordinate_generation_description(op, certificate)
            if proposal is None:
                reason = "AFFINE_GENERATION_SHAPE_UNSUPPORTED"
            elif proposal["program_words"] > AFFINE_PROGRAM_WORDS:
                excluded[op] = dict(status="EXCLUDED", reason="AFFINE_GENERATION_PROGRAM_LIMIT",
                                    program_words=proposal["program_words"], maximum_words=AFFINE_PROGRAM_WORDS)
                continue
            elif proposal["mode"] == "tagged-affine-v1":
                reason = "DUPLICATE_TAGGED_GENERATION"
            elif not force and explicit and proposal["mode"] != "xor-masks-v1":
                reason = "DUPLICATE_EXPLICIT_DELTA_GENERATION"
            else:
                programs[op] = proposal
                continue
        excluded[op] = dict(status="EXCLUDED", reason=reason)
    return programs, excluded


def affine_program_barrier(operator, canonical, installed):
    """Prove that this decoder cannot emit an equivalent program before Q.

    A deadline, an unmeasured control or an inventory estimate proves nothing
    here. Recompute the actual native choice including its auto tie break.
    """
    if not installed or installed.get("mode") not in ("binary-delta-rows-v1", "prime-delta-rows-v1"):
        return None
    before = _coordinate_generation_description(operator, canonical)
    if before is None:
        return None
    if before["program_words"] > AFFINE_PROGRAM_WORDS:
        reason = "AFFINE_GENERATION_PROGRAM_LIMIT"
    elif operator not in _AFFINE_DELTA_DECODERS and before["mode"] == "tagged-affine-v1":
        # Older auto decoders can only emit tagged for this original action.
        # Workers with explicit mode support use the separate delta key.
        reason = "AFFINE_AUTO_DECODER_MODE_MISMATCH"
    else:
        return None
    return dict(reason=reason, operator=operator.key, canonical_mode=before["mode"],
                canonical_words=before["program_words"], maximum_words=AFFINE_PROGRAM_WORDS,
                installed_mode=installed["mode"], installed_words=installed["program_words"])


def _binary_coordinate_pull_available(certificate, domain, world, capabilities, env, archive):
    if (archive or "MGBFS_DENSE_XOR_PULL" in env
            or affine_binary_program(certificate).get("mode") != "xor-masks-v1"):
        return False
    if world == 1:
        return capabilities.get("bitmap_dense_local_direct_xor_pull_v1") is True
    if world & (world - 1) or capabilities.get("bitmap_dense_xor_pull_v1") is not True:
        return False
    slice_bytes = 8 * ((domain // world + 63) // 64)
    if slice_bytes * world <= MAX_DENSE_PULL_WORKSPACE_BYTES:
        return True
    # The exact reduced masks expose peer deltas without unranking a graph.
    deltas = {sum(value << bit for bit, value in enumerate(row)) & (world - 1)
              for row in certificate["move_deltas"]} - {0}
    exchange = env.get(DENSE_PULL_SPARSE_ENV, "auto")
    if exchange == "0" or capabilities.get("bitmap_dense_xor_sparse_pull_v1") is not True:
        return False
    slices = len(deltas) if exchange == "1" or len(deltas) <= world // 2 else world
    return slice_bytes * slices <= MAX_DENSE_PULL_WORKSPACE_BYTES


def _affine_transition_words(coordinates, limit=AFFINE_PROGRAM_WORDS):
    """The native tagged Mz+c program retains every original label without lookup tables."""
    words = _affine_tagged_words(len(coordinates.basis), len(coordinates.move_linear))
    return words if words <= min(limit, AFFINE_PROGRAM_WORDS) else None


def _legacy_compile_limit(adapter, capabilities):
    """Identify the worker generation. A matrix flag does not upgrade Q or other adapters."""
    from .affine_coordinates import AFFINE_RESOURCE_ABI, LEGACY_AFFINE_WORK
    from .matrix_native_bridge import FLAG_V2

    if capabilities.get(AFFINE_RESOURCE_ABI) is True:
        return None
    if adapter in ("matrix", "matrix-structural") and capabilities.get(FLAG_V2) is True:
        return None
    return LEGACY_AFFINE_WORK


def _affine_resource_refusal(error, adapter, capabilities):
    if str(error) == "AFFINE_MAP_STORAGE_UNAVAILABLE":
        return dict(map_reference_bytes=error.required_bytes, available_host_bytes=error.available_bytes)
    if str(error) == "AFFINE_COMPILE_WORK_LIMIT":
        return dict(legacy_host_work_limit=_legacy_compile_limit(adapter, capabilities))
    return {}


def _compile_affine_semantics(graph, adapter, capabilities, env, deadline, cache=None):
    """One bounded proof per adapter/request, shared by Dense and packed HASH."""
    if cache is not None and adapter in cache:
        value = cache[adapter]
        if isinstance(value, ValueError):
            raise value
        return value
    from .affine_coordinates import (
        AffineBudgetExceeded, compile_cyclic_phase_coordinates, compile_matrix_coordinates,
        compile_permutation_coordinates,
    )
    from .affine_semantic_cache import active_scope
    scope=active_scope()
    key=scope.key(graph,adapter,capabilities) if scope is not None else None
    if deadline is not None and monotonic()>=deadline:
        raise AffineBudgetExceeded("AFFINE_COMPILE_DEADLINE")
    if key is not None and key in scope.values:
        result=scope.values[key]
        if result[1] is not None:
            # Binding/override must still hold in the current environment.
            result[1].native_environment(env)
        if cache is not None:
            cache[adapter]=result
        return result
    try:
        work = _legacy_compile_limit(adapter, capabilities)
        limits = dict(maximum_dimension=AFFINE_DENSE_PHYSICAL_ELEMENTS, maximum_work=work, deadline=deadline)
        bridge = None
        if adapter == "matrix-structural":
            from .matrix_native_bridge import compile_matrix_structural_bridge
            plain = (cache or {}).get("matrix")
            bridge = compile_matrix_structural_bridge(
                graph, capabilities, deadline=deadline, require_dense_domain=False,
                maximum_work=work,
                _canonical=plain[0] if isinstance(plain, tuple) else None)
            if bridge is not None:
                if bridge.graph_digest != graph.digest():
                    raise ValueError("MATRIX_STRUCTURAL_GRAPH_BINDING")
                bridge.native_environment(env)
            coordinates = None if bridge is None else bridge.coordinates
        elif adapter == "matrix":
            coordinates = compile_matrix_coordinates(graph, precompress=False, **limits)
        elif adapter == "matrix-quadratic":
            from .matrix_residue import compile_quadratic_projection

            coordinates = compile_quadratic_projection(
                graph, deadline=deadline, maximum_work=work,
                unit_steps=capabilities.get("bitmap_quadratic_unit_steps_v1") is True)
        elif adapter in ("matrix-residue", "matrix-residue-span"):
            from .matrix_residue import compile_matrix_residue

            coordinates = compile_matrix_residue(
                graph, deadline=deadline, maximum_work=work, span=adapter == "matrix-residue-span")
        elif adapter == "cyclic":
            coordinates = compile_cyclic_phase_coordinates(
                graph, implicit_order=capabilities.get("bitmap_affine_implicit_prime_order_v1") is True, **limits)
        else:
            coordinates = compile_permutation_coordinates(graph, **limits)
        result = coordinates, bridge
    except ValueError as error:
        if cache is not None:
            cache[adapter] = error
        raise
    if cache is not None:
        cache[adapter] = result
    # Only complete positive evidence survives the optional comparison.
    # A structural proof whose canonical control was stopped on resources
    # is valid locally but must not suppress a later complete control.
    if (key is not None and coordinates is not None
            and (bridge is None or bridge.canonical is not None)
            and (deadline is None or monotonic()<deadline)):
        scope.values[key]=result
    return result


def automatic_affine_coordinates(graph, preset, capabilities, env, options, load_inventory, *,
                                 adapter, compact_allowed=False, save_all_states=False,
                                 diagnostics=None, deadline=None, topology=None, semantic_cache=None):
    """Offer only the actual native physical affine adapter, preserving its hull semantics."""
    def reject(reason, *, status="EXCLUDED", **details):
        if diagnostics is not None:
            diagnostics.update(status=status, reason=reason, **details)
        return None

    codec = next((codec for codec in AFFINE_NATIVE_COORDINATES if codec.worker_value == adapter), None)
    if codec is None:
        return reject("AFFINE_ADAPTER_UNSUPPORTED")
    if (options or explicit_frontier_environment(env)
            or env.get(DENSE_AFFINE_ENV) not in (None, adapter)
            or _explicit_dense_coordinate_action(env)):
        return reject("EXPLICIT_CONFIGURATION")
    structural = codec is MATRIX_STRUCTURAL_COORDINATES
    residue = codec in RESIDUE_COORDINATES
    expected_kind = "matrix" if adapter == "matrix" or structural or residue else "permutation"
    if graph.action["kind"] != expected_kind:
        return reject("AFFINE_PHYSICAL_ACTION_UNSUPPORTED")
    if not 1 <= graph.state_elements <= AFFINE_DENSE_PHYSICAL_ELEMENTS:
        return reject("AFFINE_DENSE_PHYSICAL_WIDTH_LIMIT", source_state_elements=graph.state_elements,
                      supported_elements=AFFINE_DENSE_PHYSICAL_ELEMENTS)
    if not all(capabilities.get(feature) is True for feature in (
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1",
        "permutation_bitmap_position_orbits_v1", BITMAP_AFFINE_ABI, codec.capability,
    )):
        return reject("AFFINE_NATIVE_ABI_UNAVAILABLE")
    from .affine_coordinates import AffineBudgetExceeded
    try:
        coordinates, bridge = _compile_affine_semantics(
            graph, adapter, capabilities, env, deadline, semantic_cache)
    except AffineBudgetExceeded as error:
        return reject(str(error), status="ANALYSIS_UNVERIFIED",
                      **_affine_resource_refusal(error, adapter, capabilities))
    except ValueError as error:
        if not structural:
            raise
        return reject("MATRIX_STRUCTURAL_CERTIFICATE_REFUSED", detail=str(error))
    if (coordinates is None or not 1 < coordinates.domain < 1 << 64
            or not 1 <= len(coordinates.basis) <= 63):
        if codec is MATRIX_QUADRATIC:
            return reject("NO_CERTIFIED_QUADRATIC_PROJECTION")
        if codec is MATRIX_RESIDUE_SPAN:
            return reject("NO_SMALLER_CERTIFIED_FREE_SUBMODULE")
        return reject("NO_CLOSED_MODULAR_BOX" if residue else "NO_NATIVE_AFFINE_HULL_CERTIFICATE")
    ranks = load_inventory()
    world = len(ranks)
    if not 1 <= world <= min(128, coordinates.domain):
        return reject("AFFINE_RANK_COUNT_UNSUPPORTED")
    local = world == 1
    if not local and (not compact_allowed or capabilities.get("segmented_packet_transport_v1") is not True):
        return reject("AFFINE_COMPACT_TRANSPORT_UNAVAILABLE")
    archive_abi = LOCAL_DIRECT_ARCHIVE_ABI if local else "bitmap_dense_product_archive_v1"
    if save_all_states and capabilities.get(archive_abi) is not True:
        return reject("AFFINE_STATE_ARCHIVE_UNAVAILABLE")
    certificate = coordinates.certificate() if residue else {
        "prime": coordinates.prime, "origin": list(coordinates.origin),
        "pivot_columns": list(coordinates.pivot_columns), "basis": [list(row) for row in coordinates.basis],
        "move_linear": [[list(row) for row in matrix] for matrix in coordinates.move_linear],
        "move_deltas": [list(row) for row in coordinates.move_deltas],
        "domain": coordinates.domain, "adapter": coordinates.adapter_kind,
        "domain_kind": "invariant-affine-hull", "full_reachable_orbit_certified": coordinates.full_orbit,
    }

    # The affine native physical codec is i64 even for small nonnegative input.
    direct = (
        capabilities.get("bitmap_dense_product_rank_v1") is True
        and capabilities.get("bitmap_dense_mixed_rank_v1") is True
        and capabilities.get(BITMAP_MIXED_WIDE_ABI) is True
        and env.get("MGBFS_DENSE_PRODUCT_RANK", "auto") in ("auto", "1")
        and (bridge.transition_program_bytes is not None if bridge is not None else
             _affine_transition_words(coordinates) is not None)
    )
    if local and capabilities.get(LOCAL_DIRECT_RANK_ABI) is not True:
        return reject("AFFINE_LOCAL_DIRECT_UNAVAILABLE")
    if residue:
        if not direct or any(env.get(key) == "1" for key in (DENSE_AFFINE_BINARY_ENV, DENSE_AFFINE_SPARSE_ENV)):
            return reject("MODULAR_BOX_DIRECT_ABI_REQUIRED")
        if diagnostics is not None:
            diagnostics.update(reachability=("CLOSED_CURVE_NOT_FULL_ORBIT_CERTIFICATE"
                                             if codec is MATRIX_QUADRATIC else
                                             "CLOSED_SUBMODULE_NOT_FULL_ORBIT_CERTIFICATE"
                                             if codec is MATRIX_RESIDUE_SPAN else "CLOSED_BOX_NOT_FULL_ORBIT_CERTIFICATE"),
                               native_coordinate_certificate=certificate)
        width, digits = len(coordinates.origin), len(coordinates.basis)
        # One canonical symbol, source metadata and the complete tagged
        # transition program. Native admission charges the remaining workspace.
        metadata = 8 + 4 * (6 + width + digits + width * digits)
        if codec is MATRIX_QUADRATIC:
            metadata += 4 * width
        return _coordinate_dense_catalog(
            graph, preset, codec, coordinates, capabilities, env, ranks, direct=True,
            save_all_states=save_all_states, diagnostics=diagnostics, certificate=certificate,
            metadata_bytes=metadata + 8 * _affine_transition_words(coordinates),
            storage_refusal="MODULAR_BOX_AND_PROGRAM_EXCEED_RANK_VRAM",
            rank_nodes=topology[1] if topology else None,
            check=_coordinate_analysis_check(deadline, "AFFINE_OWNER_ANALYSIS_DEADLINE"),
        )
    compilation = None
    if bridge is not None:
        certificate = bridge.certificate()
        compilation = dict(
            physical_codec="sparse-exact-affine-v1", metadata_floor_bytes=bridge.metadata_floor_bytes,
            transition_program_bytes=bridge.transition_program_bytes,
            graph_digest=bridge.graph_digest, canonical_native_mode=bridge.canonical_native_mode,
            canonical_candidate=next(item.candidate for item in AFFINE_COORDINATES if item.worker_value == "matrix"),
            canonical_certificate=bridge.canonical_certificate(),
            canonical_analysis_exclusion=bridge.canonical_exclusion,
            canonical_from_structural=bridge.canonical_from_structural,
            structural_from_canonical=bridge.structural_from_canonical,
            selection_evidence=bridge.selection_evidence, measured_speed_status="UNVERIFIED",
        )
    if diagnostics is not None:
        diagnostics.update(reachability=("FULL_TRANSLATION_ORBIT_CERTIFICATE" if coordinates.full_orbit else
                                        "INVARIANT_HULL_NOT_FULL_ORBIT_CERTIFICATE"),
                           native_coordinate_certificate=certificate)
        if compilation is not None:
            diagnostics["physical_coordinate_compilation"] = compilation
    canonical = _coordinate_dense_catalog(
        graph, preset, codec, coordinates, capabilities, env, ranks, direct=direct,
        save_all_states=save_all_states, diagnostics=diagnostics,
        storage_refusal="AFFINE_PLANES_EXCEED_RANK_VRAM", certificate=certificate,
        metadata_bytes=0 if bridge is None else bridge.metadata_floor_bytes, compilation=compilation,
        rank_nodes=topology[1] if topology else None,
        check=_coordinate_analysis_check(deadline, "AFFINE_OWNER_ANALYSIS_DEADLINE"),
    )
    # An oversized canonical transition table says nothing about the number
    # of nonzeros after conjugation. Never skip a legal decoder because all
    # canonical programs failed, e.g. a local launch without materialization.
    if canonical is None and not any(_affine_decoder_available(op, capabilities, env)
                                     for op in (AFFINE_BINARY_GENERATION, AFFINE_SPARSE_GENERATION)):
        return None
    layout_status = {}
    layout = _automatic_affine_layout(
        graph, preset, codec, coordinates, certificate, capabilities, env, ranks,
        direct=direct, save_all_states=save_all_states, diagnostics=layout_status,
        deadline=deadline, topology=topology, bridge=bridge,
        controls={a.recipe.candidate for a in (canonical, *canonical.alternatives)} if canonical else set(),
    )
    if diagnostics is not None:
        diagnostics["layout_proposal"] = layout_status
        diagnostics.setdefault("plans_excluded", {}).update(layout_status.get("plans_excluded", {}))
        if layout is None and layout_status:
            diagnostics["plans_excluded"][f"{codec.candidate}_layout"] = layout_status
    if layout is None:
        return canonical
    if canonical is None:
        # Only independently proved plans can replace a missing canonical
        # catalog. A failed measurement or admission cannot create one.
        legal = [arm for arm in (layout, *layout.alternatives) if arm.recipe.unrepresentable_control]
        if not legal:
            return None
        if diagnostics is not None:
            diagnostics.update(status="CANDIDATE", reason="AFFINE_LAYOUT_PROGRAM_FEASIBLE",
                               rank_domain=coordinates.domain, native_admission_required=True,
                               candidate_recipes={arm.recipe.candidate: arm.recipe.evidence() for arm in legal})
        return replace(legal[0], alternatives=tuple(legal[1:]))
    if diagnostics is not None:
        diagnostics["candidate_recipes"].update(layout_status.get("candidate_recipes", {}))
    return replace(canonical, alternatives=(*canonical.alternatives, layout, *layout.alternatives))


def _structural_layout_certificate(bridge, value, world, *, deadline=None):
    """Reprove the basis for both pilot construction and the installed consumer."""
    from .physical_coordinates import certify_affine_basis, native_layout_certificate
    changed = certify_affine_basis(bridge.coordinates, value["transform"], deadline=deadline)
    certificate = native_layout_certificate(bridge.certificate(), changed, value, world)
    # Rust source_device_layout appends Q before the structural metadata.
    certificate["device_metadata_words"] += len(changed.transform) ** 2
    return changed, certificate


def _automatic_central_layout(graph, preset, bridge, capabilities, env, ranks,
                              save_all_states, diagnostics, deadline, *, direct):
    def reject(reason, status="EXCLUDED"):
        diagnostics.update(status=status, reason=reason)
        return None

    world = len(ranks)
    source = bridge.coordinates
    if source.prime != 2 or world & (world - 1):
        return reject("CENTRAL_LAYOUT_GEOMETRY")
    if DENSE_AFFINE_LAYOUT_ENV in env:
        return reject("EXPLICIT_AFFINE_LAYOUT")
    if world > 1 and capabilities.get(BITMAP_AFFINE_CYCLIC_LAYOUT_ABI) is not True:
        return reject("BITMAP_AFFINE_LAYOUT_CYCLIC_NATIVE_ABI_MISSING")
    if capabilities.get(BITMAP_AFFINE_LAYOUT_ABI) is not True:
        return reject("AFFINE_LAYOUT_NATIVE_ABI_UNAVAILABLE")
    from time import perf_counter
    from .affine_coordinates import AffineBudgetExceeded
    from .central_extension import compile_central_extension
    from .central_layout import compile_central_layout
    end = None if deadline is None else perf_counter() + (deadline - monotonic())
    extension = compile_central_extension(source, deadline=end)
    if deadline is not None and monotonic() >= deadline:
        return reject("AFFINE_COMPILE_DEADLINE", "ANALYSIS_UNVERIFIED")
    if extension is None:
        return reject("CENTRAL_LAYOUT_NOT_CERTIFIED", "ANALYSIS_UNVERIFIED")
    try:
        layout = compile_central_layout(extension.linear_rows, extension.biases,
                                        extension.center_basis, world)
        width = len(layout.transform)
        if all(row == 1 << i for i, row in enumerate(layout.transform)):
            return reject("NO_NONIDENTITY_MODEL_PROPOSAL")
        request = layout.native_request(bridge.certificate())
        changed, certificate = _structural_layout_certificate(
            bridge, json.loads(request), world, deadline=deadline)
    except AffineBudgetExceeded as error:
        return reject(str(error), "ANALYSIS_UNVERIFIED")
    except ValueError as error:
        return reject(str(error))
    codec = next(item for item in AFFINE_LAYOUT_COORDINATES
                 if item.canonical_candidate == MATRIX_STRUCTURAL_COORDINATES.candidate)
    proposal = dict(status="MODEL_PROPOSAL_ONLY", model_target="CENTRAL_BINARY_LOCAL_PHASES",
                    owner_world=world, owner_bits=layout.owner_bits, center_bits=layout.center_bits,
                    quotient_groups=len(layout.groups), measured_speed_status="UNVERIFIED",
                    requires_matched_canonical_pilot=True)
    return _coordinate_dense_catalog(
        graph, preset, codec, changed, capabilities, env, ranks, direct=direct,
        save_all_states=save_all_states, diagnostics=diagnostics, certificate=certificate,
        request=request, proposal=proposal,
        metadata_bytes=bridge.metadata_floor_bytes + 4 * width * width,
        storage_refusal="AFFINE_LAYOUT_PLANES_AND_METADATA_EXCEED_RANK_VRAM",
    )


def _affine_interval_available(coordinates, graph, capabilities, env, world, save_all_states):
    """The native route in arena.rs accepts a direct mixed program for counts.

    Affine origins are rank zero. Preserve the same logical owner assignment
    for the canonical program and Q. A nonzero origin would need its own map.
    """
    return (1 < world <= coordinates.domain and not save_all_states
            and capabilities.get(BITMAP_AFFINE_INTERVAL_ABI) is True
            and capabilities.get(BITMAP_MIXED_INTERVAL_ABI) is True
            and env.get("MGBFS_DENSE_PRODUCT_RANK", "auto") in ("auto", "1")
            and MIXED_INTERVAL_ENV not in env and coordinates.encode(graph.start) == 0
            and all(env.get(option) in (None, "0") for option in (
                "MGBFS_DENSE_XOR_PULL", "MGBFS_SEGMENT_DENSE_RANK_PREFILTER",
                "MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS", "MGBFS_SEGMENT_DENSE_OWNER_ADAPT",
                MIXED_INTERVAL_GENERATION_ENV, DENSE_AFFINE_LAYOUT_ENV)))


def _automatic_affine_layout(graph, preset, canonical_codec, coordinates, canonical_certificate,
                             capabilities, env, ranks, *, direct, save_all_states, diagnostics,
                             deadline=None, topology=None, bridge=None, controls=None):
    """Offer independent, proved physical objectives. No conversion to seconds."""
    from .affine_coordinates import AFFINE_RESOURCE_ABI, LEGACY_AFFINE_WORK, _identity
    from .physical_coordinates import legacy_layout_work

    # All Q share this exact cost on the old ABI: two inverses, B Q^-1,
    # conjugations for nonidentity M and one matvec per original label.
    # No bound on Q can invalidate the independently admitted canonical arm.
    if (capabilities.get(AFFINE_RESOURCE_ABI) is not True
            and capabilities.get(BITMAP_AFFINE_LAYOUT_ABI) is True
            and env.get(DENSE_AFFINE_LAYOUT_ENV) != "0"):
        work = legacy_layout_work(coordinates)
        if work > LEGACY_AFFINE_WORK:
            diagnostics.update(status="EXCLUDED", reason="BITMAP_AFFINE_LAYOUT_WORK_LIMIT",
                               legacy_native_work_limit=LEGACY_AFFINE_WORK, required_work=work,
                               missing_capability=AFFINE_RESOURCE_ABI)
            return None

    width = len(coordinates.basis)
    identity = _identity(width)
    delta = any(matrix != identity for matrix in coordinates.M)
    objectives = ["central"] if bridge is not None else []
    if delta:
        objectives += ["image", "dual", "flag", "dual_flag"]
    elif coordinates.prime == 2:
        objectives += ["sources", "moves"]
    else:
        # Odd-field translations have explicit sparse bias entries.
        objectives.append("image")
    if coordinates.prime == 2 and _affine_decoder_available(AFFINE_SPARSE_GENERATION, capabilities, env):
        # Prime sparse encodes every nonzero bias, also for GF(2). A mask
        # uses one word regardless of the support of the same vector.
        objectives.append("bias")
    world = len(ranks)
    if (1 < world <= 128 and world < coordinates.domain
            and capabilities.get(BITMAP_AFFINE_CYCLIC_LAYOUT_ABI) is True):
        objectives.append("owner")
        if delta and coordinates.domain % world == 0:
            objectives.append("quotient")
    if (capabilities.get(BITMAP_AFFINE_INTERVAL_LAYOUT_ABI) is True
            and _affine_interval_available(coordinates, graph, capabilities, env, world, save_all_states)):
        objectives.extend(_INTERVAL_OBJECTIVES)
    # A measurement of the full box depends on Q, the affine action and
    # the partition. This cache lives for precisely one action and world.
    interval_counts, interval_spaces = {}, {}
    plans, seen, results = [], {}, {}
    for objective in objectives:
        status = results[objective] = {}
        if objective == "central":
            plan = _automatic_central_layout(
                graph, preset, bridge, capabilities, env, ranks, save_all_states, status, deadline,
                direct=direct)
        else:
            plan = _affine_layout_objective(
                graph, preset, canonical_codec, coordinates, canonical_certificate, capabilities,
                env, ranks, direct=direct, save_all_states=save_all_states, diagnostics=status,
                deadline=deadline, topology=topology, objective=objective, bridge=bridge,
                interval_counts=interval_counts, interval_spaces=interval_spaces)
        if plan is not None:
            # The same Q can expose additional operators. Deduplicate only
            # identical transformed coordinates *and* matching control arms.
            transform = tuple(map(tuple, plan.recipe.certificate["layout"]["transform"]))
            for arm in (plan, *plan.alternatives):
                if (objective in _INTERVAL_OBJECTIVES and controls is not None
                        and arm.recipe.coordinate_control and arm.recipe.coordinate_control not in controls):
                    status["candidate_recipes"].pop(arm.recipe.candidate)
                    status["plans_excluded"][arm.recipe.candidate] = dict(
                        status="EXCLUDED", reason="CANONICAL_INTERVAL_CONTROL_UNAVAILABLE",
                        canonical_control=arm.recipe.coordinate_control)
                    continue
                key = (transform, arm.recipe.coordinate_control or arm.recipe.unrepresentable_control)
                if key in seen:
                    status["candidate_recipes"].pop(arm.recipe.candidate)
                    status.setdefault("equivalent_to", seen[key])
                    continue
                seen[key] = objective
                plans.append(replace(arm, alternatives=()))
            if not status["candidate_recipes"]:
                if "equivalent_to" in status:
                    status.update(status="EXCLUDED", reason="IDENTICAL_TRANSFORMATION")
                else:
                    status.update(status="EXCLUDED", reason="CANONICAL_INTERVAL_CONTROL_UNAVAILABLE")
        if status.get("reason") == "AFFINE_COMPILE_DEADLINE":
            break
    first = next((value for value in results.values() if value.get("status") == "CANDIDATE"),
                 next(iter(results.values())))
    diagnostics.update(first)
    diagnostics["basis_objectives"] = {
        key: {name: result[name] for name in ("status", "reason", "equivalent_to", "construction_seconds")
              if name in result} for key, result in results.items()
    }
    for name in ("plans_excluded", "candidate_recipes"):
        union = {k: v for result in results.values() for k, v in result.get(name, {}).items()}
        if union:
            diagnostics[name] = union
    return replace(plans[0], alternatives=tuple(plans[1:])) if plans else None


def _affine_layout_objective(graph, preset, canonical_codec, coordinates, canonical_certificate,
                             capabilities, env, ranks, *, direct, save_all_states, diagnostics, deadline,
                             topology, objective, bridge=None, interval_counts=None, interval_spaces=None):
    from time import monotonic

    started = monotonic()
    def reject(reason, *, status="EXCLUDED", **details):
        diagnostics.update(status=status, reason=reason, **details)
        return None

    interval = objective in _INTERVAL_OBJECTIVES
    codec = (_AFFINE_INTERVAL_LAYOUTS.get((canonical_codec.candidate, objective)) or
             _AFFINE_BASIS_ALTERNATIVES.get((canonical_codec.candidate, objective)) or
             next(item for item in AFFINE_LAYOUT_COORDINATES
                  if item.canonical_candidate == canonical_codec.candidate))
    if env.get(DENSE_AFFINE_LAYOUT_ENV) == "0":
        return reject("EXPLICIT_AFFINE_LAYOUT_DISABLED")
    if capabilities.get(codec.capability) is not True:
        return reject("AFFINE_LAYOUT_NATIVE_ABI_UNAVAILABLE")
    world, remaining = len(ranks), len(ranks)
    owner_count = 0
    while remaining > 1 and remaining % coordinates.prime == 0:
        owner_count += 1
        remaining //= coordinates.prime
    width = len(coordinates.basis)
    identity = tuple(tuple(int(i == j) for j in range(width)) for i in range(width))
    delta_program = objective in ("image", "bias", "dual", "flag", "dual_flag")
    owner_program = objective == "quotient" or (objective == "owner" and (
        remaining != 1 or coordinates.prime != 2 or any(matrix != identity for matrix in coordinates.M)))
    cyclic_world = None
    if interval:
        if (capabilities.get(BITMAP_AFFINE_INTERVAL_LAYOUT_ABI) is not True
                or not _affine_interval_available(coordinates, graph, capabilities, env, world, save_all_states)):
            return reject("AFFINE_INTERVAL_LAYOUT_UNAVAILABLE")
        owner_count = 0
    elif objective in ("owner", "quotient"):
        cyclic_world, owner_count = world, 0
    elif remaining != 1 or owner_count > width:
        # No fixed subset of low base-p digits identifies a rank here. A
        # transformed Push can repartition by rank % world. Do not apply this
        # argument to the bitwise source grouping used by XOR Pull.
        if (not delta_program or not 2 <= world <= 128
                or capabilities.get(BITMAP_AFFINE_CYCLIC_LAYOUT_ABI) is not True):
            return reject("AFFINE_LAYOUT_OWNER_GEOMETRY_UNSUPPORTED", world=world, prime=coordinates.prime)
        cyclic_world, owner_count = world, 0
    from .affine_coordinates import AffineBudgetExceeded
    from .physical_coordinates import AffineLayoutHardware, compile_delta_layout, native_layout_certificate

    hardware_description = {
        "topology": topology, "world": world, "owner_axes": list(range(owner_count)),
        "word_bits": AffineLayoutHardware.word_bits, "lane_bits": AffineLayoutHardware.lane_bits,
        "ranks": [{key: row.get(key) for key in ("device", "compute_major", "compute_minor", "sm_count")}
                  for row in ranks],
    }
    if interval:
        hardware_description["owner_mode"] = "interval_rank"
    elif cyclic_world is not None:
        hardware_description["owner_mode"] = "cyclic_rank"
    hardware_key = sha256(json.dumps(hardware_description, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    hardware = AffineLayoutHardware(owner_axes=tuple(range(owner_count)), hardware_key=hardware_key)
    try:
        if interval:
            from .affine_interval_plan import plan_intervals
            layout, basis_proof = plan_intervals(
                coordinates, hardware, world, objective=_INTERVAL_OBJECTIVES[objective], deadline=deadline,
                _space_cache=interval_spaces)
        elif owner_program:
            from .affine_owner_coordinates import compile_owner_layout
            layout = compile_owner_layout(coordinates, hardware, world, deadline=deadline,
                                          quotient=objective == "quotient")
        elif delta_program:
            # A Q is an algebraic proposal, independent of which code fits.
            # Record the descriptor length as an unbounded cost model.
            # Enforce each physical limit only after constructing Q.
            def program(proof):
                if proof["prime"] == 2 and objective != "bias":
                    return _affine_binary_description(proof, force_delta=True)
                return _affine_sparse_description(proof, force_delta=True)

            layout = compile_delta_layout(coordinates, hardware, program=program,
                                          deadline=deadline, strategy=objective)
        else:
            layout = coordinates.compile_layout(hardware, deadline=deadline, strategy=objective,
                                                owner_count=world.bit_length() - 1)
        if layout.transform == identity:
            return reject("NO_NONIDENTITY_MODEL_PROPOSAL", search_stop_reason=layout.search_stop_reason)
        # A change of basis can leave every transition unchanged while
        # permuting frontier addresses. Only a proven identical Q is merged.
        # The helper independently proves Q/Qinv and canonical binding and owns
        # the only native request serializer, including its 24KiB UTF8 bound.
        request = layout.native_request(canonical_certificate, cyclic_owner_world=cyclic_world,
                                        interval_owner_world=world if interval else None,
                                        deadline=deadline, matrix_bridge=bridge)
        certificate = native_layout_certificate(canonical_certificate, layout.coordinates, json.loads(request), world)
        if bridge is not None:
            # Same extra Q descriptor as _structural_layout_certificate at replay.
            certificate["device_metadata_words"] += width * width
        if interval:
            from .affine_interval_measure import interval_measure
            check = _coordinate_analysis_check(deadline, "AFFINE_COMPILE_DEADLINE")
            counts = interval_counts if interval_counts is not None else {}
            for q, chart in ((identity, coordinates), (layout.transform, layout.coordinates)):
                if q not in counts:
                    counts[q] = interval_measure(chart, world, check=check, replay_bounds=True,
                                                 rank_nodes=topology[1] if topology else None)
            basis_proof.update(canonical_measure=counts[identity], proposed_measure=counts[layout.transform],
                               canonical_bound=layout.baseline_cost.total, proposed_bound=layout.selected_cost.total)
        cyclic_proof = False
        # Repartitioning is a property of the executable map, independent
        # of whether its construction minimized code length or crossings.
        if cyclic_world is not None:
            from .affine_owner_coordinates import cyclic_measure
            counts = interval_counts if interval_counts is not None else {}
            for q, chart in ((identity, coordinates), (layout.transform, layout.coordinates)):
                key = ("cyclic", q)
                if key not in counts:
                    counts[key] = cyclic_measure(chart, world, deadline=deadline,
                                                 rank_nodes=topology[1] if topology else None)
                if counts[key] is None:
                    break
            else:
                cyclic_proof = True
                basis_proof = dict(canonical_measure=counts["cyclic", identity],
                                   proposed_measure=counts["cyclic", layout.transform])
    except (AffineBudgetExceeded, _CoordinateAnalysisExpired) as error:
        return reject(str(error), status="ANALYSIS_UNVERIFIED")
    except ValueError as error:
        return reject(str(error))
    if len(request.encode("utf-8")) > AFFINE_LAYOUT_REQUEST_BYTES:
        return reject("AFFINE_LAYOUT_NATIVE_REQUEST_LIMIT")
    changed = layout.coordinates
    proposal = dict(
        status="MODEL_PROPOSAL_ONLY", model_target=("AFFINE_DELTA_PROGRAM_WORDS" if delta_program
                                                   else "XOR_PULL_SOURCE_GROUPS"),
        actual_generation="MIXED_AFFINE_PUSH" if direct else "MATERIALIZED_AFFINE_PUSH",
        measured_speed_status="UNVERIFIED", hardware_key=hardware_key,
        construction=objective, baseline_model_cost=layout.baseline_cost.total,
        proposed_model_cost=layout.selected_cost.total,
        candidate_count=layout.candidate_count, search_stop_reason=layout.search_stop_reason,
        requires_matched_canonical_pilot=True,
    )
    if cyclic_world is not None:
        proposal.update(owner_mode="cyclic_rank", owner_world=world, owner_reassignment_possible=True)
        if cyclic_proof:
            # Keep program length / XOR support in its original units.
            proposal.update(basis_proof=basis_proof, crossing_count="EXACT",
                            scope="FULL_COORDINATE_DOMAIN", labelled_arcs=coordinates.domain * len(coordinates.M))
    if interval:
        # Optimize a certified bound, then count the actual full-box
        # crossings. Neither quantity is a speed or reachability claim.
        def cost(measure):
            return (measure["total"] if basis_proof["objective"] == "aggregate"
                    else max(measure["by_source"]))
        proposal.update(model_target="AFFINE_INTERVAL_CROSSINGS", owner_mode="mixed-rank-interval",
                        owner_world=world, owner_reassignment_possible=True, basis_proof=basis_proof,
                        scope="FULL_COORDINATE_DOMAIN", labelled_arcs=coordinates.domain * len(coordinates.M),
                        crossing_count="EXACT", baseline_model_cost=cost(basis_proof["canonical_measure"]),
                        proposed_model_cost=cost(basis_proof["proposed_measure"]))
    elif owner_program:
        if cyclic_proof:
            proposal.update(baseline_model_cost=basis_proof["canonical_measure"]["total"],
                            proposed_model_cost=basis_proof["proposed_measure"]["total"])
        proposal.update(model_target="AFFINE_CYCLIC_OWNER_CUT", scope="FULL_COORDINATE_DOMAIN",
                        labelled_arcs=coordinates.domain * len(coordinates.M),
                        crossing_count="EXACT" if cyclic_proof or layout.selected_cost.exact else "UPPER_BOUND",
                        before_guaranteed_local_labels=layout.baseline_cost.guaranteed_local_labels,
                        after_guaranteed_local_labels=layout.selected_cost.guaranteed_local_labels)
    elif delta_program:
        proposal.update(canonical_program_mode=layout.baseline_cost.mode,
                        proposed_program_mode=layout.selected_cost.mode)
    else:
        # Counts describe the same full labeled stencil, not traffic or
        # elapsed time. For a new partition recompute the actual owner cut.
        def metrics(deltas):
            owners = world - 1
            masks = [sum(v << i for i, v in enumerate(row)) for row in deltas]
            return dict(remote_labels=sum(bool(m & owners) for m in masks),
                        peer_deltas=len({m & owners for m in masks} - {0}),
                        source_tiles=len({(m & owners, (m // world) >> (hardware.word_bits + hardware.lane_bits))
                                          for m in masks}),
                        source_words=len({(m & owners, (m // world) >> hardware.word_bits) for m in masks}))
        proposal.update(before=metrics(coordinates.c), after=metrics(changed.c))
        if objective == "owner":
            proposal["model_target"] = "XOR_OWNER_CUT"
        elif objective == "moves":
            proposal["model_target"] = "XOR_MOVE_SUPPORT"
    diagnostics["construction_seconds"] = monotonic() - started
    plan = _coordinate_dense_catalog(
        graph, preset, codec, changed, capabilities, env, ranks, direct=direct,
        save_all_states=save_all_states, diagnostics=diagnostics, certificate=certificate,
        request=request, proposal=proposal,
        metadata_bytes=4 * width * width + (bridge.metadata_floor_bytes if bridge is not None else 0),
        storage_refusal="AFFINE_LAYOUT_PLANES_AND_METADATA_EXCEED_RANK_VRAM",
    )
    return plan


def uniform_matrix_rank_domain_possible(graph, domain):
    """Necessary shape of the current native matrix ranked catalog.

    Binary and prime affine hulls (including the structural bridge)
    have q**dimension states. Uniform composite free boxes/spans have
    q**dimension, and the quadratic residue chart has q states.
    The phase codecs are permutation-only. This is a restriction on
    those existing codecs, not on the actual matrix orbit.
    """
    if graph.action_kind!="matrix" or type(domain) is not int or domain<1:
        return None
    moduli={m["modulo"] for m in graph._data["action"]["generators"]}
    if len(moduli)!=1:return None
    q=next(iter(moduli))
    if q<2:return None
    value=domain
    while value>1 and value%q==0:value//=q
    return value==1


def automatic_coordinate_arms(graph, preset, capabilities, env, options, load_inventory, *,
                              compact_allowed=False, save_all_states=False, diagnostics=None, deadline=None,
                              topology=None,dense_only=False,packed_only=False,stop_after_first=False):
    """Use the same bounded exact-coordinate catalog in local and external sessions."""
    if dense_only and packed_only:
        raise ValueError("COORDINATE_CATALOG_MODE")
    arms, semantic_cache = [], {}
    if not dense_only and graph.action_kind=="matrix" and capabilities.get(PACKED_ROOTED_SPARSE_ABI) is True:
        status={}
        compact=automatic_packed_affine_hash(graph,preset,capabilities,env,options,load_inventory,
            adapter="matrix-rooted-sparse",compact_allowed=compact_allowed,save_all_states=save_all_states,
            diagnostics=status,deadline=deadline,semantic_cache=semantic_cache)
        if diagnostics is not None:diagnostics[status.get("candidate","hash_affine_packed_matrix-rooted-sparse")]=status
        if compact is not None:
            arms.append(compact)
            if stop_after_first and (not callable(stop_after_first) or stop_after_first(compact)):return tuple(arms)
    if not dense_only and graph.action_kind=="matrix" and capabilities.get(PACKED_ROOTED_SYNCHRONY_ABI) is True:
        status={}
        sync=automatic_packed_affine_hash(graph,preset,capabilities,env,options,load_inventory,
            adapter="matrix-rooted-synchrony",compact_allowed=compact_allowed,save_all_states=save_all_states,
            diagnostics=status,deadline=deadline,semantic_cache=semantic_cache)
        if diagnostics is not None:diagnostics[status.get("candidate","hash_affine_packed_matrix-rooted-synchrony")]=status
        if sync is not None:
            arms.append(sync)
            if stop_after_first and (not callable(stop_after_first) or stop_after_first(sync)):return tuple(arms)
    if not dense_only and graph.action_kind=="matrix" and capabilities.get(PACKED_IDEAL_ABI) is True:
        for adapter in ("matrix-rooted-ideal","matrix-rooted-synchrony-ideal"):
            status={}
            arm=automatic_packed_affine_hash(graph,preset,capabilities,env,options,load_inventory,
                adapter=adapter,compact_allowed=compact_allowed,save_all_states=save_all_states,
                diagnostics=status,deadline=deadline,semantic_cache=semantic_cache)
            if diagnostics is not None:diagnostics[status.get("candidate","hash_affine_packed_"+adapter)]=status
            if arm is not None:
                arms.append(arm)
                if stop_after_first and (not callable(stop_after_first) or stop_after_first(arm)):return tuple(arms)
    matrix_key_limit = None
    for codec, compile_coordinates in (() if packed_only else (
        (CYCLIC_PHASE_COORDINATES, automatic_cyclic_phase),
        (PRIME_PHASE_COORDINATES, automatic_prime_phase),
    )):
        status = {}
        arm = compile_coordinates(
            graph, preset, capabilities, env, options, load_inventory,
            compact_allowed=compact_allowed, save_all_states=save_all_states, diagnostics=status,
            deadline=deadline,
            **({"rank_nodes": topology[1]} if topology and codec == CYCLIC_PHASE_COORDINATES else {}),
        )
        if diagnostics is not None:
            diagnostics[codec.candidate] = status
        if arm is not None:
            arms.append(arm)
            if stop_after_first and (not callable(stop_after_first) or stop_after_first(arm)):
                return tuple(arms)
    for codec in AFFINE_NATIVE_COORDINATES:
        if not packed_only:
            status = {}
            # A quadratic projection needs q rows. An already available
            # one-digit matrix box/span has no more rows and a cheaper decoder.
            if (codec is MATRIX_QUADRATIC and graph.action_kind == "matrix"
                    and env.get(DENSE_AFFINE_ENV) is None
                    and any(a.rank_domain == graph._data["action"]["generators"][0]["modulo"]
                            and a.memory.workers.affine_coordinates in ("matrix-residue", "matrix-residue-span")
                            for a in arms)):
                if diagnostics is not None:
                    diagnostics[codec.candidate] = dict(status="EXCLUDED", reason="NO_SMALLER_RESIDUE_DOMAIN")
                continue
            arm = automatic_affine_coordinates(
                graph, preset, capabilities, env, options, load_inventory, adapter=codec.worker_value,
                compact_allowed=compact_allowed, save_all_states=save_all_states, diagnostics=status,
                deadline=deadline, topology=topology, semantic_cache=semantic_cache,
            )
            if diagnostics is not None:
                diagnostics[codec.candidate] = status
            if arm is not None:
                arms.append(arm)
                if stop_after_first and (not callable(stop_after_first) or stop_after_first(arm)):
                    return tuple(arms)
        if dense_only or codec in RESIDUE_COORDINATES and codec is not MATRIX_RESIDUE_COORDINATES:
            continue
        # The structural matrix bridge with a certified canonical control
        # must preserve the same prime and affine-hull cardinality. A
        # different basis cannot rescue an over-width exact packed key.
        if codec is MATRIX_STRUCTURAL_COORDINATES and matrix_key_limit is not None:
            if diagnostics is not None:
                diagnostics[f"hash_affine_packed_{codec.worker_value}"] = dict(
                    status="EXCLUDED",reason="SAME_CERTIFIED_MATRIX_HULL_KEY_BYTES_LIMIT",
                    key_bytes=matrix_key_limit[0],supported=matrix_key_limit[1])
            continue
        status = {}
        packed = automatic_packed_affine_hash(
            graph, preset, capabilities, env, options, load_inventory, adapter=codec.worker_value,
            compact_allowed=compact_allowed, save_all_states=save_all_states,
            diagnostics=status, deadline=deadline, semantic_cache=semantic_cache)
        if diagnostics is not None:
            diagnostics[status.get("candidate",f"hash_affine_packed_{codec.worker_value}")] = status
            for name, other in status.get("alternative_geometry",{}).items():
                diagnostics[name]={**{k:v for k,v in status.items() if k not in ("route_labels","alternative_geometry","transition_layout","transition_rows","proof_full_program_bytes")},**other,"candidate":name}
        if packed is not None:
            arms.append(packed)
            if stop_after_first and (not callable(stop_after_first) or stop_after_first(packed)):
                return tuple(arms)
        elif codec.worker_value=="matrix" and status.get("reason")=="AFFINE_PACKED_KEY_BYTES_LIMIT":
            matrix_key_limit=(status["key_bytes"],status["supported"])
    return tuple(arms)


def _automatic_rooted_sparse_hash(graph,preset,capabilities,env,options,load_inventory, *,
                                  adapter,compact_allowed,save_all_states,diagnostics,deadline,semantic_cache=None):
    from .affine_packed import (PACKED_SHARED_OUTPUT_ABI,PACKED_SPARSE_ROWS_ABI,
        PACKED_GENERATOR_REDUCTION_ABI,PACKED_SPARSE_ROWS_LAYOUT,packed_native_limits,
        native_program_geometry,canonical)
    from .rooted_sparse_packed import (compile_rooted_sparse_certificate,compact_shape,
        synchronize_rooted_sparse_certificate)
    from .rooted_ideal_key import idealize_rooted_certificate
    from .affine_coordinates import AffineBudgetExceeded
    from .structural_storage import ProofUnavailable
    from .affine_semantic_cache import active_scope,_graph_identity
    def refuse(reason,status="EXCLUDED"):
        if diagnostics is not None:diagnostics.update(status=status,reason=reason)
        return None
    if (options or explicit_frontier_environment(env) or _explicit_dense_coordinate_action(env)
            or any(k in env for k in (DENSE_AFFINE_ENV,DENSE_AFFINE_LAYOUT_ENV,PACKED_AFFINE_ENV,PACKED_AFFINE_EXPECTED_ENV))
            or env.get("MGBFS_DENSE_PRODUCT_RANK")=="1"):return refuse("EXPLICIT_CONFIGURATION")
    need=[PACKED_AFFINE_ABI,PACKED_AFFINE_OUTPUT_ABI,PACKED_RESIDUE_ABI,
          PACKED_ROOTED_SYNCHRONY_ABI if "synchrony" in adapter else PACKED_ROOTED_SPARSE_ABI]
    if adapter.endswith("-ideal"):need.append(PACKED_IDEAL_ABI)
    if save_all_states:need.extend((PACKED_AFFINE_ARCHIVE_ABI,"graph_save_all_states_v1"))
    if not all(capabilities.get(k) is True for k in need):return refuse("AFFINE_PACKED_NATIVE_ABI_UNAVAILABLE")
    if not bounded_hash_available(capabilities,env):return refuse("AFFINE_PACKED_REQUIRES_BATCH")
    try:
        scope=active_scope()
        cache=scope.values if scope else semantic_cache
        def cache_key(name):
            if scope:return scope.key(graph,name+"-compact",capabilities)
            return (_graph_identity(graph),name+"-compact") if cache is not None else None
        key=cache_key(adapter)
        if key is not None and key in cache:proof=cache[key][0]
        else:
            if adapter.endswith("-ideal"):
                base_adapter="matrix-rooted-synchrony" if "synchrony" in adapter else "matrix-rooted-sparse"
                base_key=cache_key(base_adapter)
                base=cache[base_key][0] if base_key is not None and base_key in cache else compile_rooted_sparse_certificate(graph,deadline,synchronize="synchrony" in adapter)
                proof=idealize_rooted_certificate(base,deadline) if base is not None else None
            else:
                base_key=cache_key("matrix-rooted-sparse") if adapter=="matrix-rooted-synchrony" else None
                reused=base_key is not None and base_key in cache
                if reused:
                    try:
                        proof=synchronize_rooted_sparse_certificate(cache[base_key][0],deadline)
                    except (ProofUnavailable,MemoryError):
                        # The sparse shared route may need more scratch than
                        # direct streaming. A failed acquisition is not a
                        # structural exclusion.
                        reused=False
                if not reused:
                    proof=compile_rooted_sparse_certificate(graph,deadline,synchronize=adapter=="matrix-rooted-synchrony")
            if key is not None:cache[key]=(proof,None)
        if proof is None:return refuse("NO_ROOTED_SPARSE_CERTIFICATE")
        key_limit,rank_limit,program_limit=packed_native_limits(capabilities)
        if proof["key_bytes"]>key_limit or proof["rank_digits"]>rank_limit:return refuse("AFFINE_PACKED_KEY_OR_RANK_LIMIT")
        shared=capabilities.get(PACKED_SHARED_OUTPUT_ABI) is True
        sparse=shared and capabilities.get(PACKED_SPARSE_ROWS_ABI) is True
        variants=[]
        reductions=[False]
        if capabilities.get(PACKED_GENERATOR_REDUCTION_ABI) is True and len(compact_shape(proof,reduced=True)[0])<graph.generator_count:
            reductions.insert(0,True)
        for reduced in reductions:
            for layout in ([True,False] if sparse else [False]):
                g=native_program_geometry(proof,shared_output=shared,reduced=reduced,allow_sparse_rows=layout)
                use_sparse=g.get("transition_layout")==PACKED_SPARSE_ROWS_LAYOUT
                if layout and not use_sparse:continue
                if program_limit is not None and g["native_program_bytes"]>program_limit:continue
                variants.append((reduced,use_sparse,g))
    except (AffineBudgetExceeded,ProofUnavailable,MemoryError):
        return refuse("ROOTED_SPARSE_PROOF_DEFERRED","ANALYSIS_UNVERIFIED")
    except ValueError:return refuse("ROOTED_SPARSE_CERTIFICATE_REFUSED")
    if not variants:return refuse("AFFINE_PACKED_PROGRAM_LIMIT")
    ranks=load_inventory()
    if not ranks or len(ranks)>128:return refuse("AFFINE_RANK_COUNT_UNSUPPORTED")
    if len(ranks)>1 and (not compact_allowed or capabilities.get("segmented_packet_transport_v1") is not True):
        return refuse("AFFINE_COMPACT_TRANSPORT_UNAVAILABLE")
    budget=min(_dense_rank_budgets(ranks));opts={"shards":1}
    if len(ranks)>1:opts["transport"]="compact"
    wire=canonical(proof);arms=[];geometry={}
    for reduced,use_sparse,g in sorted(variants,key=lambda x:x[2]["native_generator_bytes"]):
        if g["native_generator_bytes"]>budget:continue
        workers=WorkerPlan(affine_packed=adapter,affine_packed_expected=proof["program_digest"],
            affine_sparse_rows="1" if use_sparse else None,reduce_generators="1" if reduced else None)
        recipe=PackedAffineHashRecipe(adapter,wire,save_all_states,reduced=reduced,sparse_rows=use_sparse)
        arms.append(TraversalArm(TraversalMemory("segmented24","batch","CERTIFIED_PACKED_ROOTED_SPARSE",opts,workers),preset,recipe=recipe))
        geometry[recipe.candidate]=g
    if not arms:return refuse("AFFINE_PACKED_PROGRAM_DEVICE_MEMORY")
    primary=arms[0]
    if diagnostics is not None:diagnostics.update(status="CANDIDATE",candidate=primary.recipe.candidate,
        coordinate_certificate=proof,**geometry[primary.recipe.candidate])
    return replace(primary,alternatives=tuple(arms[1:]))


def automatic_packed_affine_hash(graph, preset, capabilities, env, options, load_inventory, *,
                                 adapter, compact_allowed=False, save_all_states=False,
                                 diagnostics=None, deadline=None, semantic_cache=None):
    if adapter in ("matrix-rooted-sparse","matrix-rooted-synchrony","matrix-rooted-ideal","matrix-rooted-synchrony-ideal"):
        return _automatic_rooted_sparse_hash(graph,preset,capabilities,env,options,load_inventory,
            adapter=adapter,compact_allowed=compact_allowed,save_all_states=save_all_states,diagnostics=diagnostics,deadline=deadline,semantic_cache=semantic_cache)
    def reject(reason, *, status="EXCLUDED", **details):
        if diagnostics is not None:
            diagnostics.update(status=status, reason=reason, **details)
        return None
    if (options or explicit_frontier_environment(env)
            or _explicit_dense_coordinate_action(env)
            or any(key in env for key in (DENSE_AFFINE_ENV, DENSE_AFFINE_LAYOUT_ENV,
                                          PACKED_AFFINE_ENV, PACKED_AFFINE_EXPECTED_ENV))
            or env.get("MGBFS_DENSE_PRODUCT_RANK") == "1"):
        return reject("EXPLICIT_CONFIGURATION")
    if graph.action_kind != ("matrix" if adapter in ("matrix", "matrix-structural", "matrix-residue") else "permutation"):
        return reject("AFFINE_PHYSICAL_ACTION_UNSUPPORTED")
    needed = [PACKED_AFFINE_ABI, PACKED_AFFINE_OUTPUT_ABI]
    if adapter == "matrix-structural":
        needed.append(PACKED_AFFINE_STRUCTURAL_ABI)
    if adapter == "matrix-residue":
        needed.append(PACKED_RESIDUE_ABI)
    if save_all_states:
        needed.extend((PACKED_AFFINE_ARCHIVE_ABI, "graph_save_all_states_v1"))
    if not all(capabilities.get(feature) is True for feature in needed):
        return reject("AFFINE_PACKED_NATIVE_ABI_UNAVAILABLE")
    if not bounded_hash_available(capabilities, env):
        return reject("AFFINE_PACKED_REQUIRES_BATCH")
    from .affine_coordinates import AffineBudgetExceeded
    from .affine_packed import (certificate, canonical, key_byte_width, native_program_floor,
                               native_geometry_for_coordinates, packed_native_limits, PACKED_SHARED_OUTPUT_ABI,
                               PACKED_GENERATOR_REDUCTION_ABI, PACKED_SPARSE_ROWS_ABI, PACKED_SPARSE_ROWS_LAYOUT,
                               reduced_route_labels)
    try:
        key_limit,rank_limit,program_limit=packed_native_limits(capabilities)
        if adapter == "matrix-residue":
            # Packed keys need no scalar rank. Ignore cached dense u64 refusals.
            from .matrix_residue import compile_matrix_residue
            from .affine_semantic_cache import active_scope
            scope=active_scope()
            extended=capabilities.get(PACKED_ROOTED_BOX_ABI) is True
            key=scope.key(graph,"matrix-residue-packed-extended" if extended else "matrix-residue-packed",
                          capabilities) if scope is not None else None
            if key is not None and key in scope.values:
                coordinates,_=scope.values[key]
            else:
                coordinates = compile_matrix_residue(
                    graph, deadline=deadline, packed=True,packed_extended=extended,
                    maximum_work=_legacy_compile_limit(adapter, capabilities))
                if (key is not None and coordinates is not None and
                        (deadline is None or monotonic()<deadline)):
                    scope.values[key]=(coordinates,None)
            bridge = None
        else:
            coordinates, bridge = _compile_affine_semantics(graph, adapter, capabilities, env, deadline, semantic_cache)
        if coordinates is None:
            return reject("NO_NATIVE_AFFINE_HULL_CERTIFICATE")
        width = key_byte_width(coordinates)
        if width > key_limit:
            return reject("AFFINE_PACKED_KEY_BYTES_LIMIT", key_bytes=width, supported=key_limit)
        if len(coordinates.basis)>rank_limit:
            return reject("AFFINE_PACKED_RANK_DIGITS_LIMIT",rank_digits=len(coordinates.basis),supported=rank_limit)
        floor = native_program_floor(graph, coordinates)
        shared = capabilities.get(PACKED_SHARED_OUTPUT_ABI) is True
        sparse_rows=shared and capabilities.get(PACKED_SPARSE_ROWS_ABI) is True
        variants = {}
        reduction = capabilities.get(PACKED_GENERATOR_REDUCTION_ABI) is True and graph.generator_count > 1
        labels = None
        if reduction:
            def check():
                if deadline is not None and monotonic()>=deadline:
                    raise AffineBudgetExceeded("AFFINE_COMPILE_DEADLINE")
            labels = reduced_route_labels(coordinates.move_linear,coordinates.move_deltas,check=check)
            if len(labels)==graph.generator_count:
                labels=None
        if program_limit is None or floor<=program_limit:
            variants[False]=native_geometry_for_coordinates(graph,coordinates,bridge=bridge,
                deadline=deadline,shared_output=shared,allow_sparse_rows=sparse_rows)
        if labels is not None and (program_limit is None or native_program_floor(
                graph, coordinates, generators=len(labels))<=program_limit):
            # Same certified decoder and output slab. If the original
            # descriptor has already been counted, change only its exact
            # transition arrays rather than compiling the inverse twice.
            if False in variants:
                from .affine_packed import _select_program_geometry,_transition_geometry
                base = variants[False]
                nnz,changed=_transition_geometry(len(coordinates.basis),len(labels),
                    [coordinates.move_linear[label] for label in labels],
                    [coordinates.move_deltas[label] for label in labels],check=check)
                size,layout=_select_program_geometry(len(coordinates.basis),len(labels),graph.state_elements,nnz,changed,
                    base["decode_nnz"],base["table_entries"],allow_sparse_rows=sparse_rows)
                variants[True]=dict({k:v for k,v in base.items() if k not in (
                    "transition_layout","transition_rows","proof_full_program_bytes")},native_program_bytes=size,
                    native_generator_bytes=base["native_generator_bytes"]-base["native_program_bytes"]+size,
                    transition_nnz=nnz,route_labels=labels,**layout)
            else:
                variants[True]=native_geometry_for_coordinates(graph,coordinates,bridge=bridge,
                    deadline=deadline,shared_output=shared,reduced=True,allow_sparse_rows=sparse_rows)
        if not variants:
            lower=native_program_floor(graph,coordinates,generators=len(labels)) if labels else floor
            return reject("AFFINE_PACKED_PROGRAM_LIMIT",native_program_minimum_bytes=lower,
                          supported_program_bytes=program_limit,key_bytes=width)
        geometry=min(variants.values(),key=lambda v:v["native_generator_bytes"])
        variants={mode:g for mode,g in variants.items() if program_limit is None or (
            g["native_program_bytes"]<=program_limit and g.get("proof_full_program_bytes",g["native_program_bytes"])<=program_limit)}
        if not variants:
            return reject("AFFINE_PACKED_PROGRAM_LIMIT",supported_program_bytes=program_limit,
                          key_bytes=width,**geometry)
    except AffineBudgetExceeded as error:
        return reject(str(error), status="ANALYSIS_UNVERIFIED",
                      **_affine_resource_refusal(error, adapter, capabilities))
    except ValueError as error:
        return reject("AFFINE_PACKED_CERTIFICATE_REFUSED", detail=str(error))
    ranks = load_inventory()
    if not ranks or not 1 <= len(ranks) <= 128:
        return reject("AFFINE_RANK_COUNT_UNSUPPORTED")
    if len(ranks) > 1 and (not compact_allowed or capabilities.get("segmented_packet_transport_v1") is not True):
        return reject("AFFINE_COMPACT_TRANSPORT_UNAVAILABLE")
    budget=min(_dense_rank_budgets(ranks))
    variants={mode:g for mode,g in variants.items() if g["native_generator_bytes"]<=budget}
    if not variants:
        return reject("AFFINE_PACKED_PROGRAM_DEVICE_MEMORY",key_bytes=width,**geometry)
    if deadline is not None and monotonic()>=deadline:
        return reject("AFFINE_COMPILE_DEADLINE",status="ANALYSIS_UNVERIFIED")
    try:
        proof=certificate(graph,coordinates,bridge=bridge)
    except ValueError as error:
        return reject("AFFINE_PACKED_CERTIFICATE_REFUSED",detail=str(error))
    if deadline is not None and monotonic()>=deadline:
        return reject("AFFINE_COMPILE_DEADLINE",status="ANALYSIS_UNVERIFIED")
    options = {"shards": 1}
    if len(ranks) > 1:
        options["transport"] = "compact"
    # Offer both executable plans when possible: fewer labelled routes
    # prove smaller immutable storage/work, not a measured speedup.
    arms=[]
    arm_geometry={}
    wire=canonical(proof)
    for reduced,geometry in sorted(variants.items(),reverse=True):
        layouts=[geometry]
        if geometry.get("transition_layout")==PACKED_SPARSE_ROWS_LAYOUT:
            # A strict memory improvement is not a measured speed win.
            # Retain the ordinary exact layout if it also fits; the existing
            # full-cost comparison can decide whether a real pilot is useful.
            full=geometry["proof_full_program_bytes"]
            full_generator=geometry["native_generator_bytes"]-geometry["native_program_bytes"]+full
            if full_generator<=budget:
                layouts.append(dict({k:v for k,v in geometry.items() if k not in (
                    "transition_layout","transition_rows","proof_full_program_bytes")},
                    native_program_bytes=full,native_generator_bytes=full_generator))
        for layout in layouts:
            use_sparse=layout.get("transition_layout")==PACKED_SPARSE_ROWS_LAYOUT
            workers=WorkerPlan(affine_packed=adapter,affine_packed_expected=proof["program_digest"],
                               affine_sparse_rows="1" if use_sparse else None,reduce_generators="1" if reduced else None)
            recipe=PackedAffineHashRecipe(adapter,wire,save_all_states,reduced=reduced,sparse_rows=use_sparse)
            memory=TraversalMemory("segmented24","batch","CERTIFIED_PACKED_AFFINE_HASH",options,workers)
            arms.append(TraversalArm(memory,preset,recipe=recipe))
            arm_geometry[recipe.candidate]=layout
    primary=arms[0]
    if diagnostics is not None:
        diagnostics.update(status="CANDIDATE", resident_state_bytes=1, resident_elements=proof["key_bytes"],
            source_state_elements=graph.state_elements, scalar_rank_domain=None,
            hull_prime=None if adapter == "matrix-residue" else proof["prime"], modulus=proof["prime"], hull_dimension=len(coordinates.basis),
            reached_capacity="GUARDED_HASH_NATIVE_ADMISSION", coordinate_certificate=proof,
            **arm_geometry[primary.recipe.candidate])
        diagnostics["candidate"]=primary.recipe.candidate
        diagnostics["other_admissible_variants"]=[arm.recipe.candidate for arm in arms[1:]]
        diagnostics["alternative_geometry"]={arm.recipe.candidate:arm_geometry[arm.recipe.candidate] for arm in arms[1:]}
        if bridge is not None:
            diagnostics["canonical_control_exclusion"] = bridge.canonical_exclusion
    return replace(primary,alternatives=tuple(arms[1:]))


def _coordinate_dense_catalog(graph, preset, codec, coordinates, capabilities, env, ranks, *,
                              direct, save_all_states, diagnostics=None,
                              storage_refusal="COORDINATE_STORAGE_EXCEEDS_RANK_VRAM", certificate=None,
                              request=None, proposal=None, metadata_bytes=0, compilation=None,
                              rank_nodes=None, check=None):
    """Compose already certified/negotiated coordinates with executable native operators.

    This is not a recognizer: its caller must establish the exact coordinate
    domain and the negotiated ABI before offering any recipe to this catalog.
    Compulsory storage is a lower-bound screen; native admission remains final.
    """
    if capabilities.get(codec.capability) is not True:
        if diagnostics is not None:
            diagnostics.update(status="EXCLUDED", reason="COORDINATE_NATIVE_ABI_UNAVAILABLE")
        return None
    world = len(ranks)
    local = world == 1
    interval_layout = codec in _AFFINE_INTERVAL_LAYOUTS.values()
    interval_color = capabilities.get(BITMAP_MIXED_INTERVAL_COLOR_ABI) is True
    budgets = _dense_rank_budgets(ranks)
    root_owner = coordinates.encode(graph.start) % world
    owners = list(range(world))
    owners[0], owners[root_owner] = owners[root_owner], owners[0]
    whole, extra = divmod(coordinates.domain, world)
    owner_rows = [whole + (owner < extra) for owner in owners]
    planes = [24 * max(1, (rows + 63) // 64) for rows in owner_rows]
    # One cyclic owner expands at most its own rows per layer. A single
    # destination shard can receive *all* of that source's labeled edges.
    # Splitting this bound by world would force replay on skewed layers.
    source_edges = max(owner_rows) * graph.generator_count
    # Compact producers use signed row indices with a reserved sentinel.
    # Their recipient queue cannot exceed ceil(max native rows / world)
    # or the one-parent minimum. The initial resource plan may be narrower.
    queue_ceiling = max(graph.generator_count, ((1 << 31) - 2 + world - 1) // world)
    options = {
        "bitmap_frontier": "dense", "bitmap_pack4": False,
        "bitmap_owner_layout": "cyclic", "bitmap_owner_page": 0, "shards": 1,
    }
    if not local:
        options["transport"] = "compact"
    workers = WorkerPlan(
        **{codec.worker_field: codec.worker_value},
        direct_rank="1" if direct else "0", adjacent_rank="0", xor_pull="0",
        local_direct_rank="1" if local else None,
    )
    memory = TraversalMemory("permutation_bitmap", "atomic", codec.selection_reason, options, workers)
    templates = {key: replace(template, certificate=certificate, request=request, proposal=proposal,
                              compilation=compilation)
                 for key, template in coordinate_dense_recipes(codec).items()
                 if template.route_geometry == "requested"}
    recipe = replace(templates[codec.candidate],
                     generation="direct" if direct else "materialized", logical_owners=tuple(owners))
    # Explicit binary/direct requests cannot be materialized or silently run the
    # old tagged program; the binary program is an independent executable arm.
    legacy_allowed = not any(env.get(key) == "1" for key in (
        DENSE_AFFINE_BINARY_ENV, DENSE_AFFINE_SPARSE_ENV)) and (
        direct or not interval_layout and not local and env.get("MGBFS_DENSE_PRODUCT_RANK") != "1")
    # A model proposes Q. Repartitioning and locality can change for all
    # generators, independently of the objective that produced that Q.
    raw = [(recipe, recipe.lower(memory))] if legacy_allowed else []
    unavailable = {}
    if (DENSE_PHASE_INTERVAL_ARM in templates and legacy_allowed and direct and not local
            and not save_all_states and capabilities.get(BITMAP_MIXED_INTERVAL_ABI) is True):
        from .owner_layout_evidence import _balanced_interval_owner, mixed_interval_available

        # Use the actual compressed rank space, including dependent cycles.
        # A sampled cut cannot exclude a distinct physical owner map.
        try:
            available = mixed_interval_available(coordinates, graph, world, rank_nodes=rank_nodes, check=check)
        except _CoordinateAnalysisExpired:
            available = False
            unavailable[DENSE_PHASE_INTERVAL_ARM] = {
                "status": "ANALYSIS_UNVERIFIED", "reason": "PHASE_OWNER_ANALYSIS_DEADLINE",
            }
        if available:
            seed = _balanced_interval_owner(coordinates.encode(graph.start), coordinates.domain, world)
            interval_owners = list(range(world))
            interval_owners[0], interval_owners[seed] = interval_owners[seed], 0
            interval = replace(templates[DENSE_PHASE_INTERVAL_ARM], logical_owners=tuple(interval_owners),
                               proposal=dict(model_target="MIXED_RANK_OWNER_MAP",
                                             actual_generation="MIXED_PHASE_PUSH"))
            raw.append((interval, interval.lower(memory)))
    programs, generation_exclusions = _affine_generation_catalog(codec, certificate, capabilities, env)
    barriers = {}
    if codec.canonical_candidate is not None:
        canonical = certificate["layout"]["canonical"]
        barriers = {op: affine_program_barrier(op, canonical, program) for op, program in programs.items()}
    for template in templates.values():
        if template.operator is None or not interval_layout and template.owner_layout != "cyclic":
            continue
        program = programs.get(template.operator)
        if program is None:
            unavailable[template.candidate] = generation_exclusions[template.operator]
            continue
        if interval_layout and not program["mixed_rank_action"]:
            unavailable[template.candidate] = {"status": "EXCLUDED", "reason": "MIXED_RANK_ACTION_REQUIRED"}
            continue
        if interval_layout and not interval_color and (template.color_control or template.frontier_bits == 2):
            unavailable[template.candidate] = {"status": "EXCLUDED", "reason": "MIXED_INTERVAL_COLOR_ABI_MISSING"}
            continue
        if template.expansion == "xor-pull-auto" and not _binary_coordinate_pull_available(
                certificate, coordinates.domain, world, capabilities, env, save_all_states):
            unavailable[template.candidate] = {"status": "EXCLUDED", "reason": "BINARY_XOR_PULL_UNAVAILABLE"}
            continue
        grouping = None
        if template.grouped_pull:
            grouping = affine_binary_pull_groups(certificate, world)
            if (capabilities.get("bitmap_dense_xor_grouped_pull_v1") is not True
                    or "MGBFS_DENSE_XOR_PULL_GROUPED" in env
                    or min(owner_rows) < 2048 or grouping is None):
                unavailable[template.candidate] = {"status": "EXCLUDED", "reason": "BINARY_GROUPED_PULL_UNAVAILABLE"}
                continue
        if (barrier := barriers.get(template.operator)) is not None and template.expansion == "push":
            standalone = DENSE_COORDINATE_RECIPES[template.candidate + "_standalone"]
            unavailable[template.candidate] = dict(status="EXCLUDED", reason=barrier["reason"],
                                                   canonical_control=template.coordinate_control,
                                                   standalone_candidate=standalone.candidate)
            template = replace(standalone, certificate=certificate, request=request, compilation=compilation,
                               proposal=dict(proposal, canonical_program_barrier=barrier,
                                             requires_matched_canonical_pilot=False,
                                             measured_speed_status="UNVERIFIED"))
        plan = replace(template, logical_owners=tuple(owners), operator_certificate=program,
                       pull_grouping=grouping)
        candidate = plan.lower(memory)
        if plan.color_control or plan.frontier_bits == 2:
            colored = _dense_color_arms(
                graph, candidate, coordinates.domain, RankedDenseArm(candidate, coordinates.domain),
                capabilities, env, world, save_all_states=save_all_states,
            )
            if not colored:
                unavailable[plan.candidate] = {
                    "status": "EXCLUDED", "reason": ("COLOR_STATE_ARCHIVE_UNAVAILABLE"
                        if not _dense_color_archive_allowed(capabilities, world, save_all_states)
                        else "COLOR_PUSH_NATIVE_PLAN_UNAVAILABLE"),
                }
                continue
            candidate = plan.lower(colored[DENSE_COLOR_CONTROL].memory)
        raw.append((plan, candidate))
    if (legacy_allowed and direct and not local and env.get("MGBFS_DENSE_PRODUCT_RANK") != "1"
            and f"{codec.candidate}_materialized" in templates):
        materialized = templates[f"{codec.candidate}_materialized"]
        raw.append((replace(materialized, logical_owners=tuple(owners)), materialized.lower(memory)))
    colors = (_dense_color_arms(graph, memory, coordinates.domain, RankedDenseArm(memory, coordinates.domain),
                                capabilities, env, world, save_all_states=save_all_states)
              if legacy_allowed and direct and any(t.frontier_bits == 2 for t in templates.values()) else {})
    if colors:
        for template in templates.values():
            if (template.operator is None and (template.color_control or template.frontier_bits == 2)
                    and (template.owner_layout == "cyclic" or interval_layout and interval_color)):
                colored = template.lower(colors[DENSE_COLOR_CONTROL].memory)
                raw.append((replace(template, logical_owners=tuple(owners)), colored))
    else:
        reason = ("COLOR_STATE_ARCHIVE_UNAVAILABLE" if not _dense_color_archive_allowed(
                      capabilities, world, save_all_states) else
                  "COLOR_DIRECT_RANK_UNAVAILABLE" if not direct else "COLOR_PUSH_NATIVE_PLAN_UNAVAILABLE")
        unavailable.update((plan.candidate, {"status": "EXCLUDED", "reason": reason})
                           for plan in templates.values()
                           if plan.operator is None and (plan.color_control or plan.frontier_bits == 2))
    materialized_key = f"{codec.candidate}_materialized"
    if materialized_key in templates and not any(plan.candidate == materialized_key for plan, _ in raw):
        unavailable[materialized_key] = {
            "status": "EXCLUDED", "reason": ("LOCAL_MATERIALIZED_COORDINATES_UNSUPPORTED" if local else
                                                "EXPLICIT_DIRECT_RANK" if direct else "DUPLICATE_PRIMARY_RECIPE"),
        }
    if (codec in AFFINE_NATIVE_COORDINATES
            and _affine_interval_available(coordinates, graph, capabilities, env, world, save_all_states)):
        from .owner_layout_evidence import affine_owner_bounds

        # Keep the native proof and prefer no new probe if analysis expires.
        try:
            forecast = affine_owner_bounds(certificate, world, rank_nodes=rank_nodes, check=check)
        except _CoordinateAnalysisExpired:
            forecast = None
        if diagnostics is not None:
            diagnostics["affine_owner_bounds"] = forecast
        # "qualifies" proves a full-coordinate-domain traffic advantage.
        # Failure to prove it does not establish performance dominance.
        if forecast:
            for control, _ in tuple(raw):
                key = control.candidate + "_interval"
                program = control.operator_certificate
                if (key not in templates or control.generation != "direct"
                        or program is not None and program.get("mixed_rank_action") is not True):
                    continue
                # The affine origin has certified ordinal 0 on both maps.
                if not interval_color and (control.color_control or control.frontier_bits == 2):
                    unavailable[key] = {"status": "EXCLUDED", "reason": "MIXED_INTERVAL_COLOR_ABI_MISSING"}
                    continue
                plan = replace(templates[key], logical_owners=control.logical_owners, operator_certificate=program,
                               proposal=dict(model_target="AFFINE_INTERVAL_CROSSINGS",
                                             bounds=forecast, model_status="SCHEDULING_ONLY",
                                             actual_generation=program["mode"] if program else "MIXED_AFFINE_PUSH"))
                raw.append((plan, plan.lower(memory)))
    if preset == "maxmemory":
        # A storage preset must not force every exact coordinate program onto
        # the small-capacity route queue. Reuse its certified semantic program
        # and let live native admission compare both complete working sets.
        raw += [(_normal_geometry_recipe(plan), candidate) for plan, candidate in raw]
        for key, reason in tuple(unavailable.items()):
            normal = dict(reason)
            if "standalone_candidate" in normal:
                normal["standalone_candidate"] += "_normal_geometry"
                normal["canonical_control"] += "_normal_geometry"
            unavailable[key + "_normal_geometry"] = normal
    plans, refused = [], unavailable
    for plan, candidate in raw:
        # A different logical seed can place the extra rounded word on a
        # different physical GPU. Charge it before live native admission.
        owner_rows = [whole + (owner < extra) for owner in plan.logical_owners]
        # The binary program can fit when the full tagged program cannot. Its
        # own resident bytes still precede the color-index choice; optional
        # Remaining context/scratch are charged by mandatory live admission.
        fixed_bytes = metadata_bytes
        if plan.operator_certificate is not None:
            fixed_bytes += plan.operator_certificate["program_bytes"]
        elif plan.coordinates.generation_operators and plan.generation == "direct":
            # Canonical and transformed unflagged affine direct plans run the
            # full tagged table. Materialized execution carries no such table.
            fixed_bytes += affine_tagged_program_bytes(certificate)
        archive_bytes = ([(item or {}).get("scratch_bytes", 0)
                          for item in dense_archive_layout(graph.state_elements, owner_rows)]
                         if save_all_states else [0] * world)
        if plan.pull_grouping is not None:
            fixed_bytes += plan.pull_grouping[2]
        if plan.frontier_bits == 2:
            floor = _dense_color_storage_floor(
                owner_rows, [max(0, budget - fixed_bytes) for budget in budgets], capabilities,
                archive_bytes=archive_bytes)
            if floor is not None:
                _, minimum, prefix = floor
                candidate = replace(candidate, workers=replace(candidate.workers, dense_prefix=prefix))
            else:
                minimum = [8 * max(1, (rows + 31) // 32) + 8 * ((rows + 511) // 512 + 1)
                           for rows in owner_rows]
                minimum = [size + output for size, output in zip(minimum, archive_bytes)]
        else:
            minimum = [24 * max(1, (rows + 63) // 64) + output
                       for rows, output in zip(owner_rows, archive_bytes)]
        minimum = [size + fixed_bytes for size in minimum]
        if any(size > budget for size, budget in zip(minimum, budgets)) or plan.frontier_bits == 2 and floor is None:
            refused[plan.candidate] = {
                "status": "CAPACITY_SCREEN_REFUSED",
                "reason": ("THREE_PLANE_STORAGE_EXCEEDS_RANK_VRAM" if plan.frontier_bits == 3
                           else "TWO_BIT_STORAGE_AND_INDEX_EXCEED_RANK_VRAM"),
                "minimum_storage_bytes_by_rank": minimum, "available_bytes_by_rank": budgets,
                "logical_owners": owners,
            }
        else:
            route_preset = "balanced" if plan.route_geometry == "balanced" else preset
            if (route_preset == "balanced" and 0 < source_edges < queue_ceiling
                    and "MGBFS_SEGMENT_QUEUE_CAP" not in env):
                # The resident runtime takes min(native queue, queue_capacity)
                # and sizes the producer accordingly. A fixed _batch could
                # instead grow a smaller native admission. Leave maxmemory's
                # implicit queue and its marker intact.
                candidate = replace(candidate, launch_options=dict(
                    candidate.launch_options, queue_capacity=source_edges,
                ))
            plans.append(TraversalArm(candidate, route_preset, coordinates.domain, recipe=plan))
    if diagnostics is not None:
        diagnostics.update(plans_excluded=refused)
    if not plans:
        if diagnostics is not None:
            diagnostics.update(status="EXCLUDED", reason=storage_refusal, rank_domain=coordinates.domain,
                               plane_bytes_by_rank=planes, available_bytes_by_rank=budgets)
        return None
    preferred = replace(plans[0], alternatives=tuple(plans[1:]))
    if diagnostics is not None:
        diagnostics.update(status="CANDIDATE", reason=memory.reason, rank_domain=coordinates.domain,
                           plane_bytes_by_rank=planes, direct_rank=direct, native_admission_required=True,
                           candidate_recipes={plan.recipe.candidate: plan.recipe.evidence() for plan in plans})
    return preferred


def dense_product_candidate(graph, candidate, domain, capabilities, env, *, compact_allowed, save_all_states,
                            local=False):
    """Compile a direct rank arm independently of the ordinary Dense layout."""
    archive_abi = LOCAL_DIRECT_ARCHIVE_ABI if local else "bitmap_dense_product_archive_v1"
    if ((save_all_states and capabilities.get(archive_abi) is not True)
            or candidate.reason == "CERTIFIED_XOR_SPAN_STORAGE"
            or not local and (not compact_allowed or capabilities.get("segmented_packet_transport_v1") is not True)
            or capabilities.get("bitmap_dense_product_rank_v1") is not True
            or env.get("MGBFS_DENSE_PRODUCT_RANK", "auto") != "auto"
            or env.get("MGBFS_DENSE_ADJACENT_RANK", "auto") == "1"):
        return None
    orbit = _native_xor_orbit(graph, capabilities)
    if orbit is None:
        from .permutation_coordinates import PermutationCoordinates

        if (capabilities.get("bitmap_dense_mixed_rank_v1") is not True
                or mixed_rank_requires_wide_abi(graph) and capabilities.get(BITMAP_MIXED_WIDE_ABI) is not True):
            return None
        coordinates = PermutationCoordinates.compile(graph)
        if coordinates.domain != domain or coordinates.rank_transition_words() is None:
            return None
    elif not _native_xor_state_supported(graph, capabilities):
        return None
    compressed = (orbit is not None and orbit.domain < domain
                  and capabilities.get("bitmap_dense_xor_span_v1") is True
                  and env.get("MGBFS_DENSE_XOR_SPAN") != "0")
    options = dict(candidate.launch_options, bitmap_owner_layout="cyclic")
    if not local:
        options["transport"] = "compact"
    workers = replace(candidate.workers, direct_rank="1", local_direct_rank="1" if local else None)
    direct = replace(candidate, launch_options=options, workers=workers)
    return direct, orbit.domain if compressed else domain


def _weighted_dense_candidate(graph, domain, budgets, capabilities, env):
    if (not 2 <= len(budgets) <= min(128, domain)
            or min(budgets) < 24 or sum(budget // 24 * 64 for budget in budgets) < domain):
        return None
    # Bare three-plane storage is only a necessary condition. The native
    # planner pins the cuts after reserving the actual fixed workspace.
    base = TraversalMemory("permutation_bitmap", "atomic", "WEIGHTED_DENSE_CAPACITY_CANDIDATE", {
        "bitmap_frontier": "dense", "bitmap_owner_page": 0, "bitmap_pack4": False, "shards": 1,
    })
    if (capabilities.get(BITMAP_WEIGHTED_ADJACENT_ABI) is True
            and env.get("MGBFS_DENSE_ADJACENT_RANK", "auto") in ("auto", "1")
            and env.get("MGBFS_DENSE_PRODUCT_RANK", "auto") in ("auto", "0")
            and graph.generator_count == graph.state_elements - 1):
        from .owner_layout_evidence import has_relative_order_certificate

        if has_relative_order_certificate(graph):
            options = dict(base.launch_options, bitmap_owner_layout="cyclic", transport="compact")
            workers = replace(base.workers, direct_rank="0", adjacent_rank="1", xor_pull="0",
                              dense_weighted_interval="1")
            return replace(base, launch_options=options, workers=workers)
    if (capabilities.get(BITMAP_WEIGHTED_INTERVAL_ABI) is True
            and _native_xor_orbit(graph, capabilities) is None):
        product = dense_product_candidate(graph, base, domain, capabilities, env,
                                          compact_allowed=True, save_all_states=False)
        if product is not None:
            memory, _ = product
            return replace(memory, workers=replace(memory.workers, dense_weighted_interval="1",
                                                   adjacent_rank="0", xor_pull="0"))
    degree = graph.state_elements
    if (capabilities.get(BITMAP_WEIGHTED_ORDINAL_ABI) is True
            and env.get("MGBFS_DENSE_ADJACENT_RANK", "auto") in ("auto", "0")
            and env.get("MGBFS_DENSE_PRODUCT_RANK", "auto") in ("auto", "0")
            and 2 <= degree <= 16 and sorted(graph.start) == list(range(degree))
            and bitmap_domain(graph, position_orbits=True) == bitmap_domain(graph) == domain):
        options = dict(base.launch_options, bitmap_owner_layout="cyclic", transport="compact")
        workers = replace(base.workers, direct_rank="0", adjacent_rank="0", xor_pull="0",
                          dense_weighted_interval="1", dense_weighted_ordinal="1")
        return replace(base, launch_options=options, workers=workers)
    return None


def weighted_interval_action(env):
    if env.get(WEIGHTED_ROTATION_ENV) == "1":
        return "rotation"
    if env.get(WEIGHTED_ORDINAL_ENV) == "1":
        return "ordinal"
    if env.get("MGBFS_DENSE_ADJACENT_RANK") == "1":
        return "adjacent"
    return "mixed"


def weighted_generation_requested(env):
    if env.get(WEIGHTED_INTERVAL_ENV) != "1":
        return False
    value = env.get("MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS", "0")
    if value == "auto":
        return True
    digits = value.removeprefix("+")
    if not digits.isascii() or not digits.isdecimal():
        raise ValueError("BITMAP_WEIGHTED_GENERATION_TRANSFER_ROWS")
    digits = digits.lstrip("0") or "0"
    if len(digits) > 10 or int(digits) >= 1 << 32:
        raise ValueError("BITMAP_WEIGHTED_GENERATION_TRANSFER_ROWS")
    return digits != "0"


def weighted_rotation_max_degree(capabilities, *, multiset=False):
    if multiset:
        degree = capabilities.get(BITMAP_WEIGHTED_ROTATION_MULTISET_MAX_DEGREE, 0)
    elif capabilities.get(BITMAP_WEIGHTED_ROTATION_ABI) is True:
        degree = capabilities.get(BITMAP_WEIGHTED_ROTATION_MAX_DEGREE, 13)
    else:
        degree = 0
    return degree if type(degree) is int and 3 <= degree <= 16 else 0


def valid_weighted_rotation_geometry(rotation, ends):
    """Validate the exact native codec and whole-orbit cuts before binding a plan."""
    if not isinstance(rotation, dict):
        return False
    codec = rotation.get("codec")
    degree = rotation.get("phases_per_orbit")
    even = rotation.get("even_domain")
    coordinates = rotation.get("coordinates")
    if (type(degree) is not int or not 3 <= degree <= 16 or type(even) is not bool
            or (even and degree % 2 == 0) or not isinstance(coordinates, list)
            or len(coordinates) != degree or any(type(i) is not int for i in coordinates)
            or set(coordinates) != set(range(degree))):
        return False
    if codec == "cyclic-anchored-v1":
        rings = factorial(degree - 1) // (2 if even else 1)
    elif codec == "cyclic-anchored-multiset-v1":
        counts = rotation.get("tail_counts")
        if (even or not isinstance(counts, list) or not 1 <= len(counts) < degree - 1
                or any(type(count) is not int or count <= 0 for count in counts)
                or sum(counts) != degree - 1):
            return False
        rings = factorial(degree - 1) // prod(map(factorial, counts))
    else:
        return False
    return (type(rotation.get("orbit_count")) is int and rotation["orbit_count"] == rings
            and isinstance(ends, list) and 2 <= len(ends) <= 128
            and all(type(end) is int and end > 0 and end % degree == 0 for end in ends)
            and all(left < right for left, right in zip(ends, ends[1:]))
            and ends[-1] == degree * rings)


def weighted_rotation_admitted(plan, world, graph, *, multiset=None):
    from .orbit_actions import discover_cyclic_orbit

    ends = plan.get("weighted_dense_owner_ends")
    rotation = plan.get("bitmap_rotation_rank")
    if (not isinstance(ends, list) or len(ends) != world
            or not valid_weighted_rotation_geometry(rotation, ends)
            or rotation["phases_per_orbit"] != graph.state_elements):
        return False
    # Older installed executors return their original coordinates. Preserve
    # the exact binding for either negotiated descriptor, including the seed.
    for legacy in (False, True):
        orbit = discover_cyclic_orbit(graph, legacy=legacy)
        if (orbit is not None and (multiset is None or orbit.multiset == multiset)
                and rotation == orbit.describe()):
            return True
    return False


@dataclass(frozen=True)
class RankedDenseArm:
    memory: "TraversalMemory"
    domain: int


CYCLIC_ADJACENT_PREFILTER_ARM = "ranked_dense_adjacent_prefilter"
DENSE_GENERATION_ARM = "ranked_dense_generation_adaptive"
DENSE_OWNER_ARM = "ranked_dense_adaptive"
DENSE_OWNER_CONTROL = "ranked_dense_adaptive_control"
DENSE_DIRECT_OWNER_ARM = "ranked_dense_direct_owner_adaptive"
DENSE_DIRECT_OWNER_CONTROL = "ranked_dense_direct_owner_control"
DENSE_DIRECT_JOINT_ARM = "ranked_dense_direct_joint_adaptive"
DENSE_DIRECT_JOINT_CONTROL = "ranked_dense_direct_joint_control"
DENSE_COLOR_ARM = "ranked_dense_colors"
DENSE_COLOR_CONTROL = "ranked_dense_colors_control"
DENSE_INTERVAL_COLOR_ARM = "ranked_dense_product_interval_colors"
DENSE_INTERVAL_COLOR_CONTROL = "ranked_dense_product_interval_colors_control"
DENSE_COLOR_CONTROLS = {
    DENSE_COLOR_ARM: DENSE_COLOR_CONTROL,
    DENSE_INTERVAL_COLOR_ARM: DENSE_INTERVAL_COLOR_CONTROL,
    **{name: recipe.control for name, recipe in DENSE_COORDINATE_RECIPES.items() if recipe.control is not None},
}
DENSE_COLOR_ARMS = frozenset((
    *DENSE_COLOR_CONTROLS, *DENSE_COLOR_CONTROLS.values(),
    *(key for key, recipe in DENSE_COORDINATE_RECIPES.items()
      if recipe.frontier_bits == 2 or recipe.color_control),
))
DENSE_MIXED_INTERVAL_ARM = "ranked_dense_product_interval"
DENSE_MIXED_INTERVAL_CONTROL = "ranked_dense_product_interval_control"
DENSE_WEIGHTED_INTERVAL_ARM = "ranked_dense_weighted_interval"
DENSE_WEIGHTED_ROTATION_ARM = "ranked_dense_weighted_rotation"
DENSE_INTERVAL_GENERATION_ARM = "ranked_dense_product_interval_generation"
DENSE_GENERATION_ARMS = frozenset((DENSE_GENERATION_ARM, DENSE_INTERVAL_GENERATION_ARM, DENSE_DIRECT_JOINT_CONTROL))


def _local_rank_options_compatible(capabilities, env, save_all_states):
    return (capabilities.get(LOCAL_DIRECT_RANK_ABI) is True
            and (not save_all_states or capabilities.get(LOCAL_DIRECT_ARCHIVE_ABI) is True)
            and not explicit_frontier_environment(env)
            and env.get("MGBFS_DENSE_XOR_PULL") in (None, "0"))


def _local_rank_candidate(graph, memory, domain, capabilities, env, *, save_all_states):
    """Compile the singleton owner-only route without requesting network exchange."""
    if not _local_rank_options_compatible(capabilities, env, save_all_states):
        return None
    product = dense_product_candidate(
        graph, memory, domain, capabilities, env, compact_allowed=False, save_all_states=save_all_states, local=True,
    )
    if product is not None:
        return product
    from .owner_layout_evidence import has_relative_order_certificate

    if (env.get("MGBFS_DENSE_ADJACENT_RANK", "auto") != "auto"
            or env.get("MGBFS_DENSE_PRODUCT_RANK", "auto") == "1"
            or graph.generator_count != graph.state_elements - 1
            or not has_relative_order_certificate(graph)):
        return None
    options = dict(memory.launch_options, bitmap_owner_layout="cyclic")
    workers = replace(memory.workers, direct_rank="0", adjacent_rank="1", local_direct_rank="1")
    return replace(memory, launch_options=options, workers=workers), domain


def _local_dense_pull_arm(graph, local, capabilities, env):
    if (local is None or local.memory.workers.direct_rank != "1"
            or "MGBFS_DENSE_XOR_PULL" in env):
        return {}
    if (local.memory.reason == "CERTIFIED_BINARY_MATRIX_RANK"
            or _native_xor_orbit(graph, capabilities) is not None):
        capability, arm, mode = "bitmap_dense_local_direct_xor_pull_v1", LOCAL_XOR_PULL_ARM, "auto"
    else:
        capability, arm, mode = "bitmap_dense_local_direct_mixed_pull_v1", LOCAL_MIXED_PULL_ARM, "mixed-auto"
    if capabilities.get(capability) is not True:
        return {}
    memory = replace(local.memory, workers=replace(local.memory.workers, xor_pull=mode))
    return {arm: RankedDenseArm(memory, local.domain)}


def ranked_dense_owner_arms(graph, candidate, domain, capabilities, inventory, nodes, *, deadline, relative_env=None):
    """Compile the qualified owner layouts for the same exact Dense workload."""
    if candidate.workers.dense_color_bits == "2":
        return {}, None
    kind = bitmap_owner_interval_kind(graph)
    if (candidate.workers.direct_rank == "1"
            or capabilities.get("bitmap_dense_rank_interval_v1") is not True
            or capabilities.get("segmented_packet_transport_v1") is not True
            or candidate.launch_options.get("transport") != "compact"
            or not candidate.launch_options.get("bitmap_pack4")
            or kind is None
            or kind == "multiset" and capabilities.get(BITMAP_MULTISET_INTERVAL_ABI) is not True):
        return {}, None
    from .owner_layout import (RELATIVE_ORDER, certified_relative_owner_plan, rank_layout_candidates,
                               relative_owner_rank_routes_compatible)

    relative_plan = (certified_relative_owner_plan(graph, len(inventory))
                     if relative_env is not None and relative_owner_rank_routes_compatible(relative_env) else None)

    owner, evidence = rank_layout_candidates(
        graph, inventory, nodes, deadline=deadline,
        cyclic_position_orbits=capabilities.get("permutation_bitmap_position_orbits_v1") is True,
        relative_order=relative_plan is not None, multiset_interval=kind == "multiset",
    )
    if owner is None:
        return {}, evidence
    arms = {}
    for index, layout in enumerate(evidence["ranked_alternatives"]):
        name = "ranked_dense_owner" if index == 0 else f"ranked_dense_owner_{index}"
        options = dict(candidate.launch_options)
        if layout == RELATIVE_ORDER:
            options.pop("bitmap_owner_layout", None)
            options["_owner_layout_plan"] = relative_plan
            arm_domain = relative_plan["plan"]["rank_domain"]
        else:
            options["bitmap_owner_layout"] = layout
            forecast = next((row for row in evidence.get("forecasts", ()) if row["option"] == layout), None)
            if kind == "multiset" and forecast is None:
                continue
            arm_domain = forecast["rank_domain"] if forecast is not None else domain
        memory = replace(candidate, launch_options=options)
        arms[name] = RankedDenseArm(memory, arm_domain)
        if (layout == RELATIVE_ORDER
                and graph.generator_count == graph.state_elements - 1
                and capabilities.get(BITMAP_RELATIVE_ADJACENT_ABI) is True
                and relative_env.get("MGBFS_DENSE_ADJACENT_RANK", "auto") == "auto"
                and relative_env.get("MGBFS_SEGMENT_DENSE_OWNER_ADAPT") != "1"
                and memory.workers.dense_owner_adaptation != "1"):
            direct = replace(memory, workers=replace(memory.workers, adjacent_rank="1"))
            arms["ranked_dense_owner_adjacent"] = RankedDenseArm(direct, arm_domain)
    return arms, evidence


def _xor_pull_workspace_fits(graph, domain, world, capabilities, env):
    exchange = env.get(DENSE_PULL_SPARSE_ENV, "auto")
    if exchange not in ("0", "1", "auto"):
        return False
    slice_bytes = ((domain // world + 63) // 64) * 8
    sparse = exchange != "0" and capabilities.get("bitmap_dense_xor_sparse_pull_v1") is True
    slices = world
    if graph.action["kind"] == "matrix":
        if slice_bytes * world <= MAX_DENSE_PULL_WORKSPACE_BYTES:
            return True
        if not sparse:
            return False
        from .permutation_coordinates import binary_matrix_rank_moves

        moves = binary_matrix_rank_moves(graph, domain)
        if moves is None:
            return False
        deltas = {move & (world - 1) for move in moves} - {0}
    else:
        orbit = _native_xor_orbit(graph, capabilities)
        if orbit is None:
            return False
        if not sparse:
            return slice_bytes * slices <= MAX_DENSE_PULL_WORKSPACE_BYTES
        # With span storage native CUDA uses descending pivot-row coordinates.
        # The CPU distance codec can use original basis generators instead.
        compressed = domain < orbit.coordinates.domain
        rows = tuple((pivot, row) for pivot, row, _ in orbit.elimination) if compressed else ()
        deltas = set()
        for move in orbit.coordinates.moves:
            remainder = sum(c.weight for c, _ in move if c.radix == 2)
            if compressed:
                code = 0
                for index, (pivot, row) in enumerate(rows[:(world - 1).bit_length()]):
                    if remainder & pivot:
                        remainder ^= row
                        code |= 1 << index
            else:
                code = remainder
            if delta := code & (world - 1):
                deltas.add(delta)
    if exchange == "1" or len(deltas) <= world // 2:
        slices = len(deltas)
    return slice_bytes * slices <= MAX_DENSE_PULL_WORKSPACE_BYTES


def _distributed_dense_xor_pull_arms(graph, product, world, capabilities, env):
    if (product is None or not 1 < world <= 128 or world & (world - 1)
            or product.domain < world or product.domain & (product.domain - 1)
            or capabilities.get("bitmap_dense_xor_pull_v1") is not True
            or "MGBFS_DENSE_XOR_PULL" in env
            or not _xor_pull_workspace_fits(graph, product.domain, world, capabilities, env)):
        return {}
    push = replace(product.memory, launch_options=dict(product.memory.launch_options, shards=1))
    hybrid = replace(push, workers=replace(push.workers, xor_pull="auto"))
    arms = {"ranked_dense_xor_pull": RankedDenseArm(hybrid, product.domain)}
    if push != product.memory:
        arms["ranked_dense_xor_push"] = RankedDenseArm(push, product.domain)
    return arms


def _mixed_pull_exchange_policy(graph, domain, world, capabilities, env) -> Literal["native", "sparse"] | None:
    """Return a viable exchange policy for the native mixed-rank Pull arm."""
    exchange = env.get(DENSE_PULL_SPARSE_ENV, "auto")
    if exchange not in ("0", "1", "auto"):
        return None
    shortest, remainder = divmod(domain, world)
    longest = shortest + bool(remainder)
    words = (shortest + 63) // 64
    if not shortest or longest * world >= 1 << 64 or words != (longest + 63) // 64:
        return None
    if remainder and capabilities.get(BITMAP_MIXED_UNEVEN_PULL_ABI) is not True:
        return None
    slice_bytes = words * 8
    if slice_bytes * world <= MAX_DENSE_PULL_WORKSPACE_BYTES:
        return "native"
    if exchange == "0" or capabilities.get("bitmap_dense_mixed_sparse_pull_v1") is not True:
        return None
    from .permutation_coordinates import PermutationCoordinates

    coordinates = PermutationCoordinates.compile(graph)
    if coordinates.domain != domain:
        return None
    peers = coordinates.predecessor_owner_peers(world)
    if peers is None or slice_bytes * len(peers) > MAX_DENSE_PULL_WORKSPACE_BYTES:
        return None
    if exchange == "1" or len(peers) <= world // 2:
        return "native"
    # Native auto would choose the oversized all-gather for this many peers.
    # Pin sparse exchange only for a certified fit and an unpinned policy.
    return "sparse" if DENSE_PULL_SPARSE_ENV not in env else None


def _cyclic_adjacent_prefilter(graph, memory, capabilities, env, world):
    if (memory.launch_options.get("transport") != "compact"
            or not memory.launch_options.get("bitmap_pack4")
            or memory.launch_options.get("bitmap_owner_layout") not in (None, "cyclic")
            or memory.launch_options.get("bitmap_owner_page") not in (None, 0)
            or any(key in env for key in BITMAP_OWNER_LAYOUT_ENV)
            or memory.workers.direct_rank == "1"
            or capabilities.get(BITMAP_RELATIVE_ADJACENT_ABI) is not True
            or env.get("MGBFS_DENSE_ADJACENT_RANK", "auto") != "auto"
            or env.get("MGBFS_DENSE_PRODUCT_RANK", "auto") not in ("auto", "0")
            or graph.state_elements < 3 or graph.generator_count != graph.state_elements - 1):
        return None
    from .owner_layout_evidence import has_relative_order_certificate

    if not has_relative_order_certificate(graph):
        return None
    if world == 2:
        # Only swaps touching the last rank digit can cross this owner
        # boundary. With monotone starts any two crossing parents of
        # a destination are on opposite sides of its BFS depth.
        ordinal = tuple(range(graph.state_elements))
        if tuple(graph.start) in (ordinal, ordinal[::-1]):
            return None
    return replace(memory, workers=replace(memory.workers, adjacent_rank="1", rank_prefilter="auto"))


def _dense_generation_arms(graph, materialized, domain, product, capabilities, env, world):
    """Offer one direct Push recipe with matched generation ownership."""
    if (not 2 <= world <= 128 or capabilities.get("bitmap_dense_generation_transfer_v1") is not True
            or capabilities.get("segmented_packet_transport_v1") is not True
            or any(key in env for key in (*BITMAP_OWNER_LAYOUT_ENV,
                                          "MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS",
                                          "MGBFS_SEGMENT_GENERATION_LINK_NS",
                                          "MGBFS_SEGMENT_TEST_DENSE_OWNER_SWAP_DEPTH"))
            or any(env.get(key) not in (None, "0") for key in (
                "MGBFS_DENSE_XOR_PULL", "MGBFS_SEGMENT_DENSE_RANK_PREFILTER",
                "MGBFS_SEGMENT_DENSE_OWNER_ADAPT",
            ))):
        return {}
    if product is not None:
        # The existing direct product arm is already Push: the native Pull
        # loaders opt in only for explicit active modes.
        memory, domain = product.memory, product.domain
    else:
        from .owner_layout_evidence import has_relative_order_certificate

        options = materialized.launch_options
        layout = options.get("bitmap_owner_layout")
        if (options.get("transport") != "compact" or not options.get("bitmap_pack4")
                or layout not in (None, "cyclic", "lex-rank-interval")
                or options.get("bitmap_owner_page") not in (None, 0)
                or capabilities.get(BITMAP_RELATIVE_ADJACENT_ABI) is not True
                or layout == "lex-rank-interval" and capabilities.get("bitmap_dense_rank_interval_v1") is not True
                or env.get("MGBFS_DENSE_ADJACENT_RANK", "auto") not in ("auto", "1")
                or env.get("MGBFS_DENSE_PRODUCT_RANK", "auto") not in ("auto", "0")
                or graph.generator_count != graph.state_elements - 1
                or not has_relative_order_certificate(graph)):
            return {}
        memory = materialized
    workers = memory.workers
    if (memory.launch_options.get("transport") != "compact"
            or memory.launch_options.get("_owner_layout_plan") is not None
            or product is not None and (
                memory.launch_options.get("bitmap_owner_layout") != "cyclic"
                or env.get("MGBFS_DENSE_PRODUCT_RANK", "auto") not in ("auto", "1")
                or env.get("MGBFS_DENSE_ADJACENT_RANK", "auto") not in ("auto", "0")
                or workers.adjacent_rank is not None
            )
            or workers.xor_pull not in (None, "0") or workers.rank_prefilter is not None
            or workers.dense_owner_adaptation not in (None, "0")
            or workers.generation_transfer is not None):
        return {}
    adaptive = replace(memory, workers=replace(workers, generation_transfer="auto",
        generation_serialized=_serialized_generation_setting(capabilities)))
    return {DENSE_GENERATION_ARM: RankedDenseArm(adaptive, domain)}


def _dense_color_archive_allowed(capabilities, world, save_all_states):
    return (not save_all_states or (
        capabilities.get(DENSE_COLOR_ARCHIVE_ABI) is True
        and capabilities.get(LOCAL_DIRECT_ARCHIVE_ABI if world == 1 else "bitmap_dense_product_archive_v1") is True
    ))


def dense_archive_layout(state_elements, owner_rows):
    """The versioned ranked archive's precharged original-i64 export tile.

    Mirrors DenseArchiveLayout: one bounded 128-KiB tile and one status u32,
    independent of frontier representation; an empty owner has no descriptor.
    This is allocated scratch, not a
    physical-peak estimate or an assertion that the archive has been written.
    """
    if type(state_elements) is not int or not 1 <= state_elements < 1 << 32:
        raise ValueError("DENSE_ARCHIVE_STATE_WIDTH")
    row_bytes = 8 * state_elements
    capacity = max(1, (128 << 10) // row_bytes)
    layouts = []
    for rows in owner_rows:
        if type(rows) is not int or rows < 0:
            raise ValueError("DENSE_ARCHIVE_OWNER_ROWS")
        chunk = min(rows, capacity)
        layouts.append(dict(mode="ranked-materialize-v1", state_elements=state_elements,
                            chunk_rows=chunk, scratch_bytes=chunk * row_bytes + 4) if rows else None)
    return layouts


def _dense_color_arms(graph, materialized, domain, product, capabilities, env, world, *, save_all_states=False):
    """Use the same direct Push recipe for both exact frontier representations."""
    local = world == 1
    if (not 1 <= world <= 128 or not _dense_color_archive_allowed(capabilities, world, save_all_states)
            or capabilities.get(DENSE_COLOR_ABI) is not True
            or (capabilities.get(DENSE_LOCAL_COLOR_ABI if local else "segmented_packet_transport_v1")
                is not True)
            or any(key in env for key in (*BITMAP_OWNER_LAYOUT_ENV, DENSE_COLOR_BITS_ENV, LOCAL_DIRECT_RANK_ENV,
                                          "MGBFS_SEGMENT_TEST_DENSE_OWNER_SWAP_DEPTH", "MGBFS_SEGMENT_MAX_RANK_STATES"))
            or env.get("MGBFS_BITMAP_DENSE_PREFIX", "flat") != "flat"
            or any(env.get(key, "0") != "0" for key in (
                "MGBFS_BITMAP_DENSE_ACTIVE_INDEX", "MGBFS_DENSE_XOR_PULL", "MGBFS_SEGMENT_DENSE_RANK_PREFILTER",
                "MGBFS_SEGMENT_DENSE_OWNER_ADAPT", "MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS",
            ))):
        return {}
    if local:
        if product is None:
            return {}
        memory, domain = product.memory, product.domain
        direct, adjacent = memory.workers.direct_rank, memory.workers.adjacent_rank
    elif product is None:
        from .owner_layout_evidence import has_relative_order_certificate

        if (capabilities.get(BITMAP_RELATIVE_ADJACENT_ABI) is not True
                or not materialized.launch_options.get("bitmap_pack4")
                or env.get("MGBFS_DENSE_ADJACENT_RANK", "auto") not in ("auto", "1")
                or env.get("MGBFS_DENSE_PRODUCT_RANK", "auto") not in ("auto", "0")
                or graph.generator_count != graph.state_elements - 1
                or not has_relative_order_certificate(graph)):
            return {}
        memory, direct, adjacent = materialized, "0", "1"
    else:
        if (env.get("MGBFS_DENSE_ADJACENT_RANK", "auto") not in ("auto", "0")
                or env.get("MGBFS_DENSE_PRODUCT_RANK", "auto") not in ("auto", "1")):
            return {}
        memory, domain, direct, adjacent = product.memory, product.domain, "1", "0"
    options = memory.launch_options
    if (domain < world
            or options.get("transport") != (None if local else "compact")
            or options.get("bitmap_owner_layout") not in (None, "cyclic")
            or options.get("bitmap_owner_page", 0) != 0
            or options.get("_owner_layout_plan") is not None):
        return {}
    whole, extra = divmod(domain, world)
    storage = _dense_color_storage_floor(
        [whole + (owner < extra) for owner in range(world)], None, capabilities,
    )
    if storage is None:
        return {}
    options = dict(options, shards=1, bitmap_owner_layout="cyclic")
    workers = replace(memory.workers, direct_rank=direct, adjacent_rank=adjacent, xor_pull="0",
                      dense_prefix=storage[2], dense_active_index="0")
    return {
        name: RankedDenseArm(replace(memory, launch_options=options, workers=replace(workers, dense_color_bits=bits)),
                             domain)
        for name, bits in ((DENSE_COLOR_CONTROL, "3"), (DENSE_COLOR_ARM, "2"))
    }


def _dense_color_storage_floor(owner_rows, budgets, capabilities, *, archive_bytes=None):
    """Pin a legal prefix and optional compulsory byte floor per physical owner.

    Template construction has no live budgets yet. Colored flat kernels accept
    at most INT_MAX tiles; their grouped ABI uses bounded u64 prefix segments
    without the u32 active-tile index. Native admission still charges scratch
    and all other peak allocations after this lower-bound screen.
    """
    arena = [8 * max(1, (rows + 31) // 32) for rows in owner_rows]
    tiles = [(rows + 511) // 512 for rows in owner_rows]
    archive_bytes = [0] * len(owner_rows) if archive_bytes is None else archive_bytes
    flat = [size + 8 * (count + 1) + output for size, count, output in zip(arena, tiles, archive_bytes)]
    if (all(count <= (1 << 31) - 1 for count in tiles)
            and (budgets is None or all(budget >= size for budget, size in zip(budgets, flat)))):
        return arena, flat, "flat"
    if capabilities.get(DENSE_GROUPED_COLOR_ABI) is True:
        grouped = [size + dense_grouped_prefix_bytes(count) + output
                   for size, count, output in zip(arena, tiles, archive_bytes)]
        if budgets is None or all(budget >= size for budget, size in zip(budgets, grouped)):
            return arena, grouped, "grouped"
    return None


def _dense_color_capacity_floor(graph, colors, domain, budgets, capabilities, *, save_all_states=False):
    """Require a physical-owner fit and certify that the three-plane control cannot fit."""
    from .owner_layout_evidence import _balanced_interval_owner
    from .permutation_coordinates import PermutationCoordinates

    world = len(budgets)
    seed = 0 if colors.domain != domain else PermutationCoordinates.compile(graph).encode(graph.start)
    if colors.memory.workers.dense_mixed_interval == "1":
        root = _balanced_interval_owner(seed, colors.domain, world)
    else:
        root = seed % world
    owners = list(range(world))
    owners[0], owners[root] = owners[root], owners[0]
    whole, extra = divmod(colors.domain, world)
    owner_rows = [whole + (owner < extra) for owner in owners]
    archive_bytes = ([(item or {}).get("scratch_bytes", 0)
                      for item in dense_archive_layout(graph.state_elements, owner_rows)]
                     if save_all_states else [0] * world)
    ordinary = [24 * max(1, (rows + 63) // 64) + output for rows, output in zip(owner_rows, archive_bytes)]
    if all(budget >= size for budget, size in zip(budgets, ordinary)):
        return None
    storage = _dense_color_storage_floor(owner_rows, budgets, capabilities, archive_bytes=archive_bytes)
    if storage is None:
        return None
    arena, floor, prefix = storage
    workers = replace(colors.memory.workers, dense_prefix=prefix)
    return replace(colors, memory=replace(colors.memory, workers=workers)), arena, floor


def _dense_color_capacity(graph, candidate, domain, capabilities, env, budgets, *, rank_nodes,
                         save_all_states=False):
    """Screen the cyclic plan and preserve a viable low-cut interval if cyclic fails."""
    world = len(budgets)
    if world == 1:
        direct = _local_rank_candidate(graph, candidate, domain, capabilities, env, save_all_states=save_all_states)
    else:
        direct = dense_product_candidate(
            graph, candidate, domain, capabilities, env, compact_allowed=True, save_all_states=save_all_states,
        )
    product = RankedDenseArm(*direct) if direct is not None else None
    cyclic = _dense_color_arms(graph, candidate, domain, product, capabilities, env, world,
                              save_all_states=save_all_states).get(DENSE_COLOR_ARM)
    if cyclic is not None:
        capacity = _dense_color_capacity_floor(graph, cyclic, domain, budgets, capabilities,
                                               save_all_states=save_all_states)
        if capacity is not None:
            return capacity
    interval = _dense_mixed_interval_arms(
        graph, product, capabilities, env, world, False, rank_nodes, save_all_states=save_all_states,
    ).get(DENSE_INTERVAL_COLOR_ARM)
    if interval is not None:
        return _dense_color_capacity_floor(graph, interval, domain, budgets, capabilities,
                                           save_all_states=save_all_states)
    return None


def _dense_mixed_interval_arms(graph, product, capabilities, env, world, same_host, rank_nodes, *,
                               save_all_states=False):
    if (product is None or not 2 <= world <= min(128, product.domain)
            or capabilities.get(BITMAP_MIXED_INTERVAL_ABI) is not True
            or _native_xor_orbit(graph, capabilities) is not None
            or explicit_frontier_environment(env)
            or env.get("MGBFS_DENSE_XOR_PULL") not in (None, "0")):
        return {}
    from .owner_layout_evidence import mixed_interval_available
    from .permutation_coordinates import PermutationCoordinates

    coordinates = PermutationCoordinates.compile(graph)
    if coordinates.domain != product.domain or not mixed_interval_available(
        coordinates, graph, world, rank_nodes=rank_nodes,
    ):
        return {}
    memory = product.memory
    # Pin both arms to one shard. Changing owner IDs also changes the shard
    # hash, which would mix two effects in a comparison with multiple shards.
    options = dict(memory.launch_options, shards=1, bitmap_owner_page=0)
    options.pop("bitmap_owner_layout", None)
    workers = replace(memory.workers, adjacent_rank="0", xor_pull="0")
    control = replace(memory, launch_options=options, workers=workers)
    interval = replace(control, workers=replace(workers, dense_mixed_interval="1"))
    arms = {} if save_all_states else {
        DENSE_MIXED_INTERVAL_CONTROL: RankedDenseArm(control, product.domain),
        DENSE_MIXED_INTERVAL_ARM: RankedDenseArm(interval, product.domain),
    }
    whole, extra = divmod(product.domain, world)
    storage = _dense_color_storage_floor(
        [whole + (owner < extra) for owner in range(world)], None, capabilities,
    )
    if (storage is not None and _dense_color_archive_allowed(capabilities, world, save_all_states)
            and capabilities.get(DENSE_COLOR_ABI) is True
            and capabilities.get(BITMAP_MIXED_INTERVAL_COLOR_ABI) is True):
        # Use the same legal prefix on both arms. The colored kernel cannot
        # consume the active-tile index used by ordinary Dense.
        colored = replace(interval.workers, dense_prefix=storage[2], dense_active_index="0")
        representations = ((DENSE_INTERVAL_COLOR_ARM, "2"),) if save_all_states else (
            (DENSE_INTERVAL_COLOR_CONTROL, "3"), (DENSE_INTERVAL_COLOR_ARM, "2"))
        for name, bits in representations:
            arms[name] = RankedDenseArm(replace(interval, workers=replace(colored, dense_color_bits=bits)), product.domain)
    if not save_all_states and same_host and world == 2 and capabilities.get(BITMAP_MIXED_INTERVAL_GENERATION_ABI) is True:
        overlap = capabilities.get(BITMAP_MIXED_INTERVAL_GENERATION_OVERLAP_ABI) is True
        delegated = replace(interval, workers=replace(
            interval.workers, generation_transfer="auto", generation_overlap="1" if overlap else None,
            generation_serialized=_serialized_generation_setting(capabilities),
        ))
        arms[DENSE_INTERVAL_GENERATION_ARM] = RankedDenseArm(delegated, product.domain)
    return arms


def _dense_direct_owner_arms(product, capabilities, env, world):
    """Offer cyclic direct Push with and without a committed owner swap."""
    if (product is None or not 2 <= world <= min(128, product.domain)
            or capabilities.get("bitmap_dense_direct_owner_adaptation_v1") is not True
            or capabilities.get("bitmap_dense_owner_adaptation_v1") is not True
            or explicit_frontier_environment(env)
            or env.get("MGBFS_DENSE_XOR_PULL") not in (None, "0")):
        return {}
    memory = product.memory
    options, workers = memory.launch_options, memory.workers
    if (options.get("transport") != "compact" or options.get("bitmap_owner_layout") != "cyclic"
            or options.get("bitmap_owner_page", 0) != 0 or options.get("_owner_layout_plan") is not None
            or options.get("capacity") is not None or workers.direct_rank != "1"
            or workers.dense_mixed_interval is not None or workers.dense_weighted_interval is not None
            or workers.rank_prefilter is not None or workers.generation_transfer is not None
            or workers.xor_pull not in (None, "0") or workers.dense_color_bits == "2"):
        return {}
    options = dict(options, shards=1, bitmap_pack4=False)
    workers = replace(workers, xor_pull="0")
    return {
        name: RankedDenseArm(replace(memory, launch_options=options,
                                     workers=replace(workers, dense_owner_adaptation=enabled)), product.domain)
        for name, enabled in ((DENSE_DIRECT_OWNER_CONTROL, "0"), (DENSE_DIRECT_OWNER_ARM, "1"))
    }


def _dense_joint_arms(graph, owners, capabilities):
    """Compare joint cutover against delegation with the same direct Push geometry.

    Native owner cutover excludes its XOR codec. Keep that independent recipe
    available, but never advertise a dormant XOR owner-migration combination.
    The pilot must still prove live pipeline observations and a useful cutover.
    """
    if (DENSE_DIRECT_OWNER_ARM not in owners
            or capabilities.get("bitmap_dense_generation_transfer_v1") is not True
            or graph.action["kind"] != "permutation" or graph.xor_orbit() is not None):
        return {}
    return {
        name: replace(owners[owner], memory=replace(
            owners[owner].memory, workers=replace(owners[owner].memory.workers, generation_transfer="auto",
                generation_serialized=_serialized_generation_setting(capabilities)),
        ))
        for name, owner in ((DENSE_DIRECT_JOINT_CONTROL, DENSE_DIRECT_OWNER_CONTROL),
                            (DENSE_DIRECT_JOINT_ARM, DENSE_DIRECT_OWNER_ARM))
    }


def _dense_rank_prefilter_arms(graph, product, capabilities, env, world, *, materialized=None):
    if (world <= 1 or capabilities.get("bitmap_dense_rank_prefilter_auto_v1") is not True
            or "MGBFS_SEGMENT_DENSE_RANK_PREFILTER" in env
            or env.get("MGBFS_DENSE_XOR_PULL") not in (None, "0")):
        return {}
    arms = {}
    if product is not None:
        workers = replace(product.memory.workers, rank_prefilter="auto")
        arms["ranked_dense_product_prefilter"] = replace(
            product, memory=replace(product.memory, workers=workers),
        )
    if materialized is not None:
        adjacent = _cyclic_adjacent_prefilter(graph, materialized.memory, capabilities, env, world)
        if adjacent is not None:
            arms[CYCLIC_ADJACENT_PREFILTER_ARM] = replace(materialized, memory=adjacent)
    return arms


def ranked_dense_arms(graph, candidate, domain, capabilities, env, *, compact_allowed, save_all_states,
                      world=1, same_host=False, rank_nodes=None, dense_budgets=None):
    """Compile the paired materialized and direct execution arms for either launcher."""
    if candidate.reason == "CERTIFIED_BINARY_MATRIX_RANK":
        key = LOCAL_DIRECT_RANK_ARM if candidate.workers.local_direct_rank == "1" else "ranked_dense_product"
        product = RankedDenseArm(candidate, domain)
        arms = {key: product}
        arms.update(_dense_color_arms(graph, candidate, domain, product, capabilities, env, world,
                                      save_all_states=save_all_states))
        if not save_all_states:
            if world == 1 and key == LOCAL_DIRECT_RANK_ARM:
                # Local native Pull requires one shard. Compare against
                # the same local direct Push with that same geometry.
                push = replace(product, memory=replace(
                    candidate, launch_options=dict(candidate.launch_options, shards=1),
                ))
                local_pull = _local_dense_pull_arm(graph, push, capabilities, env)
                if local_pull:
                    arms[key] = push
                    arms.update(local_pull)
            elif compact_allowed and key == "ranked_dense_product":
                arms.update(_dense_generation_arms(graph, candidate, domain, product, capabilities, env, world))
                arms.update(_dense_direct_owner_arms(product, capabilities, env, world))
                arms.update(_distributed_dense_xor_pull_arms(graph, product, world, capabilities, env))
                arms.update(_dense_rank_prefilter_arms(graph, product, capabilities, env, world))
        return arms
    if candidate.workers.dense_weighted_interval == "1":
        if compact_allowed and not save_all_states:
            return {DENSE_WEIGHTED_INTERVAL_ARM: RankedDenseArm(candidate, domain)}
        return {}
    if candidate.workers.dense_color_bits == "2":
        if (not _dense_color_archive_allowed(capabilities, world, save_all_states)
                or not (compact_allowed or world == 1 and capabilities.get(DENSE_LOCAL_COLOR_ABI) is True)):
            return {}
        arm = RankedDenseArm(candidate, domain)
        if candidate.workers.dense_mixed_interval == "1":
            return {DENSE_INTERVAL_COLOR_ARM: arm}
        arms = {DENSE_COLOR_ARM: arm}
        if (world > 1 and dense_budgets and candidate.reason == "DENSE_COLOR_ONLY_CAPACITY"
                and candidate.workers.direct_rank == "1"):
            interval = _dense_mixed_interval_arms(
                graph, arm, capabilities, env, world, False, rank_nodes, save_all_states=save_all_states,
            ).get(DENSE_INTERVAL_COLOR_ARM)
            if interval is not None:
                capacity = _dense_color_capacity_floor(graph, interval, domain, dense_budgets, capabilities,
                                                       save_all_states=save_all_states)
                if capacity is not None:
                    arms[DENSE_INTERVAL_COLOR_ARM] = capacity[0]
        return arms
    if candidate.workers.local_direct_rank == "1":
        local = RankedDenseArm(candidate, domain)
        arms = {LOCAL_DIRECT_RANK_ARM: local}
        if world == 1:
            arms.update(_dense_color_arms(graph, candidate, domain, local, capabilities, env, world,
                                          save_all_states=save_all_states))
            if not save_all_states:
                arms.update(_local_dense_pull_arm(graph, local, capabilities, env))
        return arms
    pinned = candidate.workers.direct_rank == "1"
    direct = dense_product_candidate(
        graph, candidate, domain, capabilities, env,
        compact_allowed=compact_allowed, save_all_states=save_all_states,
    )
    materialized = candidate
    arms = {}
    if pinned:
        arms["ranked_dense_product"] = RankedDenseArm(candidate, domain)
    elif world > 1 and direct is not None:
        materialized = replace(candidate, workers=replace(candidate.workers, direct_rank="0"))
        arms["ranked_dense_product"] = RankedDenseArm(*direct)
    elif world == 1:
        local = _local_rank_candidate(graph, candidate, domain, capabilities, env, save_all_states=save_all_states)
        if local is not None:
            arms[LOCAL_DIRECT_RANK_ARM] = RankedDenseArm(*local)
    product = arms.get("ranked_dense_product")
    if world == 1:
        local = arms.get(LOCAL_DIRECT_RANK_ARM)
        arms.update(_dense_color_arms(
            graph, materialized, domain, local, capabilities, env, world, save_all_states=save_all_states,
        ))
        if not save_all_states:
            arms.update(_local_dense_pull_arm(graph, local, capabilities, env))
    if compact_allowed:
        arms.update(_dense_mixed_interval_arms(graph, product, capabilities, env, world, same_host, rank_nodes,
                                               save_all_states=save_all_states))
        arms.update(_dense_color_arms(graph, materialized, domain, product, capabilities, env, world,
                                      save_all_states=save_all_states))
    if compact_allowed and not save_all_states:
        arms.update(_dense_generation_arms(graph, materialized, domain, product, capabilities, env, world))
        arms.update(_dense_direct_owner_arms(product, capabilities, env, world))
        arms.update(_dense_joint_arms(graph, arms, capabilities))
    if compact_allowed:
        arms.update(_dense_rank_prefilter_arms(
            graph, product, capabilities, env, world, materialized=RankedDenseArm(materialized, domain),
        ))
    if compact_allowed and not save_all_states:
        arms.update(_distributed_dense_xor_pull_arms(graph, product, world, capabilities, env))
    if (product is not None and compact_allowed and 1 < world <= 128
            and capabilities.get("bitmap_dense_mixed_pull_v1") is True
            and env.get("MGBFS_DENSE_XOR_PULL") is None and not save_all_states
            and _native_xor_orbit(graph, capabilities) is None):
        exchange = _mixed_pull_exchange_policy(graph, product.domain, world, capabilities, env)
        if exchange is not None:
            push = replace(product.memory, launch_options=dict(product.memory.launch_options, shards=1))
            workers = replace(push.workers, xor_pull="mixed-auto",
                              xor_pull_sparse_exchange="1" if exchange == "sparse" else None)
            if push != product.memory:
                arms["ranked_dense_mixed_push"] = RankedDenseArm(push, product.domain)
            arms["ranked_dense_mixed_pull"] = RankedDenseArm(replace(push, workers=workers), product.domain)
    if pinned:
        return arms
    if materialized.workers.dense_prefix == "auto" and "MGBFS_BITMAP_DENSE_PREFIX" not in env:
        grouped = replace(materialized, workers=replace(materialized.workers, dense_prefix="grouped"))
        arms["ranked_dense_grouped"] = RankedDenseArm(grouped, domain)
    if (world > 1 and compact_allowed and not save_all_states
            and capabilities.get("bitmap_dense_owner_adaptation_v1") is True
            and "MGBFS_SEGMENT_DENSE_OWNER_ADAPT" not in env
            and not materialized.launch_options.get("bitmap_pack4")
            and materialized.launch_options.get("transport") != "compact"):
        adaptive = replace(materialized, launch_options=dict(
            materialized.launch_options, transport="compact", bitmap_owner_layout="cyclic", shards=1,
        ), workers=replace(materialized.workers, direct_rank="0"))
        for name, enabled in ((DENSE_OWNER_ARM, "1"), (DENSE_OWNER_CONTROL, "0")):
            memory = replace(adaptive, workers=replace(adaptive.workers, dense_owner_adaptation=enabled))
            arms[name] = RankedDenseArm(memory, domain)
    return {"ranked_dense": RankedDenseArm(materialized, domain), **arms}


def _bitmap_reason(graph, preset, capabilities, env, options, load_inventory, *, strategy):
    if (capabilities.get("permutation_bitmap_v1") is not True
            or graph.action["kind"] != "permutation" or graph.state_elements > 64):
        return None
    from .workload_geometry import coxeter_frontier_bound, independent_swap_frontier_bound

    full_domain = bitmap_domain(graph)
    domain = (
        bitmap_domain(graph, position_orbits=True)
        if capabilities.get("permutation_bitmap_position_orbits_v1") is True else full_domain
    )
    if domain is None:
        return None
    bound = coxeter_frontier_bound(graph) or independent_swap_frontier_bound(graph)
    if preset != "maxmemory" and bound is None:
        return None
    budgets = [max(0, item["free_bytes"] - item.get("additional_reserve_bytes", 0))
               for item in load_inventory()]
    bitmap_bytes = bitmap_bytes_by_rank(domain, len(budgets))
    if not _bitmap_fits(bitmap_bytes, budgets):
        return None
    hash_impossible = _hash_frontier_exceeds_budget(graph, bound, sum(budgets))
    if bound is not None and bound["kind"] == "CERTIFIED_INDEPENDENT_SWAPS":
        # This lower bound assumes perfect balance. Native admission still
        # accounts for rank skew, transport, scratch, and allocation granularity.
        pack4_preset = "maxmemory" if hash_impossible else preset
        explicit = options.get("bitmap_pack4")
        requested = explicit if explicit is not None else env.get("MGBFS_SEGMENT_PACK4") == "1"
        packed = (
            strategy in (None, "atomic")
            and _pack4_supported(graph, capabilities)
            and (requested or _default_pack4(graph, pack4_preset, capabilities, env, options))
        )
        state_bytes = 1 if all(0 <= value <= 255 for value in graph.start) else 8
        row_bytes = bitmap_frontier_row_bytes(graph.state_elements, state_bytes, packed)
        banks = bitmap_frontier_banks(env, maxmemory=preset == "maxmemory")
        if bound["maximum_frontier"] * banks * row_bytes > sum(budgets) - sum(bitmap_bytes):
            return None
        # Independent swaps visit the entire position-orbit domain. Their
        # packed frontier can be admitted using that exact domain and bound.
        if (preset == "maxmemory" and packed and not hash_impossible
                and domain == bound["order"] and domain != full_domain):
            return "CERTIFIED_PACKED_ORBIT_FITS_CONSERVATIVE_BUDGET"
    if hash_impossible:
        return "HASH_FRONTIER_EXCEEDS_AVAILABLE_VRAM"
    if preset == "maxmemory" and full_domain is not None:
        if _bitmap_fits(bitmap_bytes_by_rank(full_domain, len(budgets)), budgets):
            return "BITMAP_DOMAIN_FITS_CONSERVATIVE_BUDGET"
    return None


_WORKER_ENVIRONMENT_FIELDS = (
    ("MGBFS_DENSE_PRODUCT_RANK", "direct_rank"),
    (LOCAL_DIRECT_RANK_ENV, "local_direct_rank"),
    (MIXED_INTERVAL_ENV, "dense_mixed_interval"),
    (WEIGHTED_INTERVAL_ENV, "dense_weighted_interval"),
    (WEIGHTED_ORDINAL_ENV, "dense_weighted_ordinal"),
    (WEIGHTED_ROTATION_ENV, "dense_weighted_rotation"),
    (WEIGHTED_ROTATION_MULTISET_ENV, "dense_weighted_rotation_multiset"),
    ("MGBFS_DENSE_ADJACENT_RANK", "adjacent_rank"),
    (DENSE_CYCLIC_PHASE_ENV, "cyclic_phase"),
    (DENSE_PRIME_PHASE_ENV, "prime_phase_span"),
    (DENSE_AFFINE_ENV, "affine_coordinates"),
    (DENSE_AFFINE_LAYOUT_ENV, "affine_layout"),
    (DENSE_AFFINE_BINARY_ENV, "affine_binary"),
    (DENSE_AFFINE_SPARSE_ENV, "affine_sparse"),
    (DENSE_AFFINE_PROGRAM_ENV, "affine_program"),
    (PACKED_AFFINE_ENV, "affine_packed"),
    (PACKED_AFFINE_EXPECTED_ENV, "affine_packed_expected"),
    (PACKED_SPARSE_ROWS_ENV, "affine_sparse_rows"),
    ("MGBFS_DENSE_XOR_PULL", "xor_pull"),
    ("MGBFS_DENSE_XOR_PULL_GROUPED", "xor_pull_grouped"),
    (DENSE_PULL_SPARSE_ENV, "xor_pull_sparse_exchange"),
    ("MGBFS_SEGMENT_DENSE_OWNER_ADAPT", "dense_owner_adaptation"),
    ("MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS", "generation_transfer"),
    ("MGBFS_SEGMENT_GENERATION_SERIALIZED", "generation_serialized"),
    ("MGBFS_SEGMENT_GENERATION_OVERLAP", "generation_overlap"),
    ("MGBFS_SEGMENT_REDUCE_GENERATORS", "reduce_generators"),
    ("MGBFS_SEGMENT_LOOP_FREE_ROUTE", "loop_free_route"),
    ("MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES", "hash_index_vram_bytes"),
    ("MGBFS_SEGMENT_HASH_HOST_BYTES", "hash_index_host_bytes"),
    ("MGBFS_SEGMENT_DENSE_RANK_PREFILTER", "rank_prefilter"),
    (WIDE_SENDER_FILTER_ENV, "wide_sender_filter"),
    ("MGBFS_SEGMENT_FULL_HISTORY", "hash_full_history"),
    ("MGBFS_BITMAP_DENSE_PREFIX", "dense_prefix"),
    ("MGBFS_BITMAP_DENSE_ACTIVE_INDEX", "dense_active_index"),
    (DENSE_COLOR_BITS_ENV, "dense_color_bits"),
    ("MGBFS_SEGMENT_PACKET_RING_SLOTS", "compact_packet_slots"),
    ("MGBFS_SEGMENT_PACKET_RX_SLOTS", "compact_packet_slots"),
)


def traversal_policy_environment(env):
    """Shared semantic controls, excluding already budgeted rank-local resources.

    Every ordinary WorkerPlan switch participates in collective agreement. Keep
    its native lowering as the source of keys, so a new coordinate, generation,
    frontier or transport control cannot disappear from the frozen request.
    Cold-history paths/quotas, archive quotas and packet bind addresses retain
    their separate rank-local resource contracts.
    """
    global_controls = (
        "MGBFS_GENERIC_VRAM_RESERVE_BYTES", "MGBFS_CERTIFIED_ORBIT_BOUND", "MGBFS_SEGMENT_LAYER_STATS",
        "MGBFS_SEGMENT_LAYER_STATS_MIN_DEPTH", "MGBFS_SEGMENT_LAYER_STATS_MAX_DEPTH",
        "MGBFS_SEGMENT_PACK4", "MGBFS_BITMAP_BANKS", "MGBFS_SEGMENT_RESIDENT_ALPHABET8",
        "MGBFS_BITMAP_FRONTIER", "MGBFS_DENSE_XOR_SPAN", "MGBFS_SEGMENT_EXACT_EXCHANGE",
        "MGBFS_SEGMENT_HASH_SERIES", "MGBFS_SEGMENT_STRATEGY", *BITMAP_OWNER_LAYOUT_ENV,
    )
    keys = dict.fromkeys((*global_controls, *(key for key, _ in _WORKER_ENVIRONMENT_FIELDS)))
    return {key: env[key] for key in keys if key in env}


@dataclass(frozen=True)
class WorkerPlan:
    """Execution switches and rank-local resources lowered into the native environment."""

    direct_rank: Literal["0", "1"] | None = None
    local_direct_rank: Literal["1"] | None = None
    dense_mixed_interval: Literal["1"] | None = None
    dense_weighted_interval: Literal["1"] | None = None
    dense_weighted_ordinal: Literal["1"] | None = None
    dense_weighted_rotation: Literal["1"] | None = None
    dense_weighted_rotation_multiset: Literal["1"] | None = None
    adjacent_rank: Literal["0", "1"] | None = None
    cyclic_phase: Literal["0", "1"] | None = None
    prime_phase_span: Literal["0", "1"] | None = None
    affine_coordinates: Literal["matrix", "cyclic", "permutation", "matrix-structural",
                                "matrix-residue", "matrix-residue-span", "matrix-quadratic"] | None = None
    affine_layout: str | None = None
    affine_binary: Literal["1"] | None = None
    affine_sparse: Literal["1"] | None = None
    affine_program: Literal["delta"] | None = None
    affine_packed: Literal["matrix", "cyclic", "permutation", "matrix-structural", "matrix-residue", "matrix-rooted-sparse", "matrix-rooted-synchrony", "matrix-rooted-ideal", "matrix-rooted-synchrony-ideal"] | None = None
    affine_packed_expected: str | None = None
    affine_sparse_rows: Literal["1"] | None = None
    xor_pull: Literal["0", "1", "auto", "mixed", "mixed-auto"] | None = None
    xor_pull_grouped: Literal["0", "1"] | None = None
    xor_pull_sparse_exchange: Literal["1"] | None = None
    dense_owner_adaptation: Literal["0", "1"] | None = None
    generation_transfer: str | None = None
    generation_serialized: Literal["1","2"] | None = None
    generation_overlap: Literal["1"] | None = None
    reduce_generators: Literal["1"] | None = None
    loop_free_route: Literal["1"] | None = None
    hash_index_vram_bytes: str | None = None
    hash_index_host_bytes: str | None = None
    rank_prefilter: Literal["auto"] | None = None
    wide_sender_filter: Literal["0", "auto"] | None = None
    hash_full_history: Literal["1"] | None = None
    dense_prefix: Literal["auto", "flat", "grouped"] | None = None
    dense_active_index: Literal["0"] | None = None
    dense_color_bits: Literal["2", "3"] | None = None
    compact_packet_slots: Literal["3"] | None = None
    cold_history: ColdHistoryBudget | None = None

    def apply(self, env: dict[str, str]) -> dict[str, str]:
        worker_env = dict(env)
        for setting, field in _WORKER_ENVIRONMENT_FIELDS:
            value = getattr(self, field)
            if value is not None:
                worker_env[setting] = value
        if self.cold_history is not None:
            worker_env.pop(HISTORY_TMPFS_CGROUP_ENV, None)
            worker_env.pop(HISTORY_TMPFS_GROUPS_ENV, None)
            worker_env.update(
                MGBFS_SEGMENT_HISTORY_DIRECTORY=self.cold_history.directory,
                MGBFS_SEGMENT_HISTORY_RAM_BYTES=str(self.cold_history.ram_bytes),
            )
            if self.cold_history.tmpfs_bytes is None:
                worker_env.pop(HISTORY_TMPFS_ENV, None)
                worker_env["MGBFS_SEGMENT_HISTORY_DISK_BYTES"] = str(self.cold_history.disk_bytes)
            else:
                worker_env.pop("MGBFS_SEGMENT_HISTORY_DISK_BYTES", None)
                worker_env[HISTORY_TMPFS_ENV] = str(self.cold_history.tmpfs_bytes)
                if self.cold_history.tmpfs_cgroup_identity is not None:
                    worker_env[HISTORY_TMPFS_CGROUP_ENV] = self.cold_history.tmpfs_cgroup_identity
                if self.cold_history.tmpfs_group_manifest is not None:
                    worker_env[HISTORY_TMPFS_GROUPS_ENV] = self.cold_history.tmpfs_group_manifest
            if self.cold_history.archive_disk_bytes is not None:
                worker_env[STATE_ARCHIVE_DISK_ENV] = str(self.cold_history.archive_disk_bytes)
        return worker_env


@dataclass(frozen=True)
class TraversalMemory:
    backend: str
    strategy: str
    reason: str
    launch_options: dict
    workers: WorkerPlan = WorkerPlan()

    def compile_launch(self, env: dict[str, str]) -> tuple[dict, dict[str, str]]:
        """Lower the shared plan into public launch arguments and worker settings."""
        return dict(self.launch_options), self.workers.apply(env)


def bounded_hash_available(capabilities, env):
    supported = capabilities.get("segmented_strategies_v1")
    return (
        isinstance(supported, dict)
        and supported.get("batch") is True
        and capabilities.get("segmented_hash_series_v1") is True
        and env.get("MGBFS_SEGMENT_HASH_SERIES") != "0"
    )


def alternate_hash_dedup(memory, capabilities, env, *, save_all_states):
    """Offer a second exact owner strategy on the same hash representation."""
    if (memory.backend != "segmented24" or save_all_states
            or "MGBFS_SEGMENT_STRATEGY" in env or not bounded_hash_available(capabilities, env)):
        return None
    if memory.strategy != "batch":
        strategy = "batch"
    else:
        supported = capabilities["segmented_strategies_v1"]
        strategy = ("warp" if supported.get("warp") is True
                    and capabilities.get("segmented_warp_hash_safe_v1") is True else "atomic")
    return replace(memory, strategy=strategy)


def _serialized_generation_setting(capabilities):
    # The caller uses the intersection of actual rank capabilities. Older
    # native workers retain their original planner and protocol.
    if capabilities.get("segmented_generation_serialized_budget_v1") is True:
        return "2"
    return "1" if capabilities.get("segmented_generation_serialized_v1") is True else None


def adaptive_hash_generation(memory, capabilities, env, *, compact_allowed, save_all_states):
    """Compile matched hash plans that differ only in generation delegation."""
    if (memory.backend != "segmented24" or not compact_allowed or save_all_states
            or capabilities.get("segmented_generation_transfer_v1") is not True
            or "MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS" in env):
        return {}
    transfers = {"hash_generation_control": "0"}
    if capabilities.get("segmented_hash_generation_receipt_v1") is True:
        transfers["hash_generation_adaptive"] = "auto"
    return {
        name: replace(memory, launch_options=dict(memory.launch_options, transport="compact"),
                      workers=replace(memory.workers, generation_transfer=transfer,
                          generation_serialized=_serialized_generation_setting(capabilities) if transfer=="auto" else None))
        for name, transfer in transfers.items()
    }


def _wide_sender_filter_arms(graph, memory, capabilities, env, *, world, compact_allowed, save_all_states,
                             reduced):
    if (world < 2 or not compact_allowed or save_all_states or explicit_frontier_environment(env)
            or memory.backend != "segmented24" or memory.launch_options.get("resident_alphabet8")
            or memory.launch_options.get("transport") not in (None, "compact")
            or any(capabilities.get(key) is not True for key in (
                "segmented_packet_transport_v1", "segmented_wide_sender_filter_v1", WIDE_SENDER_FILTER_AUTO_ABI,
            )) or graph.action["kind"] != "permutation" or all(0 <= value <= 255 for value in graph.start)):
        return {}
    boundary = (memory.strategy == "batch"
                and capabilities.get(BOUNDARY_WIDE_FILTER_ABI) is True
                and _certified_adjacent_boundaries(graph, Counter(graph.start)))
    if boundary:
        control, candidate = BOUNDARY_WIDE_FILTER_CONTROL, BOUNDARY_WIDE_FILTER_ARM
    elif reduced is not None:
        # Native builds the compact route over the reduced graph. Use that
        # same graph on both arms so the timer isolates sender filtering.
        memory = reduced
        control, candidate = REDUCED_WIDE_FILTER_CONTROL, REDUCED_WIDE_FILTER_ARM
    else:
        control, candidate = WIDE_SENDER_FILTER_CONTROL, WIDE_SENDER_FILTER_ARM
    compact = replace(memory, launch_options=dict(memory.launch_options, transport="compact"))
    return {
        key: replace(compact, workers=replace(
            compact.workers, generation_transfer="0", wide_sender_filter=policy,
            loop_free_route="1" if boundary else compact.workers.loop_free_route,
        ))
        for key, policy in ((control, "0"), (candidate, "auto"))
    }


def reduced_hash_generators(graph, memory, capabilities, env, *, save_all_states, deadline=None, proof=None):
    """Compile a traversal-only alternate for equal successor actions."""
    if (memory.backend != "segmented24" or TraversalOutput.requested(save_all_states).pilot_refusal(capabilities)
            or capabilities.get("segmented_generator_reduction_v1") is not True
            or "MGBFS_SEGMENT_REDUCE_GENERATORS" in env
            or graph.generator_count < 2):
        return None
    if proof is None:
        check = _coordinate_analysis_check(deadline, "GENERATOR_REDUCTION_DEADLINE")
        try:
            available = _has_redundant_actions(graph, capabilities, check)
        except (_CoordinateAnalysisExpired, MemoryError):
            available = False
    else:
        available = proof()
    if available:
        return replace(memory, workers=replace(memory.workers, reduce_generators="1"))
    return None


def _has_redundant_actions(graph, capabilities, check):
    # Only offer an alternate. The original labelled graph is never edited.
    if check:
        check()
    action = graph.action
    generators = action["generators"]
    if action["kind"] == "matrix":
        n = action["rows"]
        if capabilities.get("segmented_matrix_generator_reduction_v1") is not True:
            return False
        shifts = None
        if (capabilities.get("segmented_binary_orbit_generator_reduction_v1") is True
                and (graph.state_elements <= 64 or capabilities.get(BITMAP_BINARY_MATRIX_WIDE_ABI) is True)):
            from .permutation_coordinates import binary_matrix_traversal_shifts

            shifts = binary_matrix_traversal_shifts(graph)
        if check:
            check()
        unique = _distinct_matrix_actions(graph, n, generators, check=check) if shifts is None else set(shifts) - {0}
        if check:
            check()
        return len(unique) < len(generators)
    else:
        positions = tuple(range(graph.state_elements))
        if capabilities.get("segmented_generator_constant_components_v1") is True:
            from .permutation_coordinates import position_components

            # Each component's multiset is invariant, so constant components
            # remain unchanged on every walk from this start.
            start = graph.start
            positions = tuple(
                position for component in position_components(graph.state_elements, generators, check=check)
                if any(start[i] != start[component[0]] for i in component[1:])
                for position in component
            )
        seen = set()
        for move in generators:
            if check:
                check()
            key = tuple(move[i] for i in positions)
            if key == positions or key in seen:
                return True
            seen.add(key)
        return False


def _distinct_matrix_actions(graph, rows, generators, *, check=None):
    modulus = generators[0]["modulo"]
    canonical_modulus = None
    if (modulus and all(g["modulo"] == modulus for g in generators)
            and all(0 <= x < modulus for x in graph.start)):
        canonical_modulus = modulus
    identity = tuple(int(i % (rows + 1) == 0) for i in range(rows * rows))
    unique = set()
    for generator in generators:
        if check:
            check()
        mod = generator["modulo"]
        matrix = generator["matrix"]
        # Only a divisor of 2^64 can ignore the signed wrap before modular
        # reduction. For other moduli compare raw coefficients.
        if mod and not (mod & (mod - 1)):
            matrix = (x % mod for x in matrix)
        coefficients = tuple(matrix)
        if mod not in (0, canonical_modulus) or coefficients != identity:
            unique.add((mod, coefficients))
    return unique


def mapped_hash_index_budget(rank_hosts, *, ceiling=512 << 20):
    """Budget the shared host once, then use a common limit on all ranks."""
    nodes = {}
    for host, available in rank_hosts:
        if type(available) is not int or available < 0:
            return 0
        nodes.setdefault(host, []).append(available)
    return min((min(min(rows) // (4 * len(rows)), ceiling) for rows in nodes.values()),
               default=0)


def mapped_hash_index_available(capabilities, env, *, save_all_states):
    return (bounded_hash_available(capabilities, env)
            and "MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES" not in env
            and (not save_all_states or (
                capabilities.get("graph_save_all_states_v1") is True
                and capabilities.get("graph_profile_state_archive_v1") is True
            )))


def mapped_hash_index(memory, capabilities, env, host_budget, *, save_all_states=False):
    """Compare mapped RAM snapshots with the same exact Batch owner in VRAM."""
    if (memory.backend != "segmented24" or memory.strategy != "batch"
            or not mapped_hash_index_available(capabilities, env, save_all_states=save_all_states)
            or host_budget <= 0):
        return None
    explicit_host = env.get("MGBFS_SEGMENT_HASH_HOST_BYTES")
    if explicit_host is not None:
        try:
            if not 0 < int(explicit_host) <= host_budget:
                return None
        except ValueError:
            return None
    return replace(memory, workers=replace(
        memory.workers, hash_index_vram_bytes="0",
        hash_index_host_bytes=explicit_host if explicit_host is not None else str(host_budget),
    ))


@dataclass(frozen=True)
class TraversalArm:
    """One executable traversal recipe and its comparison contract."""

    memory: TraversalMemory
    preset: Literal["balanced", "maxmemory"]
    rank_domain: int | None = None
    recipe: DenseTraversalRecipe | PackedAffineHashRecipe | None = None
    alternatives: tuple["TraversalArm", ...] = ()


def mapped_packed_affine_recovery(packed: TraversalArm, mapped: TraversalArm, *,
                                  save_all_states: bool) -> TraversalArm | None:
    """Combine a certified packed Batch plan and an admitted per-rank RAM allowance.

    Recovery still has to admit the composite on the live ranks. Only the
    snapshot placement changes. The source codec, transport, workspace and
    original-state output contract all come from the packed plan.
    """
    from .affine_packed import validate_certificate

    recipe = packed.recipe
    if (not isinstance(recipe, PackedAffineHashRecipe) or recipe.mapped_index
            or recipe.archive != save_all_states
            or any(arm.preset != "maxmemory" or arm.memory.backend != "segmented24"
                   or arm.memory.strategy != "batch" or arm.memory.workers.cold_history is not None
                   for arm in (packed, mapped))):
        return None
    workers = packed.memory.workers
    placement = mapped.memory.workers
    budget = placement.hash_index_host_bytes
    if (placement.hash_index_vram_bytes != "0" or not isinstance(budget, str)
            or not budget.isascii() or not budget.isdecimal() or int(budget) <= 0
            or workers.hash_index_vram_bytes is not None
            or workers.hash_index_host_bytes not in (None, "0")
            or workers.affine_packed != recipe.adapter
            or not workers.affine_packed_expected
            or not validate_certificate(recipe.certificate, workers.affine_packed_expected)):
        return None
    workers = replace(workers, hash_index_vram_bytes="0", hash_index_host_bytes=budget)
    memory = replace(packed.memory, reason="MAPPED_PACKED_AFFINE_HASH", workers=workers)
    return replace(packed, memory=memory, recipe=replace(recipe, mapped_index=True), alternatives=())


def bind_traversal_recipe(evidence, candidate, arm):
    """Keep the chosen executable contract even when timing was inconclusive."""
    if arm.recipe is not None:
        if isinstance(arm.recipe, PackedAffineHashRecipe):
            evidence.setdefault("hash_coordinate_recipes", {})[candidate] = arm.recipe.evidence()
        else:
            evidence.setdefault("dense_plan_recipes", {})[candidate] = arm.recipe.evidence()
            evidence.setdefault("coordinate_rank_domains", {})[candidate] = arm.rank_domain


@dataclass(frozen=True)
class HashTraversalRecipe:
    """Compatible exact HASH operators, shared by lowering and receipt checks.

    Each operand supplied to ``lower`` has already passed its native capability,
    explicit-setting and output-contract guard. Composition changes neither the
    graph equality contract nor the original generator IDs in the request.
    """

    dedup: Literal["reference", "alternate"] = "reference"
    generators: Literal["original", "reduced"] = "original"
    transport: Literal["compact", "exact"] | None = None

    def __post_init__(self):
        if (self.dedup not in ("reference", "alternate")
                or self.generators not in ("original", "reduced")
                or self.transport not in (None, "compact", "exact")):
            raise ValueError("INVALID_HASH_TRAVERSAL_RECIPE")

    @property
    def baseline(self):
        return self.dedup == "reference" and self.generators == "original" and self.transport is None

    @property
    def candidate(self):
        if self.baseline:
            raise ValueError("HASH_REFERENCE_CANDIDATE_ID_REQUIRED")
        if self.dedup == "alternate":
            name = "hash_dedup_alternate"
            if self.generators == "reduced":
                name += "_reduced"
        else:
            name = "hash_generator_reduced" if self.generators == "reduced" else "segmented_exchange"
        return name if self.transport is None else f"{name}_{self.transport}"

    def lower(self, reference, *, alternate=None, reduced=None, exchange=None):
        memory = alternate if self.dedup == "alternate" else reference
        if memory is None or memory.backend != "segmented24":
            return None
        if self.generators == "reduced":
            if (reduced is None or reduced.backend != memory.backend
                    or reduced.workers.reduce_generators != "1"):
                return None
            memory = replace(memory, workers=replace(memory.workers, reduce_generators="1"))
        if self.transport is not None:
            if (exchange is None or exchange.backend != memory.backend or exchange.strategy != memory.strategy
                    or exchange.workers != memory.workers
                    or exchange.launch_options != dict(memory.launch_options, transport=self.transport)):
                return None
            memory = exchange
        return memory


# The grammar is finite, not an unrestricted cross-product of worker switches.
# A concrete request admits at most two owner choices, two generator choices and
# its default plus one eligible alternate transport. Legacy identities remain
# stable; the only new combinations are reduced + alternate owner + exchange.
HASH_TRAVERSAL_RECIPES = {
    recipe.candidate: recipe
    for dedup in ("reference", "alternate")
    for generators in ("original", "reduced")
    for transport in (None, "compact", "exact")
    for recipe in (HashTraversalRecipe(dedup, generators, transport),)
    if not recipe.baseline
}
HASH_DEDUP_ALTERNATE = HashTraversalRecipe(dedup="alternate").candidate
HASH_DEDUP_REDUCED = HashTraversalRecipe(dedup="alternate", generators="reduced").candidate
HASH_DEDUP_EXCHANGES = {
    name: recipe.transport for name, recipe in HASH_TRAVERSAL_RECIPES.items()
    if recipe.dedup == "alternate" and recipe.generators == "original" and recipe.transport is not None
}
HASH_DEDUP_ARMS = frozenset(
    name for name, recipe in HASH_TRAVERSAL_RECIPES.items() if recipe.dedup == "alternate"
)
HASH_REDUCED_GENERATOR_ARMS = frozenset(
    name for name, recipe in HASH_TRAVERSAL_RECIPES.items() if recipe.generators == "reduced"
)
HASH_RECIPE_EXCHANGES = {
    name: recipe.transport for name, recipe in HASH_TRAVERSAL_RECIPES.items() if recipe.transport is not None
}


def _compose_hash_recipes(reference, alternate, reduced, preset, capabilities, env, *,
                          reduced_preset, world, compact_allowed):
    """Close the admitted HASH operands under exact three-axis composition."""
    arms = {}
    for dedup in ("reference", "alternate"):
        for generators in ("original", "reduced"):
            recipe = HashTraversalRecipe(dedup, generators)
            if recipe.baseline:
                # The ordinary exchange may be replaced by an identical
                # generation control elsewhere in the portfolio.
                continue
            if dedup == "alternate" and generators == "reduced" and explicit_frontier_environment(env):
                continue
            memory = recipe.lower(reference, alternate=alternate, reduced=reduced)
            if memory is None:
                continue
            launch_preset = reduced_preset if dedup == "reference" else preset
            arms[recipe.candidate] = TraversalArm(memory, launch_preset)
            exchange = _alternate_segmented_exchange(
                memory, launch_preset, capabilities, env, world=world, compact_allowed=compact_allowed,
            )
            if exchange is not None:
                exchanged = exchange[1].memory
                joint = replace(recipe, transport=exchanged.launch_options["transport"])
                lowered = joint.lower(reference, alternate=alternate, reduced=reduced, exchange=exchanged)
                if lowered is not None:
                    arms[joint.candidate] = TraversalArm(lowered, launch_preset)
    return arms


def distributed_rotation_arm(graph, preset, capabilities, env, *, world, compact_allowed, save_all_states):
    """Compile certified full-cycle coordinates into a native whole-orbit plan."""
    degree = graph.state_elements
    distinct_limit = weighted_rotation_max_degree(capabilities)
    multiset_limit = weighted_rotation_max_degree(capabilities, multiset=True)
    if (not 2 <= world <= 128 or not compact_allowed
            or save_all_states and (
                capabilities.get(BITMAP_WEIGHTED_ROTATION_ARCHIVE_ABI) is not True
                or capabilities.get("graph_save_all_states_v1") is not True
            )
            or explicit_frontier_environment(env) or not 3 <= degree <= max(distinct_limit, multiset_limit)
            or not all(capabilities.get(key) is True for key in (
                "bitmap_dense_frontier_v1", "segmented_packet_transport_v1", "segmented_exact_exchange_v1",
            ))):
        return None
    from .orbit_actions import discover_cyclic_orbit

    basis = capabilities.get(BITMAP_WEIGHTED_ROTATION_BASIS_ABI) is True
    orbit = discover_cyclic_orbit(
        graph, allow_composed=basis or capabilities.get(BITMAP_WEIGHTED_ROTATION_COMPOSED_ABI) is True,
        legacy=not basis,
    )
    if (orbit is None or orbit.orbit_count < world
            or degree > (multiset_limit if orbit.multiset else distinct_limit)):
        return None
    memory = TraversalMemory("permutation_bitmap", "atomic", "WEIGHTED_DENSE_ROTATION_CANDIDATE", {
        "bitmap_frontier": "dense", "bitmap_owner_page": 0, "bitmap_owner_layout": "cyclic",
        "bitmap_pack4": False, "shards": 1, "transport": "compact",
    }, WorkerPlan(direct_rank="0", adjacent_rank="0", xor_pull="0",
                  dense_weighted_interval="1", dense_weighted_rotation="1",
                  dense_weighted_rotation_multiset="1" if orbit.multiset else None))
    return TraversalArm(memory, preset, orbit.rank_domain)


def _alternate_segmented_exchange(memory, preset, capabilities, env, *, world, compact_allowed):
    if (world < 2 or not compact_allowed
            or memory.backend not in ("segmented24", "permutation_bitmap")
            or memory.launch_options.get("transport") is not None
            or memory.launch_options.get("bitmap_frontier") == "dense"
            or explicit_frontier_environment(env)
            or capabilities.get("segmented_exact_exchange_v1") is not True
            or capabilities.get("segmented_packet_transport_v1") is not True):
        return None
    # The balanced pilot defaults to exact exchange. The capacity pilot
    # defaults to compact exchange when a packet control endpoint can be made.
    transport = "compact" if preset == "balanced" else "exact"
    alternate = replace(memory, launch_options=dict(memory.launch_options, transport=transport))
    return f"segmented_exchange_{transport}", TraversalArm(alternate, preset)


def _certified_adjacent_boundaries(graph, symbols):
    if (len(symbols) != 2 or graph.generator_count != graph.state_elements - 1
            or 2 * min(symbols.values()) >= graph.generator_count
            or graph.state_elements * graph.generator_count > 262_144):
        return False
    from .workload_geometry import transposition_path_components

    paths = transposition_path_components(graph)
    return paths is not None and len(paths) == 1 and paths[0][0] == tuple(range(graph.state_elements))


def _loop_free_hash_arm(graph, memory, capabilities, env, *, world, save_all_states):
    if (world < 2 or save_all_states or explicit_frontier_environment(env)
            or memory.backend != "segmented24" or memory.strategy != "batch"
            or memory.launch_options.get("transport") not in (None, "exact")
            or capabilities.get("segmented_loop_free_route_v1") is not True
            or graph.action["kind"] != "permutation"):
        return None
    symbols = Counter(graph.start)
    if len(symbols) == graph.state_elements:
        return None
    # Leave the already automatic adjacent-boundary specialization alone.
    if _certified_adjacent_boundaries(graph, symbols):
        return None
    return TraversalArm(replace(
        memory, launch_options=dict(memory.launch_options, transport="exact"),
        workers=replace(memory.workers, loop_free_route="1"),
    ), "balanced")


def _segmented_traversal_routes(graph, memory, preset, capabilities, env, *, world, compact_allowed,
                                save_all_states, reduced):
    generation = adaptive_hash_generation(
        memory, capabilities, env, compact_allowed=compact_allowed, save_all_states=save_all_states,
    )
    generation.update(_wide_sender_filter_arms(
        graph, memory, capabilities, env, world=world, compact_allowed=compact_allowed,
        save_all_states=save_all_states, reduced=reduced,
    ))
    exchange = _alternate_segmented_exchange(
        memory, preset, capabilities, env, world=world, compact_allowed=compact_allowed,
    )
    if exchange is not None and exchange[0] == "segmented_exchange_compact":
        # Delegation's off arm pins the ordinary producer. Preserve a
        # separate compact arm when its native route certifies fewer moves.
        duplicates_control = "hash_generation_control" in generation
        compact_boundaries = (
            duplicates_control and not save_all_states and memory.backend == "segmented24"
            and memory.strategy == "batch" and capabilities.get("segmented_compact_loop_free_route_v1") is True
            and memory.workers.generation_transfer is None and memory.workers.wide_sender_filter is None
            and "MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS" not in env and WIDE_SENDER_FILTER_ENV not in env
            and _certified_adjacent_boundaries(graph, Counter(graph.start))
        )
        if BOUNDARY_WIDE_FILTER_CONTROL in generation or (duplicates_control and not compact_boundaries):
            exchange = None
    return generation, exchange


def cold_history_available(capabilities, env, *, save_all_states):
    strategies = capabilities.get("segmented_strategies_v1")
    archive_admitted = not save_all_states or all(capabilities.get(feature) is True for feature in (
        "graph_save_all_states_v1", "graph_profile_state_archive_v1", "graph_state_archive_rank_budget_v1",
    ))
    return (archive_admitted and not explicit_frontier_environment(env)
            and capabilities.get("segmented_exact_cold_history_v1") is True
            and capabilities.get("segmented_exact_exchange_v1") is True
            and isinstance(strategies, dict) and strategies.get("batch") is True)


def _resident_alphabet8_supported(graph, capabilities):
    return (graph.action["kind"] == "permutation" and graph.state_elements > 24
            and capabilities.get("segmented_resident_alphabet8_v1") is True
            and any(not 0 <= value <= 255 for value in graph.start) and len(set(graph.start)) <= 256)


def cold_history_coordinate_bytes(graph, capabilities):
    # Match preferred_state_bytes and the dictionary enabled on the SSD arm.
    return 1 if graph.action["kind"] == "permutation" and (
        all(0 <= value <= 255 for value in graph.start) or _resident_alphabet8_supported(graph, capabilities)
    ) else 8


def _cold_history_arm(graph, preset, budget, capabilities, *, reversible=None):
    if budget.tmpfs_cgroup_identity is not None and capabilities.get(COLD_HISTORY_TMPFS_CGROUP_ABI) is not True:
        return None
    if budget.tmpfs_group_manifest is not None and capabilities.get(COLD_HISTORY_TMPFS_GROUPS_ABI) is not True:
        return None
    # An unfinished proof cannot exclude exact external history.
    if reversible is None:
        reversible = graph.inverse_closed
    if reversible() is True:
        return None
    options = {"transport": "exact"}
    if _resident_alphabet8_supported(graph, capabilities):
        options["resident_alphabet8"] = True
    memory = TraversalMemory(
        "segmented24", "batch", "EXACT_TMPFS_HISTORY" if budget.tmpfs_bytes is not None else "EXACT_DISK_HISTORY",
        options,
        WorkerPlan(hash_index_host_bytes="0", cold_history=budget),
    )
    return TraversalArm(memory, preset)


def _bound_ordinary_queues(arms, graph, dense_geometry):
    """Share a certified reachability bound with ordinary full-BFS producers.

    The same start and labelled action underlie all arms. Every reachable
    state has an injective coordinate in *each* certified domain, even if
    some positions in that domain are unreachable. A hash owner can get
    every parent, so its safe bound does not divide by ranks or shards.
    """
    domains = [arm.rank_domain for arm in arms.values()
               if isinstance(arm.recipe, DenseTraversalRecipe)]
    if dense_geometry is not None:
        domains.append(dense_geometry[0])
    rows = min((d for d in domains if type(d) is int and d > 0), default=None)
    if rows is None:
        return
    edges = rows * graph.generator_count
    # GenericDistributedMemory bounds batch * generators below 2**31
    # and every queue by that product. Arena admission takes min(native,
    # cap), so a smaller certified ceiling cannot grow the chosen queue.
    # At INT_MAX the cap is redundant for all legal producer shapes.
    if not 0 < edges < (1 << 31) - 1:
        return
    for key, arm in arms.items():
        memory = arm.memory
        options = memory.launch_options
        # Leave Dense and its later owner/layout controls together. Certified
        # cyclic Dense already has a tighter bound from its local rank space.
        if (arm.preset != "balanced" or memory.backend not in ("segmented24", "permutation_bitmap")
                or options.get("bitmap_frontier") == "dense" or "queue_capacity" in options):
            continue
        arms[key] = replace(arm, memory=replace(memory, launch_options=dict(options, queue_capacity=edges)))


def compile_traversal_arms(graph, preset, baseline, resolve, capabilities, env, *,
                           balanced_key, automatic, compact_allowed, save_all_states, world,
                           dense=None, dense_geometry=None, dense_inventory=None, host_budget=None, cold_budget=None,
                           tmpfs_budget=None, same_host=False, rank_nodes=None, rotation_arm=None,
                           cyclic_phase_arm=None, coordinate_arms=(), excluded=None, deadline=None):
    """Form compatible full-traversal recipes before rank admission or timing."""
    balanced = baseline if preset == "balanced" else resolve("balanced")
    arms = {balanced_key: TraversalArm(balanced, "balanced")}
    if preset == "maxmemory" or (automatic and baseline.backend != "legacy"):
        capacity = baseline if preset == "maxmemory" else resolve("maxmemory")
        arms["capacity_default"] = TraversalArm(capacity, "maxmemory")

    reduction = []

    def reduction_proof():
        if not reduction:
            check = _coordinate_analysis_check(deadline, "GENERATOR_REDUCTION_DEADLINE")
            try:
                reduction.append(_has_redundant_actions(graph, capabilities, check))
            except (_CoordinateAnalysisExpired, MemoryError):
                reduction.append(False)
        return reduction[0]

    closure = []

    def reversible():
        if not closure:
            check = _coordinate_analysis_check(deadline, "HISTORY_CLOSURE_DEADLINE")
            try:
                closed = graph.inverse_closed(check=check) if check else graph.inverse_closed()
            except (_CoordinateAnalysisExpired, MemoryError):
                closed = None
            closure.append(closed)
        return closure[0]

    alternate = None
    if automatic:
        if rotation_arm is None:
            rotation_arm = distributed_rotation_arm(
                graph, preset, capabilities, env, world=world,
                compact_allowed=compact_allowed, save_all_states=save_all_states,
            )
        if rotation_arm is not None:
            arms[DENSE_WEIGHTED_ROTATION_ARM] = rotation_arm
        for coordinate_arm in (cyclic_phase_arm, *coordinate_arms):
            if coordinate_arm is not None:
                for phase in (coordinate_arm, *coordinate_arm.alternatives):
                    key = phase.recipe.candidate if phase.recipe is not None else DENSE_CYCLIC_PHASE_ARM
                    arms[key] = phase
        loop_free = _loop_free_hash_arm(
            graph, balanced, capabilities, env, world=world, save_all_states=save_all_states,
        )
        if loop_free is not None:
            arms[LOOP_FREE_HASH_ARM] = loop_free
        if (baseline.backend == "segmented24" and baseline.strategy == "batch"
                and not save_all_states and not explicit_frontier_environment(env)
                and capabilities.get("segmented_hash_history_retention_v1") is True
                and graph.action_kind == "permutation" and reversible() is True):
            # Keep the requested strategy, exchange and output. Native
            # admission sizes each retention policy against the live ranks.
            workers = replace(baseline.workers, hash_full_history="1")
            arms["hash_full_history"] = TraversalArm(replace(baseline, workers=workers), preset)
        hash_reference, hash_preset = ((baseline, preset) if baseline.backend == "segmented24"
                                       else (balanced, "balanced"))
        reduced = reduced_hash_generators(graph, hash_reference, capabilities, env,
                                          save_all_states=save_all_states, proof=reduction_proof)
        generation, exchange = _segmented_traversal_routes(
            graph, baseline, preset, capabilities, env, world=world, compact_allowed=compact_allowed,
            save_all_states=save_all_states, reduced=reduced,
        )
        if exchange is not None:
            key, arm = exchange
            arms[key] = arm
        alternate = alternate_hash_dedup(baseline, capabilities, env, save_all_states=save_all_states)
        arms.update(_compose_hash_recipes(
            hash_reference, alternate, reduced, preset, capabilities, env,
            reduced_preset=hash_preset, world=world, compact_allowed=compact_allowed,
        ))
        for key, memory in generation.items():
            arms[key] = TraversalArm(memory, preset)

    batch = alternate if alternate is not None and alternate.strategy == "batch" else baseline
    if (preset == "maxmemory" and batch.backend == "segmented24" and batch.strategy == "batch"
            and host_budget is not None):
        mapped = mapped_hash_index(batch, capabilities, env, host_budget(), save_all_states=save_all_states)
        if mapped is not None:
            arms["hash_index_mapped"] = TraversalArm(mapped, preset)
            if "MGBFS_SEGMENT_HASH_HOST_BYTES" not in env:
                hybrid = replace(mapped, workers=replace(mapped.workers, hash_index_vram_bytes=None))
                arms["hash_index_hybrid"] = TraversalArm(hybrid, preset)

    if (automatic and world > 1 and compact_allowed and not save_all_states
            and capabilities.get("segmented_packet_transport_v1") is True
            and capabilities.get("segmented_exact_exchange_v1") is True
            and not explicit_frontier_environment(env)
            and balanced.launch_options.get("transport") is None
            and "packet_slots" not in balanced.launch_options):
        if preset == "balanced":
            control = arms.get(compact_carousel_control(arms))
        else:
            # Keep Balanced's actual launch preset and representation. Its
            # one-slot recipe can share a name with a different MaxMemory arm.
            balanced_reduced = reduced_hash_generators(
                graph, balanced, capabilities, env, save_all_states=save_all_states, proof=reduction_proof,
            )
            routes, exchange = _segmented_traversal_routes(
                graph, balanced, "balanced", capabilities, env, world=world, compact_allowed=compact_allowed,
                save_all_states=save_all_states, reduced=balanced_reduced,
            )
            control = exchange[1] if exchange is not None else None
            if control is None and (key := compact_carousel_control(routes)) is not None:
                control = TraversalArm(routes[key], "balanced")
            if control is not None:
                arms[BALANCED_COMPACT_CONTROL_ARM] = control
        if control is not None and control.memory.launch_options.get("transport") == "compact":
            # Native admission charges the extra transport windows before launch.
            workers = replace(control.memory.workers, compact_packet_slots="3")
            arms[COMPACT_CAROUSEL_ARM] = replace(control, memory=replace(control.memory, workers=workers))

    # This also pins the device-only recipes on workers that previously
    # defaulted to 512 MiB of mapped RAM on every rank.
    if "MGBFS_SEGMENT_HASH_HOST_BYTES" not in env and bounded_hash_available(capabilities, env):
        for key, arm in arms.items():
            memory = arm.memory
            if (memory.backend == "segmented24" and memory.strategy == "batch"
                    and memory.workers.hash_index_host_bytes is None):
                workers = replace(memory.workers, hash_index_host_bytes="0")
                arms[key] = replace(arm, memory=replace(memory, workers=workers))

    if dense is not None:
        domain, certified = dense_geometry
        budgets = _dense_rank_budgets(dense_inventory) if dense_inventory and len(dense_inventory) == world else None
        for key, candidate in ranked_dense_arms(
            graph, dense, domain, capabilities, env, compact_allowed=compact_allowed,
            save_all_states=save_all_states, world=world, same_host=same_host, rank_nodes=rank_nodes, dense_budgets=budgets,
        ).items():
            arms[key] = TraversalArm(candidate.memory, preset if certified else "balanced", candidate.domain)
        if excluded is not None and dense.reason == "DENSE_COLOR_ONLY_CAPACITY":
            for arm, control in DENSE_COLOR_CONTROLS.items():
                if arm in arms and control not in arms:
                    excluded[control] = {
                        "status": "CAPACITY_SCREEN_REFUSED",
                        "reason": "THREE_PLANE_STORAGE_EXCEEDS_RANK_VRAM",
                    }
        if (automatic and compact_allowed and not save_all_states
                and ("ranked_dense" in arms or dense.workers.dense_color_bits == "2")
                and budgets
                and not explicit_frontier_environment(env)):
            if min(budgets) < max(budgets):
                # The even Dense screen accounts only for compulsory storage.
                # Weighted cuts and two-bit storage can pass different native
                # workspace checks, so keep both capacity candidates.
                weighted = _weighted_dense_candidate(graph, domain, budgets, capabilities, env)
                if weighted is not None:
                    arms[DENSE_WEIGHTED_INTERVAL_ARM] = TraversalArm(
                        weighted, preset if certified else "balanced", domain,
                    )
    if automatic and cold_history_available(capabilities, env, save_all_states=save_all_states):
        budgets = {COLD_HISTORY_ARM: cold_budget}
        if not save_all_states and capabilities.get(COLD_HISTORY_TMPFS_ABI) is True:
            budgets[TMPFS_HISTORY_ARM] = tmpfs_budget
        cold_reduction = (reduced is not None) if hash_reference.backend == "segmented24" else None
        for key, budget in budgets.items():
            if budget is None or (save_all_states and budget.archive_disk_bytes is None):
                continue
            cold = _cold_history_arm(graph, preset, budget, capabilities, reversible=reversible)
            if cold is None:
                continue
            arms[key] = cold
            if cold_reduction is None:
                # A bitmap or legacy reference does not certify the segmented
                # action even if a cold Batch recipe can execute it.
                cold_reduction = reduced_hash_generators(
                    graph, cold.memory, capabilities, env, save_all_states=save_all_states, proof=reduction_proof,
                ) is not None
            if cold_reduction:
                workers = replace(cold.memory.workers, reduce_generators="1")
                arms[COLD_HISTORY_REDUCED_ARMS[key]] = replace(cold, memory=replace(cold.memory, workers=workers))
    if automatic and not explicit_frontier_environment(env):
        _bound_ordinary_queues(arms, graph, dense_geometry)
    return arms


def choose_traversal_fallback(arms, admitted, candidates, rotations, *, default, balanced_key: str,
                              certified_dense, excluded=None):
    """Choose an exact production fallback from the shared admission outcomes."""
    from .execution_selection import admission_only_execution_eligible

    excluded = excluded or {}

    def incompatible(key):
        return excluded.get(key, {}).get("status") == "NATIVE_PLAN_INCOMPATIBLE"

    # Without a comparable completed pilot there is no evidence that the tiny
    # capacity queue buys memory or acceptable speed. Keep the admitted normal
    # route as the exact, explicitly unverified fallback; capacity-only recovery
    # remains available when the normal route cannot fit.
    fallback = (balanced_key if default == "capacity_default"
                and admitted.get(default) is True and admitted.get(balanced_key) is True else default)
    if certified_dense:
        for key in ("ranked_dense", "ranked_dense_product", LOCAL_DIRECT_RANK_ARM):
            if key in arms and admitted.get(key):
                fallback = key
                break
    if admitted.get(fallback) is False:
        in_memory = next((key for key in candidates
                          if key not in rotations
                          and key not in COLD_HISTORY_MEDIA
                          and admitted.get(key) is True
                          and admission_only_execution_eligible(key)), None)
        if in_memory is not None:
            fallback = in_memory
        elif not any(admitted.get(key) is None or incompatible(key)
                     for key in arms if key not in COLD_HISTORY_MEDIA):
            # Only capacity refusals can justify unmeasured cold-history recovery.
            # An incompatible implementation says nothing about its VRAM needs.
            fallback = next((key for key in COLD_HISTORY_MEDIA
                             if key in candidates and admitted.get(key) is True), fallback)
    safe = (admitted.get(default) is False and fallback in candidates and admitted.get(fallback) is True
            and admission_only_execution_eligible(fallback))
    return fallback, safe


def check_affine_generation_request(env, capabilities):
    """Refuse unsupported explicit requests before an older worker can ignore them."""
    binary = env.get(DENSE_AFFINE_BINARY_ENV)
    if binary not in (None, "0", "1"):
        raise ValueError("BITMAP_AFFINE_BINARY_OPTION")
    if binary == "1" and capabilities.get(BITMAP_AFFINE_BINARY_ABI) is not True:
        raise RuntimeError("BITMAP_AFFINE_BINARY_NATIVE_ABI_MISSING")
    sparse = env.get(DENSE_AFFINE_SPARSE_ENV)
    if sparse not in (None, "0", "1"):
        raise ValueError("BITMAP_AFFINE_SPARSE_OPTION")
    if binary == "1" and sparse == "1":
        raise ValueError("BITMAP_AFFINE_GENERATION_CONFLICT")
    if sparse == "1" and capabilities.get(BITMAP_AFFINE_SPARSE_ABI) is not True:
        raise RuntimeError("BITMAP_AFFINE_SPARSE_NATIVE_ABI_MISSING")
    mode = env.get(DENSE_AFFINE_PROGRAM_ENV, "auto")
    if mode not in ("auto", "delta"):
        raise ValueError("BITMAP_AFFINE_PROGRAM_OPTION")
    if mode == "delta":
        if binary != "1" and sparse != "1":
            raise ValueError("BITMAP_AFFINE_DELTA_REQUIRES_GENERATOR")
        if capabilities.get(BITMAP_AFFINE_DELTA_ABI) is not True:
            raise RuntimeError("BITMAP_AFFINE_DELTA_NATIVE_ABI_MISSING")
        if (env.get("MGBFS_DENSE_PRODUCT_RANK") == "0"
                or env.get("MGBFS_DENSE_XOR_PULL") not in (None, "0")
                or env.get("MGBFS_DENSE_XOR_PULL_GROUPED") == "1"):
            raise ValueError("BITMAP_AFFINE_DELTA_REQUIRES_DIRECT_PUSH")


def resolve_traversal_memory(graph, preset, capabilities, env, options, load_inventory, *,
                             default_backend="segmented24"):
    """Select storage and pass the same representation options to native admission."""
    options = dict(options)
    check_affine_generation_request(env, capabilities)
    layout_request = env.get(DENSE_AFFINE_LAYOUT_ENV)
    if layout_request not in (None, "0") and (
            not isinstance(layout_request, str) or len(layout_request.encode("utf-8")) > AFFINE_LAYOUT_REQUEST_BYTES):
        raise ValueError("AFFINE_LAYOUT_NATIVE_REQUEST_LIMIT")
    if bitmap_owner_interval_suffix(graph, options.get("bitmap_owner_layout")) is not None:
        require_bitmap_owner_interval_capability(graph, capabilities)
    backend = options.pop("memory_backend", None)
    strategy = options.pop("segment_strategy", None)
    if strategy is None:
        strategy = env.get("MGBFS_SEGMENT_STRATEGY")
    packed_affine = env.get(PACKED_AFFINE_ENV) not in (None, "0")
    if packed_affine:
        from .affine_packed import request_digest

        request_digest(env, capabilities)
        if (backend not in (None, "segmented24") or strategy not in (None, "batch")
                or not bounded_hash_available(capabilities, env)
                or options.get("bitmap_frontier", env.get("MGBFS_BITMAP_FRONTIER")) == "dense"
                or options.get("resident_alphabet8") is True
                or env.get("MGBFS_SEGMENT_RESIDENT_ALPHABET8") == "1"):
            raise ValueError("AFFINE_PACKED_REQUIRES_BATCH_EXACT_TRAVERSAL")
        backend, strategy = "segmented24", "batch"
    if "MGBFS_SEGMENT_HISTORY_DIRECTORY" in env:
        if backend not in (None, "segmented24") or strategy not in (None, "batch"):
            raise ValueError("EXACT_HISTORY_REQUIRES_BATCH_EXACT_TRAVERSAL")
        backend, strategy = "segmented24", "batch"
    frontier = options.get("bitmap_frontier", env.get("MGBFS_BITMAP_FRONTIER", "queue"))
    if frontier not in ("queue", "dense"):
        raise ValueError("BITMAP_FRONTIER_INVALID")
    if frontier == "dense":
        if backend not in (None, "permutation_bitmap") or strategy not in (None, "atomic"):
            raise ValueError("DENSE_BITMAP_REQUIRES_ATOMIC_BITMAP")
        backend = "permutation_bitmap"
    reason = "EXPLICIT_NATIVE_OPTIONS"
    if backend is None:
        bitmap_reason = _bitmap_reason(graph, preset, capabilities, env, options, load_inventory,
                                       strategy=strategy)
        backend = "permutation_bitmap" if bitmap_reason else default_backend
        reason = bitmap_reason or ("LEGACY_COMPATIBILITY" if backend == "legacy" else "SEGMENTED_EXACT_HISTORY")
    if strategy is None:
        if backend == "segmented24" and bounded_hash_available(capabilities, env):
            strategy, reason = "batch", "SEGMENTED_BOUNDED_HASH"
        elif backend == "segmented24" and capabilities.get("segmented_warp_hash_safe_v1") is True:
            strategy = "warp"
        else:
            strategy = "atomic"
    pack4_preset = "maxmemory" if reason == "HASH_FRONTIER_EXCEEDS_AVAILABLE_VRAM" else preset
    if backend == "permutation_bitmap" and strategy == "atomic" and graph.action["kind"] == "permutation":
        if _default_pack4(graph, pack4_preset, capabilities, env, options):
            options["bitmap_pack4"] = True
    if (preset == "maxmemory" and backend == "segmented24" and not packed_affine
            and "resident_alphabet8" not in options and "MGBFS_SEGMENT_RESIDENT_ALPHABET8" not in env
            and _resident_alphabet8_supported(graph, capabilities)):
        options["resident_alphabet8"] = True
    return TraversalMemory(backend, strategy, reason, options)
