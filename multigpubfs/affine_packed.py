"""Exact packed affine HASH request and execution contracts; no scalar rank."""

from dataclasses import dataclass
from hashlib import sha256
import json

PACKED_AFFINE_ABI = "segmented_affine_packed_v1"
PACKED_AFFINE_OUTPUT_ABI = "segmented_affine_packed_output_v1"
PACKED_AFFINE_STRUCTURAL_ABI = "segmented_affine_packed_structural_v1"
PACKED_AFFINE_ARCHIVE_ABI = "segmented_affine_packed_archive_v1"
PACKED_AFFINE_ENV = "MGBFS_SEGMENT_AFFINE_PACKED"
PACKED_AFFINE_EXPECTED_ENV = "MGBFS_SEGMENT_AFFINE_PACKED_EXPECTED"
PACKED_RESIDUE_ABI = "segmented_affine_packed_residue_v1"
PACKED_AFFINE_PROGRAMS = {
    "matrix": "matrix-left-gx",
    "cyclic": "cyclic-complete-local-tables",
    "permutation": "permutation-symbols",
    "matrix-structural": "matrix-structural",
    "matrix-residue": "matrix-residue",
}
PACKED_AFFINE_ADAPTERS = tuple(PACKED_AFFINE_PROGRAMS)
_PACKED_BASE_ARMS = frozenset(f"hash_affine_packed_{adapter}" for adapter in PACKED_AFFINE_ADAPTERS)
# The mapped variants are composed after a resource stop, outside the pilot catalog.
PACKED_AFFINE_MAPPED_ARMS = frozenset(f"{name}_mapped" for name in _PACKED_BASE_ARMS)
PACKED_AFFINE_ARMS = _PACKED_BASE_ARMS | PACKED_AFFINE_MAPPED_ARMS


def canonical(value):
    # Rust serde_json emits UTF-8 strings. Labels are part of this identity.
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def program_digest(value):
    return sha256(canonical({key: item for key, item in value.items() if key != "program_digest"}).encode()).hexdigest()


def key_byte_width(coordinates):
    """Native fixed-digit bitstring width, independent of scalar rank."""
    prime = coordinates.modulus if coordinates.adapter_kind == "matrix-residue" else coordinates.prime
    return max(1, (len(coordinates.basis) * (prime - 1).bit_length() + 7) // 8)


def certificate(graph, coordinates, *, bridge=None):
    """The native no-layout physical metadata from one already proved closure."""
    width, digits = len(coordinates.origin), len(coordinates.basis)
    adapter = coordinates.adapter_kind
    prime = coordinates.modulus if adapter == "matrix-residue" else coordinates.prime
    if adapter in ("matrix-left-gx", "matrix-residue"):
        kind, count, symbols = 0, 0, [0]
    elif adapter == "permutation-symbols":
        symbols = sorted(set(graph.start))
        kind, count = 1, len(symbols)
    elif adapter == "cyclic-complete-local-tables":
        kind, count, symbols = 2, graph.state_elements, list(graph.start)
        if len(coordinates.physical_components) != width:
            raise ValueError("AFFINE_PACKED_CYCLIC_INVERSE_MISSING")
    elif adapter == "matrix-structural":
        if (bridge is None or bridge.coordinates is not coordinates or bridge.graph_digest != graph.digest()):
            raise ValueError("AFFINE_PACKED_STRUCTURAL_INVERSE_MISSING")
        kind, count, symbols = 3, graph.state_elements, [0]
    else:
        raise ValueError("AFFINE_PACKED_ADAPTER_UNSUPPORTED")
    metadata = [prime, width, digits, kind, count, 0]
    metadata.extend(coordinates.origin)
    metadata.extend(coordinates.pivot_columns)
    metadata.extend(value for row in coordinates.basis for value in row)
    metadata[5] = len(metadata)
    if kind == 3:
        # This is the existing certified E,D,h inverse, not a second model.
        metadata = list(bridge.device_metadata)
    if kind == 2:
        base = len(metadata)
        metadata.extend([0] * (3 * width))
        for i, (positions, seed) in enumerate(coordinates.physical_components):
            metadata[base + 3*i:base + 3*i + 3] = [len(positions), len(metadata), len(symbols)]
            metadata.extend(positions)
            symbols.extend(seed)
    bits = (prime - 1).bit_length()
    value = dict(schema=1, prime=prime, rank_digits=digits, digit_bits=bits,
        key_bytes=key_byte_width(coordinates), original_elements=graph.state_elements,
        adapter=adapter, origin=list(coordinates.origin), pivot_columns=list(coordinates.pivot_columns),
        basis=[list(row) for row in coordinates.basis],
        move_linear=[[list(row) for row in matrix] for matrix in coordinates.move_linear],
        move_deltas=[list(row) for row in coordinates.move_deltas],
        original_generators=graph.generator_names, packing="le-bitstring-bytes-v1",
        full_reachable_orbit_certified=coordinates.full_orbit,
        domain_kind=("closed-modular-box" if adapter == "matrix-residue" else "invariant-affine-hull"), source_graph_digest=graph.digest(),
        source_metadata=metadata, source_symbols=symbols)
    value["program_digest"] = program_digest(value)
    return value


def validate_certificate(value, expected=None):
    if not isinstance(value, dict):
        return False
    digest = value.get("program_digest")
    try:
        matches = (expected is None or digest == expected) if isinstance(expected, str) else (
            expected is None or canonical(value) == canonical(expected))
        actual_digest = program_digest(value)
    except (TypeError, ValueError):
        return False
    return (isinstance(digest, str) and len(digest) == 64
        and all(char in "0123456789abcdef" for char in digest)
        and digest == actual_digest
        and matches)


@dataclass(frozen=True)
class PackedAffineHashRecipe:
    adapter: str
    certificate_json: str
    archive: bool = False
    mapped_index: bool = False

    @property
    def candidate(self):
        base = f"hash_affine_packed_{self.adapter}"
        return f"{base}_mapped" if self.mapped_index else base

    @property
    def certificate(self):
        return json.loads(self.certificate_json)

    def evidence(self):
        return dict(kind="packed-affine-hash", candidate=self.candidate, adapter=self.adapter,
            coordinate_certificate=self.certificate, archive=self.archive,
            scalar_rank_domain=None, equality="all-key-bytes", state_bytes=1,
            resident_elements=self.certificate["key_bytes"], source_elements=self.certificate["original_elements"])


def execution_evidence(report, expected, *, archive=False):
    """Require every physical rank's actual generation/claim/output proof."""
    if not validate_certificate(expected):
        return None
    ranks = report.get("segment_memory_by_rank")
    devices = report.get("devices")
    if (not isinstance(ranks, list) or not ranks or not isinstance(devices, (list, tuple))
            or len(ranks) != len(devices)):
        return None
    proofs, exercised = [], False
    for index, (rank, device) in enumerate(zip(ranks, devices)):
        if not isinstance(rank, dict) or rank.get("rank") != index or rank.get("device") != device:
            return None
        actual = rank.get("affine_packed")
        proof = rank.get("affine_packed_execution")
        if (not validate_certificate(actual, expected) or not isinstance(proof, dict)
                or any(type(proof.get(key)) is not int for key in (
                    "state_bytes", "elements", "source_elements", "original_generators"))
                or proof.get("program_digest") != expected["program_digest"]
                or proof.get("generation") != "cuda-packed-affine-delta-rows-v1"
                or proof.get("equality") != "all-key-bytes"
                or proof.get("state_bytes") != 1 or proof.get("elements") != expected["key_bytes"]
                or proof.get("source_elements") != expected["original_elements"]
                or proof.get("original_generators") != len(expected["original_generators"])
                or proof.get("original_output") != "gpu-original-i64-v1"
                or type(proof.get("route_launches")) is not int
                or not 0 <= proof["route_launches"] < 1 << 64
                or archive and proof.get("archive_output") != "gpu-original-i64-v1"):
            return None
        exercised |= proof["route_launches"] > 0
        # Pilot and full BFS have different launch counts. Bind only the
        # validated execution identity; retain counters in the original report.
        identity = {key: proof[key] for key in (
            "generation", "equality", "state_bytes", "elements", "source_elements",
            "program_digest", "original_generators", "original_output")}
        if archive:
            identity["archive_output"] = proof["archive_output"]
        proofs.append(identity)
    if not exercised and any(type(size) is int and size > 0 for size in report.get("layer_sizes", ())[1:]):
        return None
    return dict(program_digest=expected["program_digest"], shape=proofs)


def check_admission(admission, expected):
    """The representation must already determine native graph-info/plan sizing."""
    if not validate_certificate(admission.get("affine_packed"), expected):
        raise RuntimeError("AFFINE_PACKED_ADMISSION_PROGRAM_MISMATCH")
    actual = admission["affine_packed"]
    plans = admission.get("rank_plans", (admission.get("plan"),))
    resident = dict(codec="affine-packed-v1", source_elements=actual["original_elements"],
                    key_bytes=actual["key_bytes"], program_digest=actual["program_digest"])
    if not plans or any(not isinstance(plan, dict)
                        or type(plan.get("elements")) is not int or type(plan.get("state_bytes")) is not int
                        or plan.get("elements") != actual["key_bytes"]
                        or plan.get("state_bytes") != 1 or plan.get("resident_state") != resident for plan in plans):
        raise RuntimeError("AFFINE_PACKED_ADMISSION_RESIDENT_LAYOUT_MISMATCH")


def request_digest(env, capabilities, *, archive=False, path=False):
    adapter = env.get(PACKED_AFFINE_ENV)
    if adapter in (None, "0"):
        if PACKED_AFFINE_EXPECTED_ENV in env:
            raise ValueError("AFFINE_PACKED_EXPECTED_WITHOUT_ADAPTER")
        return None
    if adapter not in PACKED_AFFINE_ADAPTERS:
        raise ValueError("AFFINE_PACKED_ADAPTER_UNSUPPORTED")
    if path:
        raise ValueError("AFFINE_PACKED_PATH_UNAVAILABLE")
    needed = [PACKED_AFFINE_ABI, PACKED_AFFINE_OUTPUT_ABI]
    if adapter == "matrix-structural":
        needed.append(PACKED_AFFINE_STRUCTURAL_ABI)
    if adapter == "matrix-residue":
        needed.append(PACKED_RESIDUE_ABI)
    if archive:
        needed.extend((PACKED_AFFINE_ARCHIVE_ABI, "graph_save_all_states_v1"))
    if not all(capabilities.get(feature) is True for feature in needed):
        raise RuntimeError("AFFINE_PACKED_NATIVE_ABI_UNAVAILABLE")
    digest = env.get(PACKED_AFFINE_EXPECTED_ENV)
    if (not isinstance(digest, str) or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)):
        raise ValueError("AFFINE_PACKED_PROGRAM_EXPECTED_REQUIRED")
    return digest


def check_execution(report, expected_digest, *, archive=False):
    ranks = report.get("segment_memory_by_rank", ())
    first = ranks[0].get("affine_packed") if ranks and isinstance(ranks[0], dict) else None
    if (not validate_certificate(first, expected_digest)
            or execution_evidence(report, first, archive=archive) is None):
        raise RuntimeError("AFFINE_PACKED_EXECUTION_RECEIPT_MISMATCH")
