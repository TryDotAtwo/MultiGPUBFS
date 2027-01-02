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
PACKED_SPARSE_ROWS_ENV = "MGBFS_SEGMENT_AFFINE_SPARSE_ROWS"
PACKED_SPARSE_ROWS_ABI = "segmented_affine_packed_sparse_rows_v2"
PACKED_SPARSE_ROWS_LAYOUT = "sparse-changed-delta-rows-v2"
PACKED_RESIDUE_ABI = "segmented_affine_packed_residue_v1"
PACKED_ROOTED_BOX_ABI = "segmented_affine_packed_rooted_box_v1"
PACKED_ROOTED_SPARSE_ABI = "segmented_affine_packed_rooted_sparse_v2"
PACKED_ROOTED_SYNCHRONY_ABI = "segmented_affine_packed_rooted_synchrony_v3"
PACKED_IDEAL_ABI = "segmented_affine_packed_ideal_v1"
PACKED_AFFINE_PROGRAMS = {
    "matrix": "matrix-left-gx",
    "cyclic": "cyclic-complete-local-tables",
    "permutation": "permutation-symbols",
    "matrix-structural": "matrix-structural",
    "matrix-residue": "matrix-residue",
    "matrix-rooted-sparse": "matrix-rooted-sparse",
    "matrix-rooted-synchrony": "matrix-rooted-synchrony",
    "matrix-rooted-ideal": "matrix-rooted-ideal",
    "matrix-rooted-synchrony-ideal": "matrix-rooted-synchrony-ideal",
}
PACKED_AFFINE_ADAPTERS = tuple(PACKED_AFFINE_PROGRAMS)
_PACKED_BASE_ARMS = frozenset(f"hash_affine_packed_{adapter}{suffix}{layout}" for adapter in PACKED_AFFINE_ADAPTERS
                              for suffix in ("","_reduced") for layout in ("","_sparse_rows"))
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


# v1 native ABI: permutation_bitmap/affine.rs MAX_PROGRAM (u64 words)
# and affine_packed.rs PackedAffine::program_bytes. This is a wire/program
# limit, not a performance heuristic or an estimate of peak GPU memory.
NATIVE_PACKED_PROGRAM_LIMIT = 8192 * 8
PACKED_DYNAMIC_PROGRAM_ABI = "segmented_affine_packed_dynamic_program_v1"
PACKED_WIDE_PAYLOAD_ABI = "segmented_affine_packed_wide_payload_v1"
PACKED_SEPARATE_PAYLOAD = "separate-exact-byte-soa-v1"
PACKED_RANK_DIGITS_LIMIT = 256
PACKED_KEY_BYTES_LIMIT = PACKED_RANK_DIGITS_LIMIT * 4
PACKED_GENERATOR_REDUCTION_ABI = "segmented_affine_packed_generator_reduction_v1"
PACKED_SHARED_OUTPUT_ABI = "segmented_affine_packed_shared_output_v1"
PACKED_STORAGE_LEGACY = "live-host-and-native-vram-v1"
PACKED_STORAGE_SHARED = "live-host-and-native-vram-shared-output-v1"
_PACKED_ROLLING_PROOFS = frozenset(("physical-inverse-closed", "packed-affine-hull-inverse-closed-v1"))
PACKED_MAX_PROGRAM_BYTES = "segmented_affine_packed_max_program_bytes"
PACKED_MAX_KEY_BYTES = "segmented_affine_packed_max_key_bytes"
PACKED_MAX_RANK_DIGITS = "segmented_affine_packed_max_rank_digits"


def packed_native_limits(capabilities):
    """Respect negotiated worker limits; default to the historical v1 ABI.

    A zero byte cap denotes resource-admitted programs only with the new
    capability. No larger bound is assumed from a worker's version name.
    """
    key=capabilities.get(PACKED_MAX_KEY_BYTES,24)
    rank=capabilities.get(PACKED_MAX_RANK_DIGITS,256)
    dynamic=capabilities.get(PACKED_DYNAMIC_PROGRAM_ABI) is True
    program=capabilities.get(PACKED_MAX_PROGRAM_BYTES,0 if dynamic else NATIVE_PACKED_PROGRAM_LIMIT)
    if any(type(v) is not int or v<=0 for v in (key,rank)) or type(program) is not int or program<0 or program==0 and not dynamic:
        raise ValueError("AFFINE_PACKED_NATIVE_LIMIT_INVALID")
    rank=min(rank,PACKED_RANK_DIGITS_LIMIT)
    # Wide payload requires an explicit negotiated route capability.
    # Four bytes per admitted u32 digit is the exact upper geometry.
    key_cap=rank*4 if capabilities.get(PACKED_WIDE_PAYLOAD_ABI) is True else 24
    return min(key,key_cap),rank,(None if dynamic and program==0 else min(program,NATIVE_PACKED_PROGRAM_LIMIT) if not dynamic else program)


def packed_limit_record(capabilities):
    key,rank,program=packed_native_limits(capabilities)
    return {PACKED_MAX_KEY_BYTES:key,PACKED_MAX_RANK_DIGITS:rank,
            PACKED_MAX_PROGRAM_BYTES:0 if program is None else program}


def intersect_packed_limit_records(records, *, dynamic, wide=False):
    """The weakest advertised limit, with legacy defaults for old peers."""
    values=[packed_native_limits(dict(row, **{PACKED_DYNAMIC_PROGRAM_ABI:dynamic or
        row.get(PACKED_MAX_PROGRAM_BYTES)==0,PACKED_WIDE_PAYLOAD_ABI:wide})) for row in records]
    key=min(v[0] for v in values);rank=min(v[1] for v in values)
    limits=[v[2] for v in values if v[2] is not None]
    if not dynamic:limits.append(NATIVE_PACKED_PROGRAM_LIMIT)
    return {PACKED_MAX_KEY_BYTES:key,PACKED_MAX_RANK_DIGITS:rank,
            PACKED_MAX_PROGRAM_BYTES:min(limits) if limits else 0}


def _program_bytes(digits, generators, outputs, transition_nnz, decode_nnz, table_entries):
    lengths = ((generators * digits + 1, 8), (transition_nnz, 4),
               (transition_nnz, 4), (generators * digits, 4),
               (outputs + 1, 8), (decode_nnz, 4), (decode_nnz, 4),
               (outputs, 4), (outputs, 8), (outputs, 4), (table_entries, 8))
    return 152 + 8 + sum(max(1, length) * width for length, width in lengths)


def _transition_geometry(digits, generators, maps, deltas, *, check=lambda:None):
    """Native rows are deltas relative to the unchanged parent digit."""
    nnz=changed=0
    for move, bias in zip(maps,deltas):
        check()
        for i,row in enumerate(move):
            count=sum(value!=int(i==j) for j,value in enumerate(row))
            nnz+=count
            changed+=bool(count or bias[i])
    return nnz,changed


def _transition_bytes(digits,generators,nnz,changed,*,sparse=False):
    lengths=(((generators+1)+(changed+1),8),(changed+nnz,4),(nnz,4),(changed,4)) if sparse else (
        (generators*digits+1,8),(nnz,4),(nnz,4),(generators*digits,4))
    return sum(max(1,length)*width for length,width in lengths)


def _select_program_geometry(digits,generators,outputs,nnz,changed,decode_nnz,table_entries,*,allow_sparse_rows=False):
    full=_program_bytes(digits,generators,outputs,nnz,decode_nnz,table_entries)
    v1=_transition_bytes(digits,generators,nnz,changed)
    v2=_transition_bytes(digits,generators,nnz,changed,sparse=True)
    if allow_sparse_rows and v2<v1:
        return full-v1+v2,dict(transition_layout=PACKED_SPARSE_ROWS_LAYOUT,
            transition_rows=changed,proof_full_program_bytes=full)
    return full,{}


def native_program_floor(graph, coordinates, *, generators=None):
    """Mandatory descriptor arrays alone, before serializing a proof."""
    return _program_bytes(len(coordinates.basis), graph.generator_count if generators is None else generators,
                          graph.state_elements, 0, 0, 0)


def reduced_route_labels(maps, deltas, *, check=lambda:None):
    """First representatives of nonidentity certified maps, retaining one loop
    for a singleton. Original graph labels and multiplicities are unchanged."""
    if not maps or len(maps)!=len(deltas):
        raise ValueError("AFFINE_PACKED_PROGRAM_SHAPE")
    labels, seen = [], set()
    for label, (move, delta) in enumerate(zip(maps,deltas)):
        check()
        if not any(delta) and all(value==int(i==j) for i,row in enumerate(move)
                                  for j,value in enumerate(row)):
            continue
        key = (tuple(tuple(row) for row in move), tuple(delta))
        if key not in seen:
            seen.add(key)
            labels.append(label)
    return labels or [0]


def native_program_geometry(proof, *, deadline=None, shared_output=False, reduced=False, allow_sparse_rows=False):
    """Count exact native v1 sparse delta, inverse, and table arrays.

    The certificate is unchanged. The count is not a scalar-rank bound,
    serialized JSON size, or a physical peak. Structural output rows are
    the *composed* sparse D B modulo p; counting D or B separately would
    reject valid cancellations or accept an oversized compiled inverse.
    """
    from time import monotonic
    from .affine_coordinates import AffineBudgetExceeded

    def check():
        if deadline is not None and monotonic() >= deadline:
            raise AffineBudgetExceeded("AFFINE_COMPILE_DEADLINE")

    p, r, outputs = proof["prime"], proof["rank_digits"], proof["original_elements"]
    if proof.get("schema") in (2,3,4,5):
        from .rooted_sparse_packed import compact_shape
        labels,nnz,changed,_,decoder=compact_shape(proof,reduced=reduced,decode_nnz=True)
        size,layout=_select_program_geometry(r,len(labels),outputs,nnz,changed,decoder,0,
            allow_sparse_rows=allow_sparse_rows)
        if proof.get("schema") in (4,5):size+=8*(r+1)
        chunk=max(1,min(1024,(128*1024)//(outputs*8))) if shared_output else 1024
        result=dict(native_program_bytes=size,native_generator_bytes=size+outputs*8*chunk+8,
                    transition_nnz=nnz,decode_nnz=decoder,table_entries=0,**layout)
        if shared_output:result["output_chunk_rows"]=chunk
        if reduced:result["route_labels"]=labels
        return result
    if type(outputs) is not int or not 0 < outputs < 1<<32:
        raise ValueError("AFFINE_PACKED_PROGRAM_SHAPE")
    basis, maps = proof["basis"], proof["move_linear"]
    if len(basis) != r or len(maps) != len(proof["original_generators"]):
        raise ValueError("AFFINE_PACKED_PROGRAM_SHAPE")
    deltas=proof["move_deltas"]
    route_labels = reduced_route_labels(maps,deltas,check=check) if reduced else None
    if route_labels is not None:
        maps = [maps[label] for label in route_labels]
        deltas = [deltas[label] for label in route_labels]
    transition_nnz,changed_rows=_transition_geometry(r,len(maps),maps,deltas,check=check)
    meta = proof["source_metadata"]
    ambient, kind, at = meta[1], meta[3], meta[5]
    if len(meta) < at or any(len(row) != ambient for row in basis):
        raise ValueError("AFFINE_PACKED_PROGRAM_SHAPE")
    table_entries = 0
    if kind in (0, 1):
        if ambient != outputs:
            raise ValueError("AFFINE_PACKED_PROGRAM_SHAPE")
        decode_nnz = sum(value != 0 for row in basis for value in row)
        if kind == 1:
            # The shared-table ABI uses the same signed alphabet for all
            # output rows. Legacy workers store a separate copy per row.
            table_entries = len(proof["source_symbols"]) * (1 if shared_output else outputs)
    elif kind == 2:
        active = 0
        decode_nnz = 0
        for axis in range(ambient):
            check()
            length = meta[at + 3 * axis]
            active += length
            decode_nnz += length * sum(vector[axis] != 0 for vector in basis)
        if active > outputs:
            raise ValueError("AFFINE_PACKED_PROGRAM_SHAPE")
        # Every active position has p exact decoded values; fixed positions
        # use one signed i64 table entry and have no nonzero coefficients.
        # One periodic source sequence of p + (p-1) entries per
        # active component suffices for all length-p cyclic windows.
        table_entries = (ambient * (2*p-1) if shared_output else active*p) + outputs-active
    elif kind == 3:
        # Certified metadata: version,width,E_nnz,D_nnz,h,CSR(E),CSR(D).
        if tuple(meta[at:at + 2]) != (1, outputs):
            raise ValueError("AFFINE_PACKED_PROGRAM_SHAPE")
        e_nnz, d_nnz = meta[at + 2:at + 4]
        start = at + 4 + outputs + ambient + 1 + 2 * e_nnz
        offsets = meta[start:start + outputs + 1]
        entries = meta[start + outputs + 1:]
        if (len(offsets) != outputs + 1 or offsets[0] != 0 or offsets[-1] != d_nnz
                or len(entries) != 2 * d_nnz):
            raise ValueError("AFFINE_PACKED_PROGRAM_SHAPE")
        decode_nnz = 0
        for first, last in zip(offsets, offsets[1:]):
            check()
            row = tuple((entries[2 * i], entries[2 * i + 1]) for i in range(first, last))
            decode_nnz += sum(sum(coef * vector[axis] for axis, coef in row) % p != 0
                              for vector in basis)
    else:
        raise ValueError("AFFINE_PACKED_PROGRAM_SHAPE")
    check()
    size,layout = _select_program_geometry(r,len(maps),outputs,transition_nnz,changed_rows,decode_nnz,table_entries,
        allow_sparse_rows=allow_sparse_rows)
    # Native state_archive::CHUNK_BYTES and the existing decoder cap.
    # Old workers allocated 1024 rows even when they already decoded less.
    chunk_rows = max(1,min(1024,(128*1024)//(outputs*8))) if shared_output else 1024
    result=dict(native_program_bytes=size, native_generator_bytes=size + outputs * 8 * chunk_rows + 8,
                transition_nnz=transition_nnz, decode_nnz=decode_nnz, table_entries=table_entries,**layout)
    if shared_output:
        result["output_chunk_rows"]=chunk_rows
    if reduced:
        result["route_labels"]=route_labels
    return result


def native_geometry_for_coordinates(graph, coordinates, *, bridge=None, deadline=None, shared_output=False, reduced=False, allow_sparse_rows=False):
    """Use the same count without copying/hashing an over-budget wire proof.

    Only already-certified coordinate data is consumed. The small descriptor
    below contains references, not a substitute or published certificate.
    """
    adapter = coordinates.adapter_kind
    p = coordinates.modulus if adapter == "matrix-residue" else coordinates.prime
    r, ambient = len(coordinates.basis), len(coordinates.origin)
    symbols = ()
    if adapter in ("matrix-left-gx", "matrix-residue"):
        meta = (p, ambient, r, 0, 0, 6)
    elif adapter == "permutation-symbols":
        symbols = tuple(sorted(set(graph.start)))
        meta = (p, ambient, r, 1, len(symbols), 6)
    elif adapter == "cyclic-complete-local-tables":
        if len(coordinates.physical_components) != ambient:
            raise ValueError("AFFINE_PACKED_CYCLIC_INVERSE_MISSING")
        meta = (p, ambient, r, 2, graph.state_elements, 6) + tuple(
            item for positions, _ in coordinates.physical_components for item in (len(positions), 0, 0))
    elif adapter == "matrix-structural":
        if (bridge is None or bridge.coordinates is not coordinates or bridge.graph_digest != graph.digest()):
            raise ValueError("AFFINE_PACKED_STRUCTURAL_INVERSE_MISSING")
        meta = bridge.device_metadata
    else:
        raise ValueError("AFFINE_PACKED_ADAPTER_UNSUPPORTED")
    return native_program_geometry(dict(prime=p, rank_digits=r, original_elements=graph.state_elements,
        basis=coordinates.basis, move_linear=coordinates.move_linear, move_deltas=coordinates.move_deltas, original_generators=coordinates.labels,
        source_metadata=meta, source_symbols=symbols), deadline=deadline,shared_output=shared_output,reduced=reduced,
        allow_sparse_rows=allow_sparse_rows)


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


def wide_key_geometry(value):
    """Check the exact u32 digit word bound, not the 24-byte inline record."""
    width,rank,q,bits=(value.get(k) for k in ("key_bytes","rank_digits","prime","digit_bits"))
    if not (all(type(v) is int for v in (width,rank,q,bits)) and 24<width<=PACKED_KEY_BYTES_LIMIT
            and 0<=rank<=PACKED_RANK_DIGITS_LIMIT and 2<=q<=0xffffffff
            and bits==(q-1).bit_length()):return False
    if value.get("schema") in (4,5):
        div=value.get("digit_divisors")
        return (isinstance(div,list) and len(div)==rank and all(type(d) is int and d>0 and q%d==0 for d in div)
                and width==max(1,(sum((q//d-1).bit_length() for d in div)+7)//8))
    return width==max(1,(rank*bits+7)//8)



def validate_certificate(value, expected=None):
    if not isinstance(value, dict):
        return False
    digest = value.get("program_digest")
    try:
        matches = (expected is None or digest == expected) if isinstance(expected, str) else (
            expected is None or canonical(value) == canonical(expected))
        if value.get("schema") in (2,3,4,5):
            from .rooted_sparse_packed import compact_shape
            compact_shape(value)
        actual_digest = program_digest(value)
    except (TypeError, ValueError,KeyError,IndexError,OverflowError):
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
    reduced: bool = False
    sparse_rows: bool = False

    @property
    def candidate(self):
        base = f"hash_affine_packed_{self.adapter}" + ("_reduced" if self.reduced else "") + ("_sparse_rows" if self.sparse_rows else "")
        return f"{base}_mapped" if self.mapped_index else base

    @property
    def certificate(self):
        return json.loads(self.certificate_json)

    def evidence(self):
        value=dict(kind="packed-affine-hash", candidate=self.candidate, adapter=self.adapter,
            coordinate_certificate=self.certificate, archive=self.archive, reduced=self.reduced,
            scalar_rank_domain=None, equality="all-key-bytes", state_bytes=1,
            resident_elements=self.certificate["key_bytes"], source_elements=self.certificate["original_elements"])
        if self.sparse_rows:value["sparse_rows"]=True
        return value


def execution_evidence(report, expected, *, archive=False, reduced=None, sparse_rows=None):
    """Require every physical rank's actual generation/claim/output proof."""
    if not validate_certificate(expected):
        return None
    ranks = report.get("segment_memory_by_rank")
    devices = report.get("devices")
    if (not isinstance(ranks, list) or not ranks or not isinstance(devices, (list, tuple))
            or len(ranks) != len(devices)):
        return None
    proofs, exercised = [], False
    expected_labels = None
    if reduced is True or reduced is None and any(isinstance(rank,dict)
            and isinstance(rank.get("affine_packed_execution"),dict)
            and rank["affine_packed_execution"].get("route_labels") is not None for rank in ranks):
        try:
            if expected.get("schema") in (2,3,4,5):
                from .rooted_sparse_packed import compact_shape
                labels=compact_shape(expected,reduced=True)[0]
            else:labels = reduced_route_labels(expected["move_linear"],expected["move_deltas"])
        except (KeyError,TypeError,ValueError):
            return None
        if len(labels) != len(expected["original_generators"]):
            expected_labels = labels

    expect_layout=None
    if sparse_rows is True or sparse_rows is None and any(isinstance(rank,dict)
            and isinstance(rank.get("affine_packed_execution"),dict)
            and ("transition_layout" in rank["affine_packed_execution"] or "transition_rows" in rank["affine_packed_execution"]) for rank in ranks):
        try:
            r=expected["rank_digits"]
            if expected.get("schema") in (2,3,4,5):
                from .rooted_sparse_packed import compact_shape
                labels,nnz,changed,_=compact_shape(expected,reduced=expected_labels is not None)
                g=len(labels)
            else:
                maps=expected["move_linear"];deltas=expected["move_deltas"]
                if expected_labels is not None:
                    maps=[maps[i] for i in expected_labels];deltas=[deltas[i] for i in expected_labels]
                g=len(maps);nnz,changed=_transition_geometry(r,g,maps,deltas)
            if _transition_bytes(r,g,nnz,changed,sparse=True)>=_transition_bytes(r,g,nnz,changed):return None
            expect_layout=changed
        except (KeyError,TypeError,ValueError,IndexError):return None
    local_label_geometry=None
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
        if expected.get("schema") in (4,5) and (proof.get("variable_ideal_key") is not True or type(proof.get("packed_future_membership_supported")) is not bool):return None
        if expected["key_bytes"]>24 and (not wide_key_geometry(expected)
                or proof.get("route_payload")!=PACKED_SEPARATE_PAYLOAD
                or type(proof.get("route_payload_bytes")) is not int
                or proof["route_payload_bytes"]!=expected["key_bytes"]):
            return None
        if expect_layout is not None:
            if (proof.get("transition_layout")!=PACKED_SPARSE_ROWS_LAYOUT or
                    type(proof.get("transition_rows")) is not int or proof["transition_rows"]!=expect_layout):
                return None
        elif "transition_layout" in proof or "transition_rows" in proof:return None
        route_labels = proof.get("route_labels")
        if (route_labels is not None and (route_labels != expected_labels
                or any(type(x) is not int for x in route_labels))
                or reduced is True and route_labels != expected_labels):
            return None
        history=proof.get("rolling_history_proof")
        if history is not None and (not isinstance(history,str) or history not in _PACKED_ROLLING_PROOFS or rank.get("banks")!=3):
            return None
        age=rank.get("return_radius_history")
        if age is not None:
            if not isinstance(age,dict) or archive or rank.get("banks")!=1:
                return None
            certificate=age.get("certificate")
            retired,total=age.get("retired_rows"),age.get("all_time_distinct_rows")
            if (not isinstance(certificate,dict) or
                    certificate.get("model") not in ("positive-return-packed-affine-ring-v1",
                                                      "positive-return-packed-translation-ring-v1",
                                                      "positive-return-packed-sparse-ring-v1") or
                    (certificate.get("model")=="positive-return-packed-sparse-ring-v1"
                     and expected.get("schema") not in (2,3,4,5)) or
                    certificate.get("packed_program_digest")!=expected["program_digest"] or
                    type(retired) is not int or type(total) is not int or not 0<=retired<=total<1<<64):
                return None
            if retired:
                radius=certificate.get("radius")
                bounds=certificate.get("per_distinct_label_bounds")
                if (type(radius) is not int or not 0<=radius<1<<64 or not isinstance(bounds,list) or not bounds
                        or len(bounds)>len(expected["original_generators"])
                        or (certificate["model"]=="positive-return-packed-sparse-ring-v1"
                            and len(bounds)!=(len(expected_labels) if expected_labels is not None
                                              else len(expected["original_generators"])))
                        or any(type(x) is not int or not 0<=x<=radius for x in bounds) or max(bounds)!=radius):
                    return None
        image=rank.get("future_history")
        if image is not None:
            if (expected.get("schema") in (4,5) and proof.get("packed_future_membership_supported") is not True or not isinstance(image,dict) or archive or rank.get("banks")!=1 or image.get("route_labels")!=route_labels
                    or route_labels is not None and (not isinstance(image.get("route_labels"),list) or any(type(v) is not int for v in image["route_labels"]))):
                return None
            cost=image.get("cost")
            retired,total=image.get("retired_rows"),image.get("all_time_distinct_rows")
            if (not isinstance(cost,dict) or cost.get("model") not in ("packed-homogeneous-span-v1","packed-homogeneous-image-union-v1","packed-product-coset-v1","packed-product-coset-union-v1","packed-stream-homogeneous-span-v1","packed-stream-homogeneous-union-v1","packed-local-homogeneous-union-v1","packed-root-homogeneous-span-v1","packed-root-homogeneous-union-v1")
                    or (cost.get("model") in ("packed-product-coset-v1","packed-product-coset-union-v1","packed-stream-homogeneous-span-v1","packed-stream-homogeneous-union-v1","packed-local-homogeneous-union-v1","packed-root-homogeneous-span-v1","packed-root-homogeneous-union-v1") and expected.get("schema") not in (2,3,4,5))
                    or cost.get("packed_program_digest")!=expected["program_digest"]
                    or type(retired) is not int or type(total) is not int or not 0<=retired<=total<1<<64
                    or type(cost.get("image_retired_rows")) is not int or cost.get("image_retired_rows")!=retired):
                return None
            if cost["model"] in ("packed-homogeneous-image-union-v1","packed-product-coset-union-v1","packed-stream-homogeneous-union-v1","packed-local-homogeneous-union-v1","packed-root-homogeneous-union-v1"):
                if (type(cost.get("union_steps")) is not int or cost["union_steps"]<=0
                        or type(cost.get("cover_branches")) is not int or cost["cover_branches"]<=0
                        or type(cost.get("union_payload_bytes")) is not int or cost["union_payload_bytes"]<=0):
                    return None
                if cost["model"]=="packed-product-coset-union-v1" and cost["union_steps"]!=1:
                    return None
                if cost["model"]=="packed-stream-homogeneous-union-v1":
                    local,dense=cost.get("stream_union_local_labels"),cost.get("stream_union_dense_labels")
                    if (type(cost.get("stream_union_steps")) is not int or cost["stream_union_steps"]!=1 or
                        type(local) is not int or type(dense) is not int or local<0 or dense<0 or
                        local+dense!=(len(expected_labels) if expected_labels is not None else len(expected["original_generators"]))):
                        return None
                if cost["model"]=="packed-local-homogeneous-union-v1":
                    cha=cost.get("local_union_max_changed");scratch=cost.get("local_union_scratch_bytes");labels=cost.get("local_union_labels")
                    if local_label_geometry is None:
                        try:
                            from .rooted_sparse_packed import compact_shape
                            active,_,_,_,rows=compact_shape(expected,reduced=expected_labels is not None,label_rows=True)
                            local_label_geometry=(len(active),max(rows))
                        except (KeyError,TypeError,ValueError):return None
                    if (type(cost.get("local_union_steps")) is not int or cost["local_union_steps"]!=1 or
                        type(cost.get("local_union_attempts")) is not int or cost["local_union_attempts"]<=0 or
                        type(labels) is not int or type(cha) is not int or (labels,cha)!=local_label_geometry or type(scratch) is not int or scratch<=0):
                        return None
                if cost["model"] in ("packed-product-coset-union-v1","packed-stream-homogeneous-union-v1","packed-local-homogeneous-union-v1","packed-root-homogeneous-union-v1") and cost["cover_branches"]>(len(expected_labels) if expected_labels is not None else len(expected["original_generators"])):
                    return None
            if cost["model"] in ("packed-root-homogeneous-span-v1","packed-root-homogeneous-union-v1"):
                cols=cost.get("packed_root_columns");growth=cost.get("packed_root_growth");attempts=cost.get("packed_root_attempts")
                if (type(cols) is not int or not 0<cols<=expected["rank_digits"]+1 or type(growth) is not int or growth<0 or
                        type(attempts) is not int or attempts<=0):return None
                if cost["model"]=="packed-root-homogeneous-union-v1":
                    local,dense=cost.get("stream_union_local_labels"),cost.get("stream_union_dense_labels")
                    if (type(cost.get("packed_root_union_steps")) is not int or cost["packed_root_union_steps"]!=1 or
                        type(local) is not int or local!=0 or type(dense) is not int or
                        dense!=(len(expected_labels) if expected_labels is not None else len(expected["original_generators"]))):return None
            if cost["model"] in ("packed-stream-homogeneous-span-v1","packed-stream-homogeneous-union-v1") and (type(cost.get("stream_attempts")) is not int or cost["stream_attempts"]<=0):
                return None
            if retired:
                if cost["model"] in ("packed-product-coset-v1","packed-stream-homogeneous-span-v1","packed-root-homogeneous-span-v1") and (type(cost.get("cover_branches")) is not int or cost["cover_branches"]!=1):
                    return None
                # A checked nonempty future-image witness must have been
                # exercised on sealed pages. Age accounting is independent.
                generation,depth=cost.get("cover_generation"),cost.get("cover_earliest_depth")
                completed,pages=cost.get("completed_pages"),cost.get("image_retired_pages")
                if (type(generation) is not int or generation<=0 or type(depth) is not int or depth<=0
                        or cost.get("cover_shape")!=[expected["rank_digits"]+1,1,expected["prime"]]
                        or any(type(v) is not int for v in cost["cover_shape"])
                        or cost.get("cover_informative") is not True
                        or type(completed) is not int or type(pages) is not int or not 0<pages<=completed):
                    return None
            if age is not None:
                combined=retired+age["retired_rows"]
                if (age["all_time_distinct_rows"]!=total or combined>total
                        or type(image.get("retired_rows_all_methods")) is not int or image.get("retired_rows_all_methods")!=combined
                        or type(age.get("retired_rows_all_methods")) is not int or age.get("retired_rows_all_methods")!=combined):
                    return None
            elif type(image.get("retired_rows_all_methods")) is not int or image.get("retired_rows_all_methods")!=retired:
                return None
        exercised |= proof["route_launches"] > 0
        # Pilot and full BFS have different launch counts. Bind only the
        # validated execution identity; retain counters in the original report.
        identity = {key: proof[key] for key in (
            "generation", "equality", "state_bytes", "elements", "source_elements",
            "program_digest", "original_generators", "original_output")}
        if expected["key_bytes"]>24:
            identity["route_payload"]=proof["route_payload"]
            identity["route_payload_bytes"]=proof["route_payload_bytes"]
        if expect_layout is not None:
            identity["transition_layout"]=PACKED_SPARSE_ROWS_LAYOUT
            identity["transition_rows"]=expect_layout
        if route_labels is not None:
            identity["route_labels"]=route_labels
        if proofs and identity.get("route_labels")!=proofs[0].get("route_labels"):
            return None
        if archive:
            identity["archive_output"] = proof["archive_output"]
        if history is not None:
            identity["rolling_history_proof"]=history
        if proofs and identity.get("rolling_history_proof")!=proofs[0].get("rolling_history_proof"):
            return None
        proofs.append(identity)
    if not exercised and any(type(size) is int and size > 0 for size in report.get("layer_sizes", ())[1:]):
        return None
    return dict(program_digest=expected["program_digest"], shape=proofs)


def check_admission(admission, expected, *, reduced=None, sparse_rows=None):
    """The representation must already determine native graph-info/plan sizing."""
    if not validate_certificate(admission.get("affine_packed"), expected):
        raise RuntimeError("AFFINE_PACKED_ADMISSION_PROGRAM_MISMATCH")
    actual = admission["affine_packed"]
    plans = admission.get("rank_plans", (admission.get("plan"),))
    resident = dict(codec="affine-packed-v1", source_elements=actual["original_elements"],
                    key_bytes=actual["key_bytes"], program_digest=actual["program_digest"])
    route_labels = None
    if plans and isinstance(plans[0],dict) and isinstance(plans[0].get("resident_state"),dict):
        route_labels = plans[0]["resident_state"].get("route_labels")
    if route_labels is not None or reduced is True:
        if actual.get("schema") in (2,3,4,5):
            from .rooted_sparse_packed import compact_shape
            labels=compact_shape(actual,reduced=True)[0]
        else:labels=reduced_route_labels(actual["move_linear"],actual["move_deltas"])
        if len(labels)==len(actual["original_generators"]):
            labels=None
        if route_labels!=labels or route_labels is not None and (
                reduced is False or any(type(x) is not int for x in route_labels)):
            raise RuntimeError("AFFINE_PACKED_ADMISSION_ROUTE_MISMATCH")
        if route_labels is not None:
            resident["route_labels"]=route_labels
    if not plans or any(not isinstance(plan, dict)
                        or type(plan.get("elements")) is not int or type(plan.get("state_bytes")) is not int
                        or plan.get("elements") != actual["key_bytes"]
                        or plan.get("state_bytes") != 1 or plan.get("resident_state") != resident for plan in plans):
        raise RuntimeError("AFFINE_PACKED_ADMISSION_RESIDENT_LAYOUT_MISMATCH")
    history=admission.get("affine_packed_history_proof")
    if history is not None and (not isinstance(history,str) or history not in _PACKED_ROLLING_PROOFS or
            any(plan.get("history_layers")!=3 for plan in plans)):
        raise RuntimeError("AFFINE_PACKED_ADMISSION_HISTORY_PROOF_MISMATCH")
    # Native validates at least this generator allocation at launch. Also
    # bind the host admission to the actual sparse descriptor charge, not
    # merely to key width and a receipt identity. Larger reservations are
    # allowed, as they are in native launch validation.
    storage=admission.get("affine_packed_storage")
    policy=PACKED_STORAGE_LEGACY if storage is None else storage.get("allocation_policy") if isinstance(storage,dict) else None
    if policy not in (PACKED_STORAGE_LEGACY,PACKED_STORAGE_SHARED):
        raise RuntimeError("AFFINE_PACKED_ADMISSION_PROGRAM_STORAGE_MISMATCH")
    actual_sparse=isinstance(storage,dict) and storage.get("transition_layout")==PACKED_SPARSE_ROWS_LAYOUT
    if (sparse_rows is not None and sparse_rows is not actual_sparse
            or actual_sparse and policy!=PACKED_STORAGE_SHARED):
        raise RuntimeError("AFFINE_PACKED_ADMISSION_TRANSITION_LAYOUT_MISMATCH")
    geometry = native_program_geometry(actual,shared_output=policy==PACKED_STORAGE_SHARED,reduced=route_labels is not None,
                                       allow_sparse_rows=actual_sparse)
    expected_storage=dict(allocation_policy=policy,
                          program_bytes=geometry["native_program_bytes"],generator_bytes=geometry["native_generator_bytes"])
    if actual_sparse:
        if geometry.get("transition_layout")!=PACKED_SPARSE_ROWS_LAYOUT or type(storage.get("transition_rows")) is not int:
            raise RuntimeError("AFFINE_PACKED_ADMISSION_TRANSITION_LAYOUT_MISMATCH")
        expected_storage.update(transition_layout=PACKED_SPARSE_ROWS_LAYOUT,transition_rows=geometry["transition_rows"])
    if policy==PACKED_STORAGE_SHARED:
        expected_storage["output_chunk_rows"]=geometry["output_chunk_rows"]
    if actual["key_bytes"]>24:
        if policy!=PACKED_STORAGE_SHARED or not wide_key_geometry(actual):
            raise RuntimeError("AFFINE_PACKED_ADMISSION_WIDE_PAYLOAD_MISMATCH")
        expected_storage.update(route_payload=PACKED_SEPARATE_PAYLOAD,route_payload_bytes=actual["key_bytes"])
        # Both independently admitted local padded and multi-rank compact
        # routes store a separate complete byte word, never a packed record.
        if any(type(plan.get("world")) is not int or not 1<=plan["world"]<=128
               or plan.get("shards")!=1 or plan["world"]>1 and plan.get("compact_transport") is not True
               for plan in plans):
            raise RuntimeError("AFFINE_PACKED_ADMISSION_WIDE_PAYLOAD_MISMATCH")

    if ((storage is not None or geometry["native_program_bytes"] > NATIVE_PACKED_PROGRAM_LIMIT)
            and storage != expected_storage or any(type(plan.get("generator_bytes")) is not int
                   or plan["generator_bytes"] < geometry["native_generator_bytes"] for plan in plans)):
        raise RuntimeError("AFFINE_PACKED_ADMISSION_PROGRAM_STORAGE_MISMATCH")
    return geometry


def request_digest(env, capabilities, *, archive=False, path=False):
    adapter = env.get(PACKED_AFFINE_ENV)
    if adapter in (None, "0"):
        if PACKED_AFFINE_EXPECTED_ENV in env or env.get(PACKED_SPARSE_ROWS_ENV) not in (None,"0"):
            raise ValueError("AFFINE_PACKED_EXPECTED_WITHOUT_ADAPTER")
        return None
    if adapter not in PACKED_AFFINE_ADAPTERS:
        raise ValueError("AFFINE_PACKED_ADAPTER_UNSUPPORTED")
    if path:
        raise ValueError("AFFINE_PACKED_PATH_UNAVAILABLE")
    needed = [PACKED_AFFINE_ABI, PACKED_AFFINE_OUTPUT_ABI]
    if adapter == "matrix-structural":
        needed.append(PACKED_AFFINE_STRUCTURAL_ABI)
    if adapter in ("matrix-residue","matrix-rooted-sparse","matrix-rooted-synchrony","matrix-rooted-ideal","matrix-rooted-synchrony-ideal"):
        needed.append(PACKED_RESIDUE_ABI)
    if adapter=="matrix-rooted-sparse":
        needed.append(PACKED_ROOTED_SPARSE_ABI)
    if adapter in ("matrix-rooted-synchrony","matrix-rooted-synchrony-ideal"):
        needed.append(PACKED_ROOTED_SYNCHRONY_ABI)
    if adapter=="matrix-rooted-ideal":needed.append(PACKED_ROOTED_SPARSE_ABI)
    if adapter.endswith("-ideal"):needed.append(PACKED_IDEAL_ABI)
    if archive:
        needed.extend((PACKED_AFFINE_ARCHIVE_ABI, "graph_save_all_states_v1"))
    if env.get("MGBFS_SEGMENT_REDUCE_GENERATORS")=="1":
        needed.append(PACKED_GENERATOR_REDUCTION_ABI)
    if env.get(PACKED_SPARSE_ROWS_ENV) not in (None,"0","1"):
        raise ValueError("AFFINE_PACKED_SPARSE_ROWS_INVALID")
    if env.get(PACKED_SPARSE_ROWS_ENV)=="1":
        needed.append(PACKED_SPARSE_ROWS_ABI)
    if not all(capabilities.get(feature) is True for feature in needed):
        raise RuntimeError("AFFINE_PACKED_NATIVE_ABI_UNAVAILABLE")
    digest = env.get(PACKED_AFFINE_EXPECTED_ENV)
    if (not isinstance(digest, str) or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)):
        raise ValueError("AFFINE_PACKED_PROGRAM_EXPECTED_REQUIRED")
    return digest


def check_execution(report, expected_digest, *, archive=False, reduced=None, sparse_rows=None):
    ranks = report.get("segment_memory_by_rank", ())
    first = ranks[0].get("affine_packed") if ranks and isinstance(ranks[0], dict) else None
    if (not validate_certificate(first, expected_digest)
            or execution_evidence(report, first, archive=archive,reduced=reduced,sparse_rows=sparse_rows) is None):
        raise RuntimeError("AFFINE_PACKED_EXECUTION_RECEIPT_MISMATCH")
