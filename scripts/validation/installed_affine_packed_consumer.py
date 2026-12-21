"""Exercise the installed Python -> loaded CLI packed program boundary, no GPU.

Run a COPY outside the source checkout using the clean wheel venv. graph-plan
consumes explicit synthetic inventory and calls the same admission implementation
as graph-info, which additionally queries live CUDA hardware. This check is not
physical/live admission, GPU generation, BFS, throughput or VRAM acceptance.
"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

import multigpubfs
from multigpubfs import GraphDefinition
from multigpubfs import affine_packed as packed
from multigpubfs.affine_coordinates import (
    compile_cyclic_phase_coordinates,
    compile_matrix_coordinates,
    compile_permutation_coordinates,
)
from multigpubfs.native_distribution import native_runtime
from multigpubfs.matrix_native_bridge import compile_matrix_structural_bridge


def require(value, message):
    if not value:
        raise AssertionError(message)


def cases(capabilities):
    from multigpubfs.matrix_residue import compile_matrix_residue
    q = 15_900_003
    graph = GraphDefinition.matrix(4, 1, [
        ([5, 0, -6, 1+2*b, 4*b, 4, -4*b, b*b, 3, 0, -4, 1+b, 0, 0, 0, 1], q)
        for b in (0, 5)], [0, 0, 0, 1])
    yield "modular-box", graph, "matrix-residue", compile_matrix_residue(graph, packed=True), None
    if len(sys.argv) > 1:
        # Only the new ABI needs checking on each separately delivered pair.
        return

    width = 67
    graph = GraphDefinition.permutation(
        [list(range(1, width)) + [0]], [7] + [-11] * (width - 1),
        generator_names=["rotate-original α"],
    )
    yield "wide-signed-cycle", graph, "permutation", compile_permutation_coordinates(graph), None

    width = 5
    cycle = [int(column == (row + 1) % width) for row in range(width) for column in range(width)]
    identity = [int(row == column) for row in range(width) for column in range(width)]
    shear = identity.copy()
    shear[1] = 1
    graph = GraphDefinition.matrix(
        width, 1, [(cycle, 5), (shear, 5), (identity, 5), (shear, 5)],
        [1, 0, 0, 0, 0], generator_names=["cycle β", "seed-fixing", "identity", "duplicate-shear"],
    )
    yield "odd-prime-byte-crossing", graph, "matrix", compile_matrix_coordinates(graph, precompress=False), None

    graph = GraphDefinition.permutation(
        [[1, 2, 3, 4, 5, 0]], [-11, -7, -7, -11, -7, -7], generator_names=["repeated-source-cycle"],
    )
    yield "repeated-phase-inverse", graph, "cyclic", compile_cyclic_phase_coordinates(graph), None

    row = [1, 2, 0, 1, 2, 1]
    graph = GraphDefinition.matrix(2, 6,
        [([1, 1, 0, 1], 3), ([1, 0, 0, 1], 3), ([1, 1, 0, 1], 3)], row + row,
        generator_names=["shear", "identity", "duplicate"])
    bridge = compile_matrix_structural_bridge(graph, capabilities, require_dense_domain=False)
    require(bridge is not None, "Structural inverse must be compiled from the source graph")
    yield "structural-dependent-columns", graph, "matrix-structural", bridge.coordinates, bridge

    columns = 200
    graph = GraphDefinition.matrix(2, columns,
        [([1, 1, 0, 1], 3), ([1, 0, 0, 1], 3), ([1, 1, 0, 1], 3)],
        [0] * columns + [1] * columns, generator_names=["wide-shear", "identity", "duplicate"])
    bridge = compile_matrix_structural_bridge(graph, capabilities, require_dense_domain=False)
    require(bridge is not None, "Wide original source must be factored before the ambient limit")
    require(bridge.canonical is None and bridge.canonical_exclusion == "AFFINE_DIMENSION_LIMIT",
            "The plain dimension-limited control remains independently unavailable")
    yield "structural-wide-original-source", graph, "matrix-structural", bridge.coordinates, bridge

    width, prime = 5, 65537
    cycle = [int(column == (row + 1) % width) for row in range(width) for column in range(width)]
    graph = GraphDefinition.matrix(width, 1, [(cycle, prime)], [1] + [0] * (width - 1),
                                   generator_names=["structural-cycle γ"])
    bridge = compile_matrix_structural_bridge(graph, capabilities, require_dense_domain=False)
    require(bridge is not None, "Wide structural hull must keep a packed lowering")
    yield "structural-hull-beyond-u64", graph, "matrix-structural", bridge.coordinates, bridge


def main():
    prefix = Path(sys.prefix).resolve()
    require(Path(multigpubfs.__file__).resolve().is_relative_to(prefix), "Python must come from the installed wheel")
    require(not (Path.cwd() / "multigpubfs").exists(), "Consumer must run outside the checkout")
    if len(sys.argv) == 1:
        native, runtime_env = native_runtime()
        require(Path(native).resolve().is_relative_to(prefix), "CLI must come from the installed wheel")
    else:
        from unittest.mock import patch
        from multigpubfs import native_assets as assets
        sm = int(sys.argv[1])
        inventory = dict(driver_api=13020, devices=[
            dict(logical_id=0, compute_capability=list(divmod(sm, 10)))])
        # Only hardware discovery is synthetic. Resolve the real published
        # components through the installed index and load their shared library.
        with patch.object(assets, "compatible_driver", return_value=(inventory, None)):
            native, runtime_env = native_runtime()
        root = assets.current_root()
        require(root and Path(native).resolve() == (root / "bin/mgbfs").resolve(),
                "Expected the selected executable from the installed index")
        index = json.loads(assets.index_path().read_text())
        require((index["production"][str(sm)] == index["production"]["universal"]) == (sm != 86),
                "Expected separate SM86 and universal runtime pairs")
    capabilities = json.loads(subprocess.check_output([native, "key-info"], env=runtime_env, text=True, timeout=30))
    required = (packed.PACKED_AFFINE_ABI, packed.PACKED_AFFINE_OUTPUT_ABI,
                packed.PACKED_AFFINE_ARCHIVE_ABI, packed.PACKED_AFFINE_STRUCTURAL_ABI, packed.PACKED_RESIDUE_ABI)
    require(all(capabilities.get(name) is True for name in required), (required, capabilities))
    # Explicit fixture inventory, not observations of physical hardware. The
    # host-only graph-plan path must not invoke device discovery or allocate.
    inventory = [dict(device=0, free_bytes=4 << 30, total_bytes=4 << 30)]
    summaries = []
    with tempfile.TemporaryDirectory(prefix="installed-affine-packed-") as temporary:
        directory = Path(temporary)
        inventory_path = directory / "synthetic-inventory.json"
        inventory_path.write_text(json.dumps(inventory), encoding="utf-8")
        for name, graph, adapter, coordinates, bridge in cases(capabilities):
            require(coordinates is not None, f"{name}: exact coordinate compilation")
            expected = packed.certificate(graph, coordinates, bridge=bridge)
            require(packed.validate_certificate(expected), f"{name}: canonical Python certificate")
            if name == "wide-signed-cycle":
                require(coordinates.domain > (1 << 64) and expected["rank_digits"] == 66
                        and expected["key_bytes"] == 9, "Wide hull must not become a scalar u64 rank")
                require(not expected["full_reachable_orbit_certified"], "Hull size is not a reached-state count")
                require(expected["source_symbols"] == [-11, 7], "Signed alphabet inverse")
            if name == "odd-prime-byte-crossing":
                require(expected["prime"] == 5 and expected["rank_digits"] == 5
                        and expected["digit_bits"] == 3 and expected["key_bytes"] == 2,
                        "Odd field digits must cross byte boundaries")
                require(graph.successor(graph.start, 1) == graph.start, "Nonidentity generator must fix the seed")
            if name == "structural-dependent-columns":
                require(len(coordinates.origin) == 1 and expected["original_elements"] == 12
                        and expected["key_bytes"] == 1, "Structural inverse must preserve all original entries")
            if name == "structural-wide-original-source":
                require(len(coordinates.origin) == 1 and expected["original_elements"] == 400
                        and expected["key_bytes"] == 1, "Packed output must retain all 400 original entries")
            if name == "structural-hull-beyond-u64":
                require(coordinates.domain > (1 << 64) and expected["key_bytes"] == 9,
                        "Structural HASH must not inherit Dense scalar limits")
            # Verify the original output inverse and original generator labels
            # along a short deterministic word; this is not another BFS oracle.
            # Structural bridge.coordinates already binds the exact physical
            # encode/decode callbacks: encode_digits accepts the ORIGINAL
            # graph width and decode_digits reconstructs it. origin is the
            # compressed ambient width, not the public input/output width.
            original = graph.start
            digits = coordinates.encode_digits(original)
            for label in list(range(graph.generator_count)) * 2:
                require(tuple(original) == coordinates.decode_digits(digits), f"{name}: source inverse")
                original = graph.successor(original, label)
                digits = coordinates.step_digits(digits, label)
            require(tuple(original) == coordinates.decode_digits(digits), f"{name}: final source inverse")
            definition = directory / f"{name}.json"
            definition.write_text(graph.to_json(), encoding="utf-8")
            env = dict(runtime_env)
            env.update({"MGBFS_EXPERIMENTAL_SEGMENTED24": "1", "MGBFS_SEGMENT_STRATEGY": "batch",
                        "MGBFS_GENERIC_HISTORY": "hash", "MGBFS_SEGMENT_FULL_HISTORY": "1",
                        packed.PACKED_AFFINE_ENV: adapter,
                        packed.PACKED_AFFINE_EXPECTED_ENV: expected["program_digest"]})
            actual = json.loads(subprocess.check_output(
                [native, "graph-plan", str(definition), str(inventory_path), "1", "1024", "8"],
                env=env, text=True, timeout=30,
            ))
            # Full certificate equality includes inverse metadata, complete
            # M/c rows, source graph digest, exact labels, packing and digest.
            require(packed.canonical(actual.get("affine_packed")) == packed.canonical(expected),
                    f"{name}: installed Python/native full certificate disagreement")
            packed.check_admission(actual, expected)
            require(actual["graph_digest"] == graph.digest(), f"{name}: original graph identity")
            require(actual["devices"] == [0] and actual["inventory"] == inventory, f"{name}: synthetic inventory")
            require(all(plan["capacity"] == 1024 and plan["batch"] == 8 for plan in actual["rank_plans"]),
                    f"{name}: requested bounded admission")
            summaries.append(dict(case=name, adapter=expected["adapter"], prime=expected["prime"],
                rank_digits=expected["rank_digits"], key_bytes=expected["key_bytes"],
                source_elements=expected["original_elements"], program_digest=expected["program_digest"],
                certificate="FULL_MATCH", admission="HOST_ONLY_SYNTHETIC_INVENTORY"))
    print(json.dumps(dict(schema=1, cases=summaries, capabilities=list(required),
        scope="installed Python + loaded CLI exact program/host admission; no GPU execution"), sort_keys=True))
    print("VERIFIED_INSTALLED_PACKED_AFFINE_HOST_CONSUMER_NO_GPU")


if __name__ == "__main__":
    main()
