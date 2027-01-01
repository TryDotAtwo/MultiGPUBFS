# Native label-separated history retirement

The checked native algebra now supports the more general label lift, including coprime moduli, rather than declining when a common quotient is trivial. This extends the **experimental** pressure-driven integration; the production CUDA build still leaves the symbol unavailable by default.

## Proof and physical row correlations

A native lift uses the word ring for arbitrary signed wrapping, or the exact LCM of all positive physical moduli if no-wrap is proved and this LCM fits the u32 native modulus ABI. The word-ring fallback is always exact for the stated containment, not a claim that it preserves all odd-factor information. The original common-quotient path remains available.

For every source branch and every distinct projected labeled action, we build the target span from the projected product and residual ideal generators. Each generated column is reconstructed exactly in the candidate basis. Each advertised congruence vanishes on every retained basis column. Branch dominance requires a separately reconstructed inclusion of the module and containment of the physical range. Thus pruning does not rely on a numerical score, a partial computation or a guessed probability.

The independent-residual relaxation loses physical equality. If two rows of the linear product agree in the word ring, their signed wrapped dot products and then physical residues are equal. In the no-wrap LCM ring it suffices that rows agree modulo that actual positive output modulus. For each such row class the actual output is fixed by copying its representative, so the product columns are projected to that equality and the residual ideal uses **one tied generator** across the whole class, not an unrelated correction for each row. A zero class contributes no correction.

Source branch equality can also be strengthened: two rows congruent modulo a divisor at least the physical bound must be exactly equal on the bounded physical interval. The native method groups coefficient rows modulo the bound itself when it divides the LCM, and modulo the smallest covering power of two for the word ring. This is a sufficient structural comparison, not an enumeration of every possible gcd relationship. Sorting row indices lexicographically avoids retaining a dense signature table. The same mechanism is implemented in the Python reference.

## Wire, memory and fallback

The v3 CUDA entry point keeps the 56-byte cover descriptor and 80-byte page descriptors, but a 16-byte branch descriptor stores its own physical output bound. The v1/v2 entry points retain their old semantics; Rust resolves v3, so an older optional library cannot silently be called with the new ABI.

Mixed-modulus traversal considers the lift at the existing committed memory-pressure boundary. A complete lift step is admitted by checked host payload and cancellation. Every newly retained branch and its outgoing receipt are charged; vector slot high-water allocations remain charged after dominance deletions. If the optional lift cannot finish within the available storage and a cheaper common quotient is available, the verifier derives that quotient directly from the certified retained graph projection. The result is checked before swapping builders; the cursor's already-proved dead prefix remains valid. This is a deterministic structural/resource choice, not a measured Bayesian runtime optimum.

Host admission now reads the visible complete cgroup hierarchy (v1/v2), including ancestors and finite process address-space limits. A concealed backing subtree or missing controller evidence declines rather than pretending host memory is unlimited. Temporary allocation/probe overhead is still counted separately from physical detector occupancy.

## Actual evidence

- Rust CPU proof and integration controls exercise independent physical expansions, bounded/cancelled proposals, tied equality, common fallback from the same certified graph, and v3 output.
- In the native Rust host integration model, the emitted v3 wire is decoded independently, then the real host retirement planner and segment remap are applied. The 32-coordinate coprime shift completes all 33 layers with peak 3 one-row pages and 30 retired pages. The all-time logical limit of 10 still produces exactly the 10-layer prefix. Three capacities on 100 branching mixed graphs match exact independent prefixes.
- C++ host membership includes physically bounded unequal quotient branches and signed wrap. The v3 CUDA fixture compiles and links at sm75, and the v3 kernel compiles at sm120; execution returns 77 because no CUDA device is available. No native GPU performance or capacity claim is made.
