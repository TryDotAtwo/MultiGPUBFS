# Exact shared parent-hash prefixes (2027-01-02)

**Scope:** general exact sparse packed production, structural cost and hosted/CUDA compile evidence. No physical-device timing.

## Exact representation and lifetime

For a verified sparse generator g let f_g be the byte containing its first changed destination interval (or the full key width E if it has no changed rows). Every byte strictly before f_g is exactly unchanged relative to the canonical parent. The existing ordered hash recurrence is h_0=seed, h_(j+1)=mix64(h_j xor byte_j xor j), followed by the existing finish/mask. Compute h_j for a parent once for 1<=j<=M=max_g f_g. A child begins with the same h_(f_g), then applies the *original* recurrence from byte f_g onward with the exact sparse overlay cursor. Empty prefixes start at the seed; identity labels can start at the complete parent hash. No hash-only equality or different key/owner semantics.

The existing canonical-validation GPU kernel is specialized to calculate these parent prefixes in the same launch. It writes low/high u32 words to the radix sort's two unused output arrays (keys_out, origins_out), each a complete-child-sized array. The indexing is SoA across parent rows: (prefix_byte-1)*parent_count+parent. Thus M<=G is sufficient for existing scratch; the full key need not fit in G. No additional device allocation, no extra launch, no persistent per-parent state. Same stream: validation/prefix -> prepare (read prefix, write final identity and input sort arrays) -> radix sort (may overwrite prefix arrays) -> scatter (uses full exact overlay bytes, **never** reads prefixes). Only the independent prefix action has two prefix pointers; old paths are separate.

All native program/key validation remains. The new optional compact/padded entrypoints preserve old ABI and accept explicitly bounded maximum prefix extent. An undersized extent is rejected in the prepare kernel before out-of-bounds read; its error invalidates the whole tile. No memory/route fallback after a failed launch. Older native libraries return to the existing exact path through absence of both optional symbols.

## Structural selection

The verified host program already has sorted changed-row directories and all bit offsets. One O(G) pass obtains f_g, M, S=sum f_g and P=number of nonempty prefixes. Old overlay must already be a structurally applicable candidate. Exclude an all-zero unstored key. The existing overlay's logical parent byte reads on unchanged prefix bytes are one per byte.

- Original child hash mix count (excluding identical finalization): E*G.
- New count: M + E*G - S. Net reduction S-M.
- Prefix array logical reads+writes: 8*(M+P) bytes; new parent prepass reads M bytes. The overlay reads S fewer unchanged parent bytes, all other exact dependency/byte work unchanged.
- Select the independent prefix path only if M<=G and S>M+8*(M+P): a strict improvement on both hash count and logical parent+scratch byte traffic, no guessed coefficient or hardware cutoff. No extra launch or allocation. This does **not** prove lower DRAM transactions, wall-time, occupancy or end-to-end speed. The native execution receipt reports eligibility, negotiated ABI and actual prefix route launch count separately.

For the earlier real acquired compact q=12 rooted-flat chart (64 digits, E=32, G=128, one row changed per label), f_g=floor(i/2) for two labels per coordinate: M=31, S=1984, P=124. Hash mix calls 4096 -> 2143 per parent (47.68% reduction), net logical parent+scratch byte reduction 713. The old raw q=12 source chart (128 digits, E=64, G=128) has M63, S4032, P126: 8192 -> 4223, net logical byte reduction 2457. No timing claim.

Actual native host control binary rank128/E16/G128 has S960; the scratch cost makes it ineligible despite a hash-work reduction. A separate verified rooted program has E64>G32 but M31, S961, P31, scratch496 and remains eligible. This prevents treating full-key/generator ratio as an artificial exclusion.

## Verification

Hosted exact tests compare suffix continuation against full original byte hash with canonical input, all 1–32 digit widths, variable ideal ordinals including zero-width digits and crossing boundaries, identities/dense/sparse controls and nontrivial parent stride. All prior exact-byte and physical-matrix/permutation checks remain. SM86 minimal device entrypoints (cuda/tests/affine_packed_prefix_device.cu) both compile to 48 registers, zero spills/stack; this is not a full-kernel occupancy bound. Final linked CUDA build and native host/unit tests below.

Final hosted primitive suite PASS (including 1800 variable-ideal keys and 256 mixed-ideal states x10 labels from the prior overlay fixture). Rust packed suite: 19 passed, including three actual acquired-program eligibility contrasts. Full CUDA SM86 shared library rebuilt from exact source, SHA256 03fde8d095464faf892412d878e5e0e832869269b9a0878bd5e54a4c5333180e; both optional route symbols exported. Reproduce compact and raw work counts using `python tests/affine_packed_prefix_geometry.py`; native prefix eligibility comes from the Rust program, not fixture names or sizes.
Final Rust CLI built successfully, SHA256 10099aef1029f644787a8568595897aa53588c5f047762173b6f958eda07642b. Its linked `key-info` reports `segmented_affine_packed_shared_hash_prefix_v1=true`. No device execution.
CUDA-linked native planner smoke on the existing wide rooted-flat matrix graph again selected 32-byte keys for synthetic 1/2/3/5 rank inventories, identical capacities 11218178/11217950/11229782/11597511. No extra admitted scratch or host allocation; ideal 56-byte alternative remains conditionally priced rather than silently declared admitted.
