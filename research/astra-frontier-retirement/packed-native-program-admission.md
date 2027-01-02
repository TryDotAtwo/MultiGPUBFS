# Packed HASH: exact native program and memory admission

2027-01-02 UTC. The previous host accepted keys whose width fit the
24-byte route but whose actual compiled CUDA operation/decoder program
exceeded the native Rust v1 program limit. This incorrectly made the
structural capacity selector retain an apparently comparable baseline.
The currently built executable advertises
`segmented_affine_packed_max_program_bytes=65536` (8192 u64 words).
Its Rust compiler independently enforces that limit in `PackedAffine`.

## Exact geometry, not the wire JSON size

The program uses a 152-byte descriptor and 8-byte validation status,
then eleven typed arrays, each with a minimum allocation of one
entry. For r digits, G original labels and W physical outputs:
transition offsets G*r+1 (u64), transition bias G*r (u32), both
transition CSR entries (u32 each) at nnz(A_g-I modulo p); decode
row offsets W+1 (u64), decode bias W (u32), both decoder CSR
entries (u32 each), table offsets W (u64), lengths W (u32) and
actual signed i64 lookup tables. Count original labels including
aliases. Canonical matrix/residue decoders use B, alphabet
permutations replicate the entire symbol table per output, cyclic
active positions have p decoded values and fixed positions one,
and structural matrix decoders use the actual composed D B
modulo p (cancellations retained), not separate D and B counts.

Before serializing a certificate, screen the mandatory array floor,
then count the full sparse geometry directly from certified coordinate
objects. On refusal do not copy or hash the wire program. The same
count can independently read an actual native certificate. The
wire certificate/digest/decoder is unchanged. The immutable program
bytes plus W*8*1024+8 for bounded output expansion is the exact
`generator_bytes` resource charge. Native admission verifies every
rank's program-storage allocation is at least this charge, in
addition to matching the resident key and certificate. Larger
reservations are allowed by the native launch contract. A deadline
still gives an unverified refusal, not a capacity proof.

Both coordinate catalogues are compared against the actual rooted
orbit. If ceil(N/8) exceeds aggregate live VRAM after additional
reserves, no currently catalogued fully resident bitmap (including
colored versions and rotation rank) can fit even one bit per point.
Skip only those baseline ranked arms, independently of its scalar
rank limit. Other sparse and future bitmap representations are not
excluded. This avoids repeated futile dense proof acquisition.

## Executed native planner parity (no physical GPU)

Compiled native `graph-plan` takes synthetic device inventories,
so its admission is stronger evidence than a host capability screen
but not a physical allocation/execution/throughput measurement.
All six control programs match the independent host byte count:

| Adapter | Native program bytes | Charged generator bytes |
|---|---:|---:|
| canonical matrix | 312 | 16,704 |
| structural matrix | 556 | 98,868 |
| wide structural matrix (400 physical outputs) | 11,428 | 3,288,236 |
| permutation symbols | 528 | 33,304 |
| cyclic phases with a fixed slot | 408 | 33,184 |
| composite residue | 260 | 16,652 |

A native exact byte boundary with a one-digit one-output multiplicative
matrix and G labelled identical maps gives 216+20G bytes. The actual
native planner accepts G=3265 (65,516) and G=3266 (65,536) and
refuses G=3267 (65,556) as `AFFINE_PACKED_PROGRAM_LIMIT`.
The host makes the identical decision. This case is a boundary
control, not a selector rule based on graph names or G.

Actual multi-factor source k12/t4: old optimized width141 has
18-byte key for **both** matrix canonical and structural adapters,
but each exact program costs70,912 bytes; the compiled Rust planner
independently refuses both. New width48 permutation, key9, program
14,576 and generator charge407,800 bytes. The ordinary maxmemory
structural selector now offers the new sparse route on 1/2/3/5
simulated ranks, both count and archive contract screens. The real
native `graph-plan` with 4GiB/rank returns capacities33,554,432 /
33,554,432 /34,534,450 /35,108,262 rows per rank respectively.
Old ordinary raw plan capacities479,234 /479,209 /481,049 /485,271.
This is >69-fold planned resident capacity in this tested geometry,
not a physical performance or peak-memory measurement. Actual
rooted graph N=8,916,100,448,256 cannot be fully traversed with
that allocation; exact prefix and admissible full capacity differ.

For the prior >uint64 domain N=3,833,759,992,447,475,122,176,
new width80/key15 program35,696 generator charge691,064. Actual
native `graph-plan` accepts on 1/2/3/5 simulated ranks, capacities
31,879,585 /31,879,584 /33,251,347 /33,554,432. The public result
pipeline still restores the original source vectors and exact labels.
No actual GPU execution, no paid rental, no user computer used.

At current v1 the 65,536-byte limit is an existing advertised native
contract. Do not merely remove the host check. Next examine whether
that legacy limit has a genuine device or representation justification:
CUDA v1 uses dynamically allocated typed arrays and grid-stride
validation; the Rust compiler applies the limit after allocation.
If the actual shape and checked allocation bounds admit larger
programs, negotiate the new native capability, preserve old-worker
compatibility, and replace the historical fixed bound with verifiable
resource admission. Account for host proof/array memory too; native
GPU execution acceptance remains open.

Regression: 543 combined tests passed; after the final no-wire-copy
refactor, 229 targeted tests passed, including all affected selectors.
