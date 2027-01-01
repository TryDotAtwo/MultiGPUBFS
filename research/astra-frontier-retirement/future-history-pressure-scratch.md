# Recovering proof scratch without new VRAM at the pressure boundary

The v3 history proof had two practical limitations: allocating its scan slab after hitting the VRAM limit, and starting its proof induction only when a particular owner first experienced pressure. Both are corrected without changing the visited-state contract.

## Real workspace leases

The packet transport's `route_scratch` is a serial temporary producer workspace; its kernels write candidate records and states into separate send buffers. The owner lane spill arrays contain temporary per-pass selections and are not frontier/history storage. After the committed layer drains route, base, owner and packet streams, these workspaces have no live reader. They may be reused for the exact future-membership slab independently of packet payload/carousel leases. Legacy or isolated local metadata is a further candidate only under its previous no-lookahead restriction.

The selector takes the largest aligned existing dead scratch allocation, if it fits at least one page and the immutable wire. A single slab is reused for all chunks; new allocation remains the fallible fallback. No physical output/history buffer is borrowed. The runtime records borrowed and owned peak bytes separately, attempted and completed page scans, number of proof attempts and declines, total optional wall time (including initial preparation), and the proof preparation component. Thus temporary proof savings cannot be represented as a reduction of cumulative unique visited states, nor can optional choice time disappear from performance accounting.

## Pressure catch-up

A rank may first run low on memory late in the global traversal, before its local proof has examined all admissible suffix depths. A one-step proof could then exclude only keys the rank never owned. Compute the actual minimum extent with the same native layout constructor and include the next descriptor's allocation peak. When even a minimum extent cannot readily be admitted, a completed proof step may be followed by another **only** if:

- its next certified expansion depth is already committed;
- the prior generation actually advanced and did not reach an exact fixed point;
- the scan/receipt completed or a noninformative proof can still become informative;
- current resources and leases still indicate pressure; and
- no cancellation or deadline has intervened.

The existing preferred-size pressure trigger remains conservative; if a smaller extent is affordable, one optional step per boundary is retained instead of forcing open-ended analysis. A compatible existing spare avoids charging a second physical extent. This is a deterministic resource-rescue rule, not a claim of a measured optimal runtime or of knowing all future candidates.

A native host control constructs a rank holding only states from global depths 8 through 12. One proof step cannot release an extent. The ninth admissible step excludes the oldest key while current and previous leases are preserved. A suffix requiring an exceptional root offset cannot be advanced prematurely.

## Acceptance

A real-device gate `tests/future_history_native_gpu.py` is prepared for worlds 1, 2, 3 and 5 supplied by the caller, atomic and warp, under an extent/descriptor budget derived from the actual unbounded reference. It checks exact layer counts and terminal samples, actual retirement and scratch receipts, physical bytes, and a local logical capacity of 10. An unavailable v3 ABI or live admission is explicitly UNVERIFIED; the gate is not a GPU pass until executed.

The optional symbol is advertised in `key-info` as `segmented_future_history_v3`. This reports ABI availability alone, not installation-wide device acceptance. The default CUDA build remains unchanged.

An exact-source sm86 native compilation of preceding revision `4b167b6528ce57c7e1a420731ea7034720a5eb19` is running on the remote CPU with pinned CUDA/NCCL/CUTLASS, separate from the user computer. This is a local development build, not a GPU or universal-package result. The distinct, SHA-verified published sm86 release from December 27 was inspected; because its CUDA sources differ, it is **not** substituted as evidence of current source linkage.
