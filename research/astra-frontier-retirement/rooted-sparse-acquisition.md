# Physical-row reuse in rooted program acquisition

The previous coordinator compiler scanned every admitted flattened
source coordinate for each output coordinate. For a matrix action,
only sources in the same physical column can contribute. The new
compiler shares a label's actual nonzero physical rows across all
columns and across root-displacement and equality-signature calculations.
For ordinary support, each output enumerates the shorter of the actual
nonzero physical row and its admitted column coordinates. The latter
is the direct exact fallback; a full physical row has no sparse cache.
No density parameter or graph/hardware name is involved. The
diagonal subtraction is inserted in increasing coordinate order.
All terms of an already checked delta row are serialized in one
bounded binary write, not one pack/reservation per coefficient.

The sparse row cache is optional, bounded by the actual row and
visible workspace. If it cannot coexist with the retained wire,
it is dropped and the original coefficients remain the exact
fallback. The emitted wire, all proof digests and label order are
unchanged. The native compiler and CUDA binary are not modified.

## Matched control evidence

ABBA comparing the complete source compiler with its parent
a796ba7ce5139514d4f8c5a7c62b65824d343e8c on the same CPU, all
proof dictionaries/digests identical:
* q=12 independent two-column row lines count 16: old
  0.01068/0.00905 s, new 0.00415/0.00384 s.
* count32: old 0.06398/0.06601 s, new 0.01938/0.01918 s.
* count64: old 0.49322/0.51860 s, new 0.10360/0.10408 s,
  about 4.9x this acquisition stage.
* Dense random q=7, eight labels, 16/32/64 rows, one column:
  at 16 timing overlaps (old 0.00279/0.00273,
  new 0.00205/0.00432); at 32 old 0.00915/0.00879,
  new 0.00715/0.00620; at 64 old 0.03590/0.04154,
  new 0.02422/0.03489 s. Not a universal wall-time guarantee.

240 arbitrary mixed-column inputs with and without equality refinement
produce identical old/new dictionaries. Independent sampled physical
transitions for arbitrary controls agree, and a constrained host
proof deliberately refusing optional row caches produces the exact
same byte program. 566 related regression tests and two focused
controls pass. This is coordinator proof-acquisition time, not
device throughput or GPU execution.
