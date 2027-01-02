# Reuse the actual free dihedral frame in low-bit traversal

The existing orbit discoverer finds coordinates where actual generator
rows act as rotations, reflections, and crossing permutations. The new
low-bit chart can use exactly that numbering without changing the graph
or treating a whole dihedral orbit as one BFS vertex.

Choose two singleton anchors. Rotations fix the canonical ring word
and update only its anchor phase; reflections also flip its direction.
In an even cycle, antipodal first anchors are oriented by a third
singleton. Rank the remaining nonanchor positions lexicographically
by their actual multiplicities. This is the same distance/suffix
wire format as the existing multiset ring decoder, also valid for
all-distinct labels. The frame is free; all 2n phases are distinct.
A remaining cyclic adjacent transposition preserves the frame if
it touches no anchor and its canonical slots are adjacent. In the
distinct case, only two factoradic digits change. With repeats,
the exact suffix multiplicities determine the same rank delta as
the prior multiset local edit. An arbitrary crossing still decodes
the canonical word and computes its exact transformed rank. The
decoder is lazy; neither a local phase nor a direct distinct edit
needs the token word.

The native low-bit capacity fallback uses this chart only if the
actual general full-domain proof and existing free-frame discovery
agree, all coordinates/labels are preserved, and the added native
move descriptors fit the same actual owner capacities. The generic
lexicographic rank remains the exact fallback. Device kernels for
the two charts are separately instantiated so generic execution
does not carry the dihedral register state. Native row validation
checks the true inverse-closed actions and singleton anchors; the
actual number of local generators is returned and checked against
the host proof. Native internally tries cheaper local actions first
for unlabelled pull; no original action is lost or synthesized.
The versioned ABI reports three bytes per descriptor, charged on
each active rank and subtracted from optional scratch.

## Evidence

- 167,410 physical states and 669,640 actual labelled transitions
  across degrees 3..17 and mixed multiplicity charts, with full
  enumeration on smaller domains, full bijection and arbitrary
  crossing/phase/adjacent controls. 334,968 phase transforms,
  98,524 direct edits. Separate 6,820 wire controls compare the
  C++ decoder directly with the existing Python multiset ring
  format, including distance boundaries and antipodal frames.
- Actual M2 normalized rows, 100,000 uniformly sampled physical
  dihedral ranks and all 300,000 labelled transitions per chart.
  Independent physical neighbor reconstruction agrees in every case.

| Graph | Local phase only | Direct crossing edit | Generic crossing | Canonical word decodes |
|---|---:|---:|---:|---:|
| M2(14,1) | 200,000 | 71,702 | 28,298 | 28,298 |
| M2(15,4) | 200,000 | 74,356 | 25,644 | 100,000 |
| M2(15,1) | 200,000 | 74,272 | 25,728 | 25,728 |

The generic lexical control decodes 100,000 words and ranks
300,000 transformed words in each case. A matched CPU decode plus
all-label arithmetic run measured respectively 0.1036→0.0182,
0.1392→0.0399, and 0.1316→0.0192 seconds. These are CPU rank
micro-workloads, not full BFS, physical GPU time, occupancy, or
peer traffic measurements. The arithmetic benefit depends on
actual frame-compatible actions, not the M2 name or degree.
The native CUDA backend and ABI are compiled. Ordinary selector
and terminal restoration tests preserve the exact public counts
and original coordinate samples.
