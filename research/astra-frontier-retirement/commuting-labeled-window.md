# Exact labeled window counts and streamed paths (Jan 1 23:28 UTC)

## General theorem

Nearest can replace each component word by a shortest representative
of its root tuple, but a window must preserve **all** actual labeled
words and their lengths, including duplicates and identity labels.
For the certified commuting partition, a full original-label word
uniquely decomposes into its subsequences in each disjoint label
group and a shuffle of those subsequences. Cross-group
commutation makes all such interleavings end at the same state.
Inside each group the sequence is unchanged, and need not commute.

For group i, close its actual root orbit on its physical support,
preserving every original label alias in its finite edges. Let
N_i(b,r) count all original labeled words of length b from its
root to local state r. Compute N_i by length DP over those exact
edges, retaining incoming labeled edge lists. Equal root effects
under a group word remain equal under all external words, so one
shortest root representative's parent circuit still determines
the physical endpoint on an incoming live tuple. It is used
**only to evaluate the endpoint**, never as a replacement for
the longer or differently labeled word in the count.

On the moving separator, for a fixed finalized target prefix,
maintain C(s,a), the count of all words of total length a formed
from processed groups, ending at live tuple s. Each next group
root state r produces the actual finalized output and live tuple t
by that representative circuit. For a compatible requested child
of the target prefix, update

    C_new(t,a+b) += C(s,a) * N_i(b,r) * binomial(a+b,b).

The binomial counts exactly the possible labeled shuffles of the
previous group words and the new word, preserving each internal
order. Distinct group label sets make the shuffle decomposition
unique, so there is no double count. Longer equivalent words,
repeated edges, and self-loops are not pruned. Global identity
labels form one zero-width component with distinctly labeled
self-loops. The empty live tuple at the end gives the exact
length histogram for each actual target, using the global exact
nearest length d_min and requested maximum d_min+k. All target
IDs are preserved.

For the lazy artifact, retain choice links for each (live,length)
key in the target-prefix DAG. Backtrack to select one local
root state and length per component. Enumerate its local labeled
words by exact incoming edges and already counted reachable
prefixes, and enumerate all shuffles iteratively. Their Cartesian
product produces each original word exactly once without
materializing all full paths. The writer still applies its
ordinary space, path, time and transaction limits. Complete
lengths cross-check emitted rows against the exact length count;
an incomplete artifact is never described as complete even
when its *total mathematical count* is already proven.

## Scope and full cost

The same factor model and shortest-root circuits are reused
for the global nearest proof and window distribution, not
recompiled for each target. All target paths sharing a finalized
prefix share their actual live/length tables and choice maps.
Separate target leaves reference the common links. The streaming
shuffle iterator holds only word offsets and the active prefix,
not a list of all interleavings.

Admission uses only the actual finite local-map alias
commutation certificates as in the nearest route. No full-BFS
cost floor is mistaken for a nearest/window probe price.
Unresolved relations defer, and native-forced requests retain
their explicit precedence. Existing cheaper structural formulas
are tried first. Actual time and memory proof leases govern
completion; a refusal is not exact absence. A proven nearest
distance whose requested maximum exceeds the public signed
64-bit length range produces LENGTH_RANGE without claiming a count.
For a feasible range, the minimum retained count-table objects
(one nonempty local state count at every length, plus list
references) already supply a concrete compulsory memory
lower bound before counting. Larger tables use live checks.
No fixed graph/size threshold, hidden path alias, or GPU
performance inference.

## Evidence

Public original-label window API on 128 factors of the overlapping
reset cycle (1.8348324e31 reachable physical states), k=1 extra step,
proved d_min=64. At exactly length 64 the only chosen distinct
edge sets are the two perfect matchings, so the count is 2*64!.
At length 65 either one of 64 matching edges is repeated, or
65 distinct edges cover the cycle: the 63 missing edges form an
independent set. There are 64^2 such distinct covers; accounting
for the repeated-edge cases gives 64*65*65!. Independent total:

    34310480236927449741896595343006334732056441304629369060940429842846806453308620800000000000000

(95 decimal digits). Ordinary CPU full call 6.748 s, 366329
accepted separator count updates. Exactly five valid paths
written under the requested max_paths=5; report INCOMPLETE,
PATH_LIMIT, with exact mathematical count intact. Separate
48-factor control 24 minimum, k=1, count
9307966922802058069278720000, all independent length counts
match, 1.266 s full call, 20889 updates. These times include
selector and capped output; no claim of enumerating the total
number of words or GPU speed.

Matched window compilation on 24 factors and 32 targets with
shared finalized prefixes, nearest length 6 and k=2:
independent-target development baseline .244526s /22951 accepted
updates vs shared trie .063532s /947 updates, both count exactly
8210880 (lengths 6:720, 7:115920, 8:8094240). 139 trie nodes,
79 feasible expanded prefixes. ~3.85x proof compile and 24.24x
updates on this host control; not a universal runtime guarantee.

Exact all original words against independent brute-force
enumeration for noninvertible maps, original duplicate/identity
labels, multiple targets (including root), internally
noncommuting matrix and permutation groups, 20 varied small
windows. Public exact absence, zero path cap, byte cap, memory
refusal, length range, full output count, and a real two-peer
ControlStore coordinator with unchanged worker command sequences
all checked. Final 30 focused window/nearest/native-pin tests
passed; 33 related tests earlier (overlap, marker contracts and
session paths). No new GPU lease or physical GPU acceptance.
