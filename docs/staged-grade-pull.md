# Exact staged cyclic-grade predecessor pull (candidate)

The resident grade arena currently needs reciprocal device access. A
host may have enough total GPU memory but lack a suitable peer clique.
A source-strip/target-tile traversal avoids that topology restriction
without replicating entire source planes or invalidating the age codec.

Let $F$ be the committed immutable source frontier and $D(v)$ the
old target digit. Partition source ordinals into disjoint strips $S_j$.
For every target tile store a provisional one-bit flag per ordinal:

$$
A(v)= [D(v)=0]\land\bigvee_j[\exists u\in S_j\cap F:\ (u,v)\in E].
$$

For each strip, OR its predicate into the provisional flags. Do not
mutate target digits yet. After all strips are scanned, commit: set
$D(v)$ to the new slot if $A(v)=1$, clear old digits equal to the
reused slot, and retain other old digits. The new flags and old nonzero
digits are disjoint. This is exactly the ordinary predecessor pull and
rolling age retirement, independently of strip, tile or owner ordering.
Different target tiles are disjoint; source and target grade planes
are distinct because the checked period is at least two.

For one target owner with $L$ words, local source plane directly
readable, remote owner widths $W_j$, target tile size $T$, and
host-staged source strip size $B$, scratch is $4(T+B)$ bytes on
the destination and $4B$ host bytes. Actual base allocation and
driver guard are separate. With $t=\lceil L/T\rceil$ and
$s=\sum_j\lceil W_j/B\rceil$, the fully staged worst-case
schedule transfers $8t\sum W_j$ device-transfer bytes (D2H plus H2D),
visits $L(s+2)$ target words, and launches $t(s+2)$ kernels
(local contribution, each strip, commit). These counts do not include
sampling, host setup, synchronization time, or cache effects. No
unmeasured rate is used to rank non-dominated costs.

For each possible tile count the smallest feasible $T$ maximizes
$B$ and weakly minimizes strip count. Enumerating breakpoints of
$\lfloor(L-1)/T\rfloor$ supplies the non-dominated menu if the time
lease suffices; equal strip counts prefer smaller tile count, equal
tile counts prefer fewer strips. The same geometry is independent
of the chart, label count, or GPU model. If the deadline expires,
the available menu is not a proof of complete cost optimality.

This revision is a reference, not a CUDA implementation. 1,200
random predecessor/age controls, 500 exhaustive integer cost menus,
and 180 complete directed translation-orbit BFS controls match
independent oracles. Native work next: shared tile accumulator and
commit kernels, actual host/device scratch reservation and explicit
transfer receipts; preserve all existing direct-peer and general
fallbacks. No physical GPU measurements.
