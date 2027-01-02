# Dominance between arbitrary shared-word profiles

## Exact theorem

For a fixed shared word w of length d, the set of finite tuples reachable
using that shared word and arbitrary private steps has exact cost function
C_w(x)=d+sum_i p_{w,i}(x_i), where p_i is the local shortest private subtotal.
The existing closure tested domination only against the empty shared word.

For any retained word u of length e and a new word w, if
sum_i max_{x_i:p_w,i(x_i)<infinity}(p_u,i(x_i)-p_w,i(x_i)) <= d-e,
then the word u is feasible everywhere w is and costs no more. Applying
an identical shared suffix preserves pointwise domination: each shared map
uses exact min over preimages, each private closure is monotone min-plus,
and global unit shared costs agree. Hence w and every continuation may
be dropped. This applies to noninvertible maps and arbitrary directed
private actions. A missing entry in a budget-pruned p_u cannot certify a
domination on that entry. No strictness is required. Induction on the
shared word preserves all exact shortest distances and the layer/state
iterator. The scope is distance/state sets, not counts of distinct words.

The implementation first compares the actual parent and then a bounded
same-support bank of already accepted words; equal support is only an
index, not a mathematical necessary condition. The number of additional
comparisons is bounded by the number of shared actions: each comparison
reads at most one full local bank, whereas a direct expansion must read
at least that many banks across the outgoing shared labels. This bounds
extra search work in bank reads, not wall time or guaranteed savings.
No graph family, GPU identity, or fixed fitted threshold. It drops the
optional index under live host storage refusal, preserving the old
exact route and deadline semantics. The existing root domination and
all other candidates remain. No unsupported probability is used.

A separate idea, per-factor additive normalization before profile search,
was rejected: deterministic shared actions can always be executed with
zero private steps, so every exact local cost vector already has minimum
zero. A 100-case independent pilot confirmed no profile reduction. This
is a structural obstruction to that particular proposed optimization,
not to general min-plus compression.

## Verification and benefit

- 200 independent arbitrary finite action cases, binary/ternary local
  domains, 1--3 shared labels, arbitrary directed private and shared
  maps, all exact global layers and physical states checked using an
  explicit independent BFS. Optional storage refusal tested.
- Actual profile-product code paired against the same implementation
  with only the extra dominance disabled: accepted profiles 1235 -> 772,
  81/200 cases improved, 309 proposals directly pruned. Single alternating
  order total host seconds 0.302 -> 0.285 (not a universal speed claim).
  Largest individual count 78 -> 11. Reproduction:
  `tests/profile_dominance_measure.py`.
- Replicated instance of the latter control, not a runtime special case:
  1/2/4 replicas per local factor: old/new profiles 78/11, 1200/37,
  old incomplete under a 12-second comparison lease / new 39.
  Same complete layer sizes for 1 and 2; 4 independent quotient below
  validates the completed result. Direct full profile-product seconds
  0.00804/0.00445, 0.12862/0.00811, >12/0.02669 on this one host run
  with the stated lease. Different problem sizes, not a throughput sweep.
- Actual ordinary physical matrix definitions: one-hot local state
  representations, word arithmetic; 8/16/32/64 physical coordinates,
  15/117/7857/44,726,337 reachable states. All exact layer histograms
  independently verified by a multiplicity-state quotient (15/54/300/2430
  quotient vertices), exploiting replica permutation symmetry only in
  the independent oracle, not the algorithm under test. Explicit
  physical BFS also checked the 1/2-replica cases.
- Public `open_session(gpus=1).bfs(graph)` independently selected
  analytic_coupled_matrix for 32 and 64 physical coordinates, 7857 states
  in 12 layers in 0.170s and 44,726,337 states in 19 layers in 0.226s,
  full API host time on this run. No GPU execution, no device throughput
  claim; product algorithm returns exact count-only results. Reproduction
  `tests/profile_dominance_matrix.py`.
- Existing coupled matrix/future/offset suite: 20 passed, two failing
  legacy route-selection expectations (pure shared graph early decline,
  and pure synchronized local enumeration profile count). Both failures
  reproduced with byte-identical previous remote coupled_layers.py
  (13efd6a973efe363b6cc84b2d3867ba62abf07ac). No new regression
  established; the old assertions should be separately reconciled with
  the current wider proof contract, not silently weakened here.
  New independent exact suite: 2 passed.

## Next step

The multiplicity quotient offers a separate general opportunity when
many independent factors have isomorphic private actions and identical
shared actions; investigate certificate for interchangeable factors and
exact rank/backtracking or layer-counting. Compare actual cost with the
now-improved profile plan rather than assume quotient always wins.
The two old route-expectation failures are separate from this dominance
proof, preserve exactness and do not affect the new matched comparisons.
