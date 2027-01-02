# Conditional dominance of macro distance columns

For each actual local factor, and macro columns i,j, compute
the maximum of d_i(x)-d_j(x) over precisely those local states
with finite d_j(x). If d_i is infinite at any such state, the
bound is infinite. Relative local distances suffice because the
common scalar cancels. The sum of these maxima over independent
prefix factors is the exact worst-case difference on their
product (all requirements are factor-local).

For a partial suffix row r, with remaining prefix factors P,
macro j is dominated by i whenever both suffix columns are
finite and
    h_i + r_i + sum_(b in P) max_(d_j finite)(d_i-d_j)
    <= h_j + r_j.
Then every completion reachable by j is also reachable by i
with no greater distance. This proves removal for the entire
remaining prefix domain, not a heuristic based on one sample.
Mutual domination has a deterministic representative. The same
proof cannot be applied to counts of labelled words; here we
count distinct endpoint states by their shortest distance.

First apply the test globally with an empty suffix to drop
entire redundant macro columns; reproject and renormalize local
profiles. During suffix convolution apply the conditional test,
renormalize the surviving relative entries, and merge the
scalar histograms. Previously omitted columns cannot later
become necessary: every possible earlier prefix was included
in their removal proof. Thus suffix feasibility and every
emitted physical state remain exact. The optional preparation
compares its actual comparison-count bound with the certified
physical lower bound and checks live storage. If unavailable,
retain the exact old unpruned convolution; optional cache or
projection refusal also leaves valid evidence.

Final six focused tests include all physical layers and states,
a partially unreachable ideal box with infinite local costs,
the exact pair-direction control, and public complete state
archive round-trip (all 3^8 archived physical states match).
Earlier broader suite passed its other 23 tests; the partial
control was enlarged so its actual dominance preparation is
admitted, then passed the final controls.

Matched CPU comparisons (same graph, full count, same local
macro algorithm; disable only dominance for the old arm):
- q3, 24 digits: final histogram rows 37,706 -> 108; direct
  proof 1.237 -> 0.582 seconds.
- q3, 40 digits, 12,157,665,459,056,928,801 reachable, all 42
  layers identical. Final rows 410,010 -> 188, largest individual
  suffix rows 410,010 -> 8,764. Direct 14.290 -> 1.739 seconds.
  Ordinary public API 17.584 -> 3.908 seconds (4.50x), both
  COMPLETE with identical layers.
- q4, 20 digits: final rows 364,633 -> 169, direct 7.738 ->
  1.855 seconds; all 32 layers identical.
All are individual matched CPU observations, not physical GPU
measurements or a universal latency claim.
