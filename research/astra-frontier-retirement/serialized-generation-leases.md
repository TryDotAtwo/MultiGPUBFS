# Joint sizing and matching of borrowed frontier leases

## Consequential selector defect

The existing generation planner minimizes each donor/helper pair's own
completion time, then matches disjoint leases and charges their wire time
as serialized. These steps need not minimize the combined forecast. A
locally fast pair can transfer far too many rows when another pair already
sets the common compute peak. This is an analytic defect of the conditional
model, not a measured hardware regression.

For rank i with measured donor rate a_i and current t_i=c_i*a_i, helper j
with rate b_j and work time h_j, moving x parents costs

    compute_ij(x) = max(t_i - a_i*x, h_j + b_j*x)
    wire_ij(x)    = startup_ij + slope_ij*x.

Retain the existing conservative shared-link forecast

    max(untouched_rank_peak, max_paired_compute + sum_paired_wire).

No concurrency or bandwidth assumption is added; graph ownership and
the existing disjoint one-lease-per-rank staging contract are unchanged.

At a prescribed common compute peak P, the least feasible positive x
for a donor is max(1, ceil((t_i-P)/a_i)), independent of the helper. It
minimizes wire for that edge; the actual helper compute limit and both
staging capacities must pass. For a fixed assignment the continuous
relaxation in P is convex piecewise linear. Its potential minimizing
endpoints are the minimum feasible compute peak and the breakpoints
t_i-a_i. Evaluate these integer candidates and the incumbent compute
peak; integer ceiling overhead is at most sum(slope_ij) relative to the
relaxation at an endpoint. Remove leases whose donor is already no slower
than the forecast, since removal cannot increase that forecast.

At a prescribed P and strict total improvement target H, all ranks
with t_i >= H are compulsory donors; optional leases may be dropped.
Each edge uses the least feasible row count at P. A rectangular
minimum-cost bipartite assignment with forbidden links then minimizes
serialized wire for these constraints. The checked Hungarian implementation
uses integer costs and rejects unavailable/overflowing quotes. It never
imputes absent links. Re-evaluate if an improvement crosses another rank's
baseline and thus changes the donor set. All ranks use the same deterministic
boundary quotes. This is exact sizing/minimum-wire assignment at the
specified peak and target, not an unrestricted global makespan optimum.
The original forecast remains the incumbent; replace only by a strictly
smaller forecast from a legal plan.

## Evidence

- Conditional four-rank control: independent pair sizes (50,81) gave 955 ns,
  so the old algorithm chose one lease and forecast 900 ns. Joint sizing
  sends (50,40), gives paired peak 500 ns plus serialized wire 250 ns,
  forecast 750 ns. Parent leases remain disjoint, exact counts and owner
  identity unchanged. The 16.7% difference is a model result, not measured
  throughput.
- 19,683 exhaustive 3x3 cost matrices over forbidden/0/1 checked against
  independent permutation enumeration; rectangular forbidden-edge control.
  Exhaustive small integer peak/lease calculations against direct row
  enumeration. Existing native generation and cancellation controls passed:
  18 focused Rust library tests.
- 44 Python tests on the existing generation/joint selector and new proof
  binding passed. CUDA-linked CLI reports segmented_generation_serialized_v1.
  CUDA library itself is the previously linked unchanged diagnostic build.

## Full-price and protocol boundary

The planner records actual host selector nanoseconds, legacy forecast,
selected forecast and baseline separately. These local costs do not change
collective decisions based on divergent rank wall clocks. The outer normal
matched-pilot selection still includes preparation/selection, communication,
retirement and total completion time. There is no GPU measurement claiming
that these forecasts or the new host computation amortize. The fixed-peak
optimization and conservative transfer model can be revisited only when
applicable measurements distinguish them.

The automatic generation arms request the new model only when the
intersection of participating workers' native capabilities advertises it.
Otherwise they retain route-locality-v2. Explicit manual settings keep
their meaning. The native configuration descriptor agrees on the actual
cost-model version before any data; a mixed manual version cannot
silently make inconsistent lease decisions. Native rank receipts bind the
model, and pilot/production verification rejects mixed or changed versions.
Actual GPU allocation, timing and 1/2/3/5-rank acceptance remain unverified.
