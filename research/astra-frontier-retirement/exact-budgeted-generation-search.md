# Exact disjoint lease search with agreed measured-cost budget

## Conditional optimum

For integer strict makespan target H, the compulsory donor set is
D={i:t_i>=H}. Any optional donor lease in a feasible plan can be
removed: both endpoints' unpaired baseline times are already below H,
and removing a lease cannot increase paired peak or serialized wire.
Thus the test concerns only D and complementary helpers.

For a candidate common compute peak P<H, the minimum feasible positive
row amount for a compulsory donor is its ceiling deficit divided by its
rate, subject to the actual two staging capacities and helper work bound.
Among those edges, an exact integer rectangular Hungarian assignment
gives minimum total wire W(P). Availability of edges is monotone in P;
wire is nonincreasing. No feasible assignment at interval upper endpoint
U excludes all smaller P in the interval. For [L,U], L+W(U)>=H also
excludes the whole interval, regardless of which matching would be chosen.
The realized compute peak p of the minimum-wire assignment at U further
certifies W(P)=W(U) for p<=P<=U: the identical integer row amounts are
feasible throughout and cannot be improved by monotonicity. Its actual
forecast either provides an improving legal incumbent or discharges the
entire plateau. Bisect only the remaining unproved interval. Re-test the
strict target after accepting an improvement. Completion of the proof
certifies the global minimum over all disjoint one-lease-per-rank plans
in the admitted serialized-wire model, not merely one matching or a
continuous relaxation.

The search is anytime: interruption, inaccessible or overflowing
arithmetic/quotes, or comparison geometry exceeding the budget leave the
best legal incumbent and mark optimality unverified. Unknown directed
links are not imputed; any optimum is conditional on currently priced
edges and the existing additive shared-wire model. No claim of polynomial
worst-case complexity or global measured GPU speed.

## Paid selection, agreement, and compatibility

The new optional v4 planner uses v3 as a valid fast incumbent. During
actual committed v3/optional exact refinement calls it measures the slowest
rectangular matching-call host duration and the largest actually observed
comparable donor/helper rectangle, together with actual call count.
Record full refinement wall time separately. The conditional-model
improvement less that measured host time is a spending credit, not an
observed GPU speedup or a made-up success probability.

All ranks agree on previous committed evidence in the existing boundary
word gather, adding three u64 words (24 payload bytes per rank per
boundary) only for staged v4 with at least three ranks. Take the maximum
measured call price and minimum positive net model credit across ranks,
requiring identical work shape and count. Missing, zero, mismatched or
changed-owner evidence cannot be reused. Each upcoming search is capped by
the smaller of the prior positive net credit and a current capacity-only
upper bound on possible improvement. Divide by the observed price
strictly; cap additionally at the prior actual call count. Charge the
preliminary full quote scan as a call-equivalent, and require a remaining
assignment: a one-unit budget cannot buy an improving search. No larger
rectangular geometry than the actual prior sample is priced. Each later
assignment consumes one deterministic unit. The ranks do not choose from
divergent local clock readings. These are explicit conservative
conditional cost controls, not a guarantee that a later GPU layer
will be faster. Actual extra gather and selection time remain part of
the outer matched full-work pilot comparison.

New capability segmented_generation_serialized_budget_v1 requires the
existing generic word-gather symbol. Automatic workers request version 2
only on the common capability intersection. Version 1 and legacy remain
available. The native configuration descriptor binds the actual version
before any transfer; mixed versions cannot silently agree on different
leases. Pilot/production receipts reject changed or mixed cost models.
The 9-word control buffer is allocated on the same actual native path;
no claim of extra GPU capacity is made.

## Verification

- 450 constructed 3/4/5-rank directed lease instances, varying missing
  edges, rates, startup, capacity and wire slopes: exact interval+plateau
  optimizer compared against independent exhaustive matching AND integer
  row enumeration. All globally certified values matched. Truncated
  budgets retained legal forecast incumbents without false certificates.
- Existing 19,683 exhaustive assignment cost controls and integer-lease
  controls also passed. Native shared feedback test proves committed
  max-price/min-credit agreement, a certificate on the four-rank control,
  and no execution on absent or unaffordable credit.
- 21 focused Rust library tests and 45 related Python tests passed. Native
  code is CUDA-linked against the already built diagnostic library; no
  new CUDA kernels or physical GPU execution. The actual 1/2/3/5-rank
  throughput, wire contention and full costs still need physical evidence.
