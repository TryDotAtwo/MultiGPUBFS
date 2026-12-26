# Pricing an optional completion

The [pilot model](../multigpubfs/pilot_value.py) applies to admitted,
reusable counts candidates. An admission check, mandatory comparison,
output validation or recovery obligation still runs when required.
The paired challenger and the completion policy answer different questions.

## Observable work

For sizes `s[0], ..., s[d]`, the times `t[i+1] - t[i]` pay for
expanding `s[i]`. The committed frontier `s[d]` remains to be expanded.
Split the observed transitions at the closest internal boundary to half
of the expanded rows with positive elapsed time on both sides. Missing
timings or fewer than two positive blocks leave no basis for the model.

Consider cost per input row and cost per completed layer separately.
If the address space contains D ranks, the first scenario charges the
next frontier and then `D - sum(s)` further rows. The second charges
one expansion followed by `ceil((D - sum(s)) / s[d])` expansions,
conditional on a plateau. The domain describes a work scenario.
Reachability and exhaustion require independent evidence.

For each model compare a reset to the late block against pooling both
disjoint blocks. Each normalized duration enters its scenario once.
No odds are assigned to the four alternatives. Accept a paid action
only when its lowest expected gain is positive. The range is a
sensitivity check across these assumptions. It is not a confidence
interval or a performance guarantee.

## A measurable decision

Assume conditionally exponential positive durations per unit exposure,
the maximum entropy family given a mean. With a scale prior
`d(rate)/rate`, the posterior rate has Gamma shape k, the number of
retained blocks, and rate parameter equal to the sum of their normalized
durations. Multiply that sum by the next and subsequent exposures to
obtain a and b. A shared rate makes the two future costs dependent.

With available time B after replay, let u = B/(B+a) and v = B/(B+b).
Integrating the joint predictive density gives the chance of both blocks
finishing as uv for k = 1 and uv(3-u-v) for k = 2. A fresh launch
pays for replay. A timeout loses the entire cap. A success saves the
assumed remaining screen, conditional on otherwise replaying this plan.
The first window compares the ordinary share to the time available after
protecting the screen and a recovery share. A restart needs a real
matching censored receipt. Its replay estimate uses the observed wall
time without treating the unfinished layer as a timing sample.

A running worker can save the prefix already committed. Its deadline
already accounts for process return, using the measured dispatch to
worker setup time as a proxy. The parent enforces the original hard stop.
At a commit, the controller compares unconditional extension with paying
for one more observation. After duration x, shape becomes k+1 and the
suffix scale becomes b(1+x/a). Continuing pays S+x on success and
loses B-x on timeout relative to stopping at x, where S is the saving
over abandoning this pilot. The implementation intersects profitable
observation intervals across the models and integrates the price of the
observed layer even on paths that stop. A repeated tile poll does not
add an observation or increase the reusable prefix.

[Callback and integral check](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/51963036129)
used controlled native buffer writes and the real Python cancellation
callback. It establishes the decision and forwarding behavior only.
The GPU capacity comparison at 4df550d predates this change and does not
calibrate the model.

## Scheduling the ordinary execution comparison

The [selector](../multigpubfs/execution_selection.py) has to decide which
legal observations it can afford before comparing their results.

* The caller owns the hard deadline. The transport receipt keeps checkpoints
  through 64 expansions. An explicit depth stays a cap unless the caller
  supplies the certified extension curve. The CPU prefix is computed once.
* A cold trial has no GPU rate estimate. For an exact work curve,
  the first observation aims at its median expanded input. For a partial
  curve, use the known input layers followed by an equal number of new
  layers. Two phases need two observations apiece for within-phase
  differences. Actual exhaustion and caller limits take precedence.
  The CPU oracle's edge, memory and time limits bound that oracle only.
  They do not qualify a native timing or project a GPU speed.
* With a native first-conflict stop enabled, an automatic resident plan
  can instead look for a storage proof up to the transport limit. The
  deadline and the ordinary comparison depth survive a failed probe.
* On a matched prefix, compare measured elapsed times on common inputs.
  A duration stored by Rust has nanosecond units. Account for a tick per
  elapsed interval or the larger binary64 spacing. This bounds recording
  precision only. A real clock can be coarser and execution can vary.
  Report the block differences and their signs where available. The
  measured window can have a different winner than the complete run.
  Keep pooled and late rates in the decision to buy further observations.
  Small graphs need no special vertex cutoff. A completed enumeration,
  an actual reusable result, or measured startup covering even the whole
  traversal can avoid further launches under the relevant contract.
* A dormant Pull policy can request a comparison if a later expansion
  could pay the observed overhead and the native shape admits that
  expansion. A resolved loss on the Push-only prefix precludes carrying
  that dormant policy directly into production.
* Before launch prices exist, the first comparison includes the reference
  and enough room for the largest applicable set of dependent controls.
  Capacity comparison also protects a speed witness. An indivisible
  comparison needs only one round unless more certified work is available.
* Fresh calls consume wall time, including startup. Reuse does not consume a
  launch. If the rest of the catalogue and replay cannot fit at the slowest
  measured price, the next alternatives compete for the remaining time.
  A timeout supplies a cost floor when no completed price exists.
  A resource refusal alone supplies no speed or cost for a viable plan.
* The posterior for a matched pair, when available, prices the optional
  alternatives before the final allocation. Shared controls count once.
  A new shortlist does not transfer performance between incompatible runs.
  `screen_plan` and `followup_budget` expose the corresponding decisions.
* Cluster sequence numbers cover at most one screen and one further
  observation per external candidate. A sensitive pair can be rechecked
  only if neither member has already been replayed. This is a protocol
  bound. It does not direct the selector to use the available launches.

These timing scenarios remain uncalibrated. Timings for the earlier GPU
capacity experiment provide no measurement of this scheduling change.

[Selector contracts](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/51969001503)
exercise the ordinary caller with a controlled clock. With the same six
candidates and eight seconds, a 0.25 s launch leaves room for all six in
the second comparison and a 1.5 s launch leaves room for three. Both
retain the reference and the measured winner. A separate certified curve
allows deeper comparison within eight seconds. These are decision tests.
