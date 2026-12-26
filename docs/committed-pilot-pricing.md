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
