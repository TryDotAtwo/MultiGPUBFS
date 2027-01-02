# Exact labelled word counts by affine character signatures

Distance optimization can remove pair-cancelling translations but
counting must keep every label, alias, identity and placement. For a
fixed sequence of h nontranslation labels, conjugate every translation
in gap j by the inverse prefix linear action. Its group-algebra
adjacency is A_j = sum over all actual translation labels of X^v.
The generating operator for arbitrary words in that gap is
(1-z A_j)^-1. Thus for residual x and t translation labels, the count
is the coefficient at x and z^t of the product of all h+1 resolvents.

Characters of the binary translation span diagonalize every A_j.
For a character chi, its eigenvalue in gap j is the exact sum of
signs (-1)^(chi dot v) over the original labels, including aliases
and zeros. Equal conjugated catalogues can be grouped with their gap
multiplicities. The coefficient of product (1-lambda_j z)^-m_j
is the sequence of complete homogeneous polynomials computed by
the exact integral Newton recurrence. The inverse Fourier sum, with
sign (-1)^(chi dot x), divided by the span size gives the desired count.

No need to enumerate all 2^rank characters when the translation
vectors in the acquired basis have independent support components.
Each component gives a signed histogram of eigenvalue signatures;
combine histograms by additive convolution. The actual label counts
bound the possible signatures, independently of the target.
The optional strict structural gain test compares the sum of local
character counts plus the signature-cardinality upper bound against
the full span cardinality. This does not bound all convolution work
or predict runtime. If the proof/lease is unavailable the method
declines and does not claim a count.

This first implementation covers all shared labels inducing one
common invertible affine map. For h such labels the alias factor is
their actual multiplicity to power h, while the gap catalogues and
inverse prefix map evolve exactly. It computes every length up to a
specified bound, not just shortest paths. It is a standalone
counting proof, **not yet a complete public streamed-window backend**.

100 random small mixed binary affine controls with identities,
repeated translation labels and shared aliases matched independent
physical labelled-word dynamic programming for every length 0..5.
A 30-bit control (2^30 reachable states) had 60 local character
evaluations per shared-prefix catalogue, signature upper at most
29,791; counts at lengths 0..8 were
(0,0,0,0,0,0,720,0,524160), total 524880.
Observed direct CPU time after chart acquisition was 0.396 s.
Independently existing ordinary public auto selected its commuting
separator window and reported the same total count 524880,
distance 6; with max_paths=1 it returned an exact incomplete output,
not a complete listing (1.256 s CPU).
