# Simultaneous local triangular structure

The affine layout catalogue proposes a reversible basis for the entire state. A partial triangular structure never discards state digits. The construction works over the prime field of the certified coordinates, without a commutativity assumption.

## The local problem

Write each original action as $z' = M_g z + c_g$. Fix the owner digits of the layout and let $A_g$ be the local-to-local block of $M_g$. Set $D_g=A_g-I$. Statements about invariant spaces below concern these linear blocks. Incoming terms from owner digits and the affine bias may move a state out of a linear subspace. The full conjugation retains those terms.

Start with $V_0$ equal to the local space and iterate

$$V_{i+1}=\sum_g D_g V_i.$$

The first image lies in $V_0$. Inclusion is preserved by every linear image and sum, so the chain descends. A strict step lowers dimension. Equality proves stabilization and justifies stopping. The stable space $W$ is invariant under every $D_g$ and hence every $A_g$. Row reduction of the image span is insensitive to permutation or repetition of the generators. A deadline can interrupt the computation. A partial calculation gives no certificate.

## Quotient and subspace

The **flag** proposal takes a basis of $W$ first and extends it through the successive larger spaces, deepest first. Each difference sends a vector in a new layer into earlier coordinates. The resulting local matrix has a free leading block, zero lower-left block and upper unitriangular trailing block.

The quotient by $W$ is maximal in the following precise sense. In any simultaneous upper unitriangular quotient of dimension $d$, every product of $d$ differences acts as zero. The images of all such products span $V_d$, so the quotient kernel contains $V_d$ and therefore $W$. This argument also covers the zero-dimensional quotient. When $W$ is the whole space this construction produces no proposal.

The **dual_flag** proposal performs the construction on $A_g^T$. If $Q A_g^T Q^{-1}=H_g$, then $Q^{-T} A_g Q^T=H_g^T$. The trailing coordinate subspace is now invariant and lower unitriangular. In original coordinates this is the annihilator of the stable dual space. Any simultaneous unitriangular invariant subspace is contained in it, by applying the quotient argument to restriction of functionals. The basis columns stored as rows already give the needed inverse transpose.

## Execution contract

Extend the local transform $T$ by identity on the owner axes. Verify the inverse and the full labelled actions $T M_g T^{-1}$ and $T c_g$. Check the claimed triangular block separately. Repeated labels remain separate transitions. In cyclic repartitioning without fixed owner digits, changing the basis can change the physical owner. Only a measured comparison can establish a throughput benefit.

The existing automatic catalogue deduplicates equal transforms with the same comparison control. It retains canonical alternatives, requires native admission and observes the caller's resource limits. A block form alone does not imply that the native decoder skips arithmetic or that an execution is faster.
