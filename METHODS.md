# Methods and interview notes

## Orthogonalization and similar matrices

For thin QR, we report both the relative reconstruction error $\|A-QR\|_F/\|A\|_F$ and the orthogonality error $\|Q^TQ-I\|_F$. The test matrices share the same singular vectors. Geometrically spaced singular values control the condition number. Classical Gram–Schmidt projects the original column onto the existing basis. Modified Gram–Schmidt computes each projection from the remaining residual. A small reconstruction error can coexist with a large orthogonality error, as the reference output shows.

The Hessenberg routine applies Householder reflectors on both sides and accumulates their product $Q$. It verifies the structure below the first subdiagonal and the similarity relation $H=Q^TAQ$. When the leading component of the active vector is zero, a nonzero remaining tail still calls for a reflection.

## Iteration and stopping rules

Power iteration normalizes $Av$ at each update and estimates the eigenvalue by the Rayleigh quotient. It stops when $\|Av-\lambda v\|_2$ falls below the relative tolerance times $\|A\|_F$. The residual validates an approximate eigenpair. Convergence to the eigenvalue of largest magnitude also depends on the spectral gap and the starting direction.

The QR comparison uses the same symmetric matrix, deflation rule, and tolerance for both methods. A trailing eigenvalue is deflated when its coupling to the remaining active block is sufficiently small. With a Wilkinson shift, $\mu$ is the eigenvalue of the trailing symmetric $2\times2$ block nearest its final diagonal entry. Each step factors $A_k-\mu I=QR$ and forms $A_{k+1}=RQ+\mu I$. The implementation uses [NumPy QR](https://numpy.org/doc/stable/reference/generated/numpy.linalg.qr.html) on each dense block. The reported iteration comparison is specific to this small example.

Newton's method stops on the absolute function residual and reports failure states. It uses a single initial guess. The function $e^x-\tan x$ has poles and multiple roots, so the recorded convergence describes one starting point.

The [NumPy SVD](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html) experiment retains the first $r$ singular triplets of a synthetic image. It measures relative Frobenius reconstruction error and counts the $r(m+n+1)$ scalars required to store the factors.

## Complexity

| Method | Time | Working or output storage |
| --- | --- | --- |
| Classical and modified Gram–Schmidt, $m\times n$ | $O(mn^2)$ | $O(mn+n^2)$ |
| Dense Hessenberg reduction with accumulated $Q$, $n\times n$ | $O(n^3)$ | $O(n^2)$ |
| Dense power iteration, $k$ updates | $O(kn^2)$ | $O(n^2+k)$ including the matrix copy and residual history |
| Explicit symmetric QR iteration | $O(s^3)$ per step for active size $s$ | $O(n^2)$ |
| Scalar Newton, $k$ updates | $O(k)$ scalar function and derivative evaluations | $O(k)$ for residual history |

## Practice questions

1. Why can $QR$ reconstruct $A$ accurately when $Q^TQ$ is far from the identity?
2. Walk through a Householder reflector when the first entry of the vector is zero. How does the sign choice prevent cancellation?
3. Why can power iteration return a small eigenpair residual for an eigenvalue other than the largest in magnitude? Construct a starting vector that demonstrates it.
4. Explain the similarity transformation behind shifted QR. Why do iteration counts alone give an incomplete measure of runtime?
5. Why does the Frobenius error of a truncated SVD depend on the discarded singular values? How would you verify that relationship numerically?
