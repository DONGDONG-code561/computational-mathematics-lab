import unittest

import numpy as np

from numerics import gram_schmidt, hessenberg, newton, power_iteration, qr_eigenvalues


class FactorizationTests(unittest.TestCase):
    def test_thin_qr_reconstruction_and_orthogonality(self):
        a = np.random.default_rng(7).normal(size=(12, 5))
        for modified in (False, True):
            with self.subTest(modified=modified):
                q, r = gram_schmidt(a, modified=modified)
                np.testing.assert_allclose(q @ r, a, atol=1e-12)
                np.testing.assert_allclose(q.T @ q, np.eye(5), atol=1e-12)

    def test_gram_schmidt_rejects_dependent_columns(self):
        for modified in (False, True):
            with self.assertRaises(np.linalg.LinAlgError):
                gram_schmidt(np.ones((4, 2)), modified=modified)

    def test_hessenberg_handles_zero_leading_entry(self):
        a = np.array([[1., 2., 3., 4.], [0., 2., 3., 1.], [3., 1., 0., 9.], [4., 0., 2., 1.]])
        h, q = hessenberg(a)
        np.testing.assert_allclose(q.T @ a @ q, h, atol=1e-12)
        np.testing.assert_allclose(q.T @ q, np.eye(4), atol=1e-12)
        np.testing.assert_array_equal(np.tril(h, -2), 0)

    def test_hessenberg_leaves_an_upper_triangular_matrix_alone(self):
        a = np.triu(np.arange(16).reshape(4, 4))
        h, q = hessenberg(a)
        np.testing.assert_array_equal(h, a)
        np.testing.assert_array_equal(q, np.eye(4))


class IterationTests(unittest.TestCase):
    def test_power_finds_negative_dominant_eigenvalue(self):
        a = np.diag([3., -7., 2.])
        result = power_iteration(a, [1, 1, 1])
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.eigenvalue, -7.)
        np.testing.assert_allclose(a @ result.eigenvector, result.eigenvalue * result.eigenvector, atol=1e-9)

    def test_power_recognizes_zero_matrix(self):
        result = power_iteration(np.zeros((3, 3)), [1, 1, 1])
        self.assertTrue(result.converged)
        np.testing.assert_array_equal(result.residuals, [0])

    def test_qr_eigenvalues_match_symmetric_reference(self):
        a = np.array([[4., 1., 0.5], [1., 2., -0.5], [0.5, -0.5, 1.]])
        for shifted in (False, True):
            result = qr_eigenvalues(a, shifted=shifted)
            self.assertTrue(result.converged)
            np.testing.assert_allclose(result.eigenvalues, np.linalg.eigvalsh(a), atol=1e-10)

    def test_qr_handles_exact_shift_and_iteration_limit(self):
        a = np.array([[2., 1.], [1., 2.]])
        result = qr_eigenvalues(a, shifted=True)
        self.assertTrue(result.converged)
        np.testing.assert_allclose(result.eigenvalues, [1., 3.])
        self.assertFalse(qr_eigenvalues(a, max_iter=0).converged)

    def test_newton_distinguishes_convergence_and_zero_derivative(self):
        result = newton(lambda x: x*x - 2, lambda x: 2*x, 1.)
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.root, np.sqrt(2))
        stalled = newton(lambda x: x*x - 2, lambda x: 2*x, 0.)
        self.assertEqual(stalled.status, "zero or nonfinite derivative")


if __name__ == "__main__":
    unittest.main()
