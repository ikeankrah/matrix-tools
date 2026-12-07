import numpy as np
def solve_2x2(a11, a12, a21, a22, b1, b2):
    """Solve a11*x + a12*y = b1 and a21*y = b2."""
    det = a11 * a22 - a12 * a21

    if abs(det) < 1e-10:
        raise ValueError("Determinant is 0: no unique solution")

    x = (b1 * a22 - b2 * a12) / det
    y = (a11 * b2 - a21 * b1) / det
    return x, y


def run_tests():
    assert solve_2x2(2, 1, 1, 3, 5, 10) == (1.0, 3.0), "basic case failed"
    assert solve_2x2(3, 2, 1, 4, 12, 14) == (2.0, 3.0), "case 1 failed"
    assert solve_2x2(1, -1, 2, 1, 1, 8) == (3.0, 2.0), "case 2 failed"
    assert np.allclose(solve_2x2(0.1, 0.2, 0.3, 0.7, 3, 2), (170.0, -70.0)), "case 3 failed"
    assert np.allclose(solve_2x2(3, 2, 1, 4, 12, 14), np.linalg.solve([[3, 2], [1, 4]], [12, 14]))
    try:
        solve_2x2(1, 2, 2, 4, 3, 6)
        assert False, "infinitely many case should raise ValueError"
    except ValueError:
        pass
    try:
        solve_2x2(1, 1, 1, 1, 2, 5)
        assert False, "no-solution case should raise ValueError"
    except ValueError:
        pass
    try:
        solve_2x2(0.7, 0.1, 2.1, 0.3, 1, 3)
        assert False, "float-singular case should raise ValueError"
    except ValueError:
        pass

    # decimals: compare with allclose, not ==
    # singular case 1: infinitely many solutions (should raise ValueError)
    # singular case 2: no solution (should raise ValueError)
    print("All tests passed")

if __name__ == "__main__":
    run_tests()
