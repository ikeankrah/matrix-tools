import numpy as np

#----- Pure Python versions -----
def matrix_add(A,B):
    if len(A) != len(B) or len(A[0]) != len(B[0]):
        raise ValueError("Matrices must have the same size")
    rows = len(A)
    cols = len(B[0])
    result = []
    for i in range(rows):
        new_row = []
        for j in range(cols):
            new_row.append(A[i][j] + B[i][j])
        result.append(new_row)
    return result
def matrix_transpose(A):
    rows = len(A)
    cols = len(A[0])
    result = []
    for j in range(cols):
        new_row = []
        for i in range(rows):
            new_row.append(A[i][j])
        result.append(new_row)
    return result
def matrix_multiply (A, B):
    if len(A[0]) != len(B):
        raise ValueError("Columns of A and rows of B not equal")
    m = len(A)
    n = len(B)
    p = len(B[0])
    result = []
    for i in range(m):
        new_row = []
        for j in range(p):
            total = 0
            for k in range(n):
                total = total + A[i][k] * B[k][j]
            new_row.append(total)
        result.append(new_row)
    return result

# ----- Numpy versions -----
def np_matrix_add(A, B):
    return np.array(A) + np.array(B)
def np_matrix_transpose(A):
    return np.transpose(A)
def np_matrix_multiply (A, B):
    return np.array(A) @ np.array(B)

# ----- Comparison helper -----
def results_match(py_result, np_result):
    return (np.shape(py_result) == np.shape(np_result)
            and np.allclose(py_result, np_result))

# ----- Tests -----
def run_tests():
    assert matrix_add([[1, 2], [3, 4]], [[5, 6], [7, 8]]) == [[6, 8], [10, 12]]
    assert matrix_add([[1, 2, 4], [3, 4, 1], [1, 9, 3]], [[1, 5, 2], [1, 4, 1], [1, 4, 3]]) == [[2, 7, 6], [4, 8, 2], [2, 13, 6]]
    assert matrix_multiply([[1, 2], [3, 4]], [[5, 6], [7, 8]]) == [[19, 22], [43, 50]]
    assert matrix_multiply([[8, 2, 1], [1, 2, 0]], [[2, 1], [3, 2], [1, 9]]) == [[23, 21], [8, 5]]
    assert matrix_transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]
    assert matrix_transpose([[2, 1], [4, 5]]) == [[2, 4], [1, 5]]

    assert np.array_equal(np_matrix_add([[1, 1], [2, 5], [1, 3]], [[6, 2], [1, 1], [0, 4]]),
                          [[7, 3], [3, 6], [1, 7]]), "np_matrix_add failed"
    assert np.array_equal(np_matrix_multiply([[1, 2], [3, 4], [1, 4]], [[3, 2, 1], [5, 4, 0]]),
                          [[13, 10, 1], [29, 22, 3], [23, 18, 1]]), "np_matrix_multiply failed"
    assert np.allclose(np_matrix_multiply([[6.5, 2, 5.2], [3, 5, 1]], [[1, 1], [2.0, 5], [1.2, 3]]),
                       [[16.74, 32.1], [14.2, 31]]), "decimal multiply failed"
    assert np.array_equal(np_matrix_transpose([[1, 2, 3], [4, 5, 6]]), [[1, 4], [2, 5], [3, 6]])
    C = [[2, 1, 3], [5, 2, 8]]
    assert matrix_transpose (matrix_transpose(C)) == C, "double transpose failed"
    try:
        matrix_add([[1, 2], [3, 4]], [[1, 2, 3], [4, 5, 6]])
        assert False, "should have raised a ValueError"
    except ValueError:
        pass
    print("All tests passed")

if __name__ == "__main__":
    run_tests()
