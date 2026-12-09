import time
from typing import List, Set


def solve_n_queens(n: int) -> List[List[str]]:
    """
    LeetCode #51 (N-Queens):
    Places `n` non-attacking queens on an n x n board using backtracking with
    O(1) column, main-diagonal (row - col), and anti-diagonal (row + col) pruning.

    Time Complexity:  O(n!) upper bound (heavily pruned in practice)
    Space Complexity: O(n) recursion stack + constraint sets (excluding output boards)
    """
    solutions: List[List[str]] = []
    cols: Set[int] = set()
    diag_main: Set[int] = set()
    diag_anti: Set[int] = set()
    placement: List[int] = [-1] * n

    def backtrack(row: int) -> None:
        if row == n:
            board = ["." * col + "Q" + "." * (n - col - 1) for col in placement]
            solutions.append(board)
            return

        for col in range(n):
            d1 = row - col
            d2 = row + col
            if col in cols or d1 in diag_main or d2 in diag_anti:
                continue

            placement[row] = col
            cols.add(col)
            diag_main.add(d1)
            diag_anti.add(d2)

            backtrack(row + 1)

            cols.remove(col)
            diag_main.remove(d1)
            diag_anti.remove(d2)

    backtrack(0)
    return solutions


def count_n_queens_bitmask(n: int) -> int:
    """
    LeetCode #52 (N-Queens II):
    Counts all valid placements using integer bitmasks to prune occupied columns
    and diagonals in constant-time CPU bit operations.
    """
    full_mask = (1 << n) - 1
    total = 0

    def dfs(cols_mask: int, diag1_mask: int, diag2_mask: int) -> None:
        nonlocal total
        if cols_mask == full_mask:
            total += 1
            return

        available = full_mask & ~(cols_mask | diag1_mask | diag2_mask)
        while available:
            bit = available & -available  # Isolate lowest set bit
            available ^= bit
            dfs(cols_mask | bit, (diag1_mask | bit) << 1, (diag2_mask | bit) >> 1)

    dfs(0, 0, 0)
    return total


if __name__ == "__main__":
    print("Testing N-Queens Backtracking & Bitmask Constraint Pruning (LC #51 / #52)...")

    assert solve_n_queens(1) == [["Q"]]
    assert solve_n_queens(2) == []
    assert solve_n_queens(3) == []

    sol4 = solve_n_queens(4)
    assert len(sol4) == 2
    assert [".Q..", "...Q", "Q...", "..Q."] in sol4
    assert ["..Q.", "Q...", "...Q", ".Q.."] in sol4

    assert len(solve_n_queens(8)) == 92
    assert count_n_queens_bitmask(8) == 92
    print("All assertions passed.")

    t0 = time.perf_counter()
    sol12 = count_n_queens_bitmask(12)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert sol12 == 14_200
    print(f"Benchmark: Counted all {sol12:,} solutions for 12-Queens via bitmask pruning in {elapsed_ms:.2f} ms.")