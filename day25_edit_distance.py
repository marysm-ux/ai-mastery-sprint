import time
from typing import Sequence, Tuple


def min_edit_distance(word1: str, word2: str) -> int:
    """
    LeetCode #72 (Edit Distance / Levenshtein Distance):
    Computes the minimum number of single-character insertions, deletions, or
    substitutions required to transform `word1` into `word2`.

    Time Complexity:  O(m * n)
    Space Complexity: O(min(m, n)) using rolling 1D DP rows.
    """
    if len(word1) < len(word2):
        word1, word2 = word2, word1

    n = len(word2)
    prev = list(range(n + 1))

    for i, c1 in enumerate(word1, start=1):
        curr = [i] + [0] * n
        for j, c2 in enumerate(word2, start=1):
            if c1 == c2:
                curr[j] = prev[j - 1]
            else:
                curr[j] = 1 + min(prev[j], curr[j - 1], prev[j - 1])
        prev = curr

    return prev[n]


def line_patch_minimality(
    original_lines: Sequence[str], patched_lines: Sequence[str]
) -> Tuple[int, float]:
    """
    Computes exact line-level Levenshtein edit distance between original and
    patched source slices to quantify patch minimality for Stage 2 repair scoring.
    Returns (line_edit_distance, change_ratio).
    """
    a = list(original_lines)
    b = list(patched_lines)
    if len(a) < len(b):
        a, b = b, a

    n = len(b)
    prev = list(range(n + 1))
    for i, line_a in enumerate(a, start=1):
        curr = [i] + [0] * n
        for j, line_b in enumerate(b, start=1):
            if line_a == line_b:
                curr[j] = prev[j - 1]
            else:
                curr[j] = 1 + min(prev[j], curr[j - 1], prev[j - 1])
        prev = curr

    dist = prev[n]
    denom = max(len(original_lines), len(patched_lines), 1)
    return dist, dist / denom


if __name__ == "__main__":
    print("Testing Edit Distance / Levenshtein DP (LeetCode #72)...")

    assert min_edit_distance("horse", "ros") == 3
    assert min_edit_distance("intention", "execution") == 5
    assert min_edit_distance("", "abc") == 3
    assert min_edit_distance("same", "same") == 0

    orig = [
        "def get_user(conn, name):",
        "    cur = conn.cursor()",
        "    return cur.execute(f\"SELECT * FROM users WHERE name='{name}'\").fetchall()",
    ]
    fixed = [
        "def get_user(conn, name):",
        "    cur = conn.cursor()",
        "    return cur.execute('SELECT * FROM users WHERE name = ?', (name,)).fetchall()",
    ]
    line_dist, ratio = line_patch_minimality(orig, fixed)
    assert line_dist == 1 and abs(ratio - (1.0 / 3.0)) < 1e-9
    print("All assertions passed.")

    # Throughput benchmark: 500 x 500 string transformation
    s1 = "abracadabra_" * 42
    s2 = "alacazam_xy_" * 42
    t0 = time.perf_counter()
    dist = min_edit_distance(s1, s2)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert dist > 0
    print(f"Benchmark: Computed {len(s1)}x{len(s2)} edit distance ({dist}) in {elapsed_ms:.2f} ms.")