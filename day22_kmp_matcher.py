import time
from typing import List


def build_lps(pattern: str) -> List[int]:
    """
    Computes the Longest Proper Prefix-Suffix (LPS) failure table in O(m) time.
    lps[i] = length of longest proper prefix of pattern[:i+1] that is also a suffix.
    """
    m = len(pattern)
    lps = [0] * m
    length = 0
    i = 1

    while i < m:
        if pattern[i] == pattern[length]:
            length += 1
            lps[i] = length
            i += 1
        elif length > 0:
            length = lps[length - 1]
        else:
            lps[i] = 0
            i += 1
    return lps


def str_str(haystack: str, needle: str) -> int:
    """
    LeetCode #28: Returns the first index of `needle` in `haystack`, or -1 if absent.
    Guaranteed O(n + m) time and O(m) space with zero backtracking.
    """
    if not needle:
        return 0
    n, m = len(haystack), len(needle)
    if m > n:
        return -1

    lps = build_lps(needle)
    i = 0
    j = 0
    while i < n:
        if haystack[i] == needle[j]:
            i += 1
            j += 1
            if j == m:
                return i - j
        elif j > 0:
            j = lps[j - 1]
        else:
            i += 1
    return -1


def kmp_find_all(text: str, pattern: str) -> List[int]:
    """Returns all (including overlapping) start offsets of `pattern` in `text` in O(n + m) time."""
    if not pattern:
        return []
    lps = build_lps(pattern)
    matches: List[int] = []
    i = 0
    j = 0
    n, m = len(text), len(pattern)

    while i < n:
        if text[i] == pattern[j]:
            i += 1
            j += 1
            if j == m:
                matches.append(i - j)
                j = lps[j - 1]
        elif j > 0:
            j = lps[j - 1]
        else:
            i += 1
    return matches


if __name__ == "__main__":
    print("Testing KMP Pattern Matching (LeetCode #28)...")

    assert str_str("sadbutsad", "sad") == 0
    assert str_str("leetcode", "leeto") == -1
    assert str_str("ababcabcabababd", "ababd") == 10
    assert kmp_find_all("aaaaa", "aa") == [0, 1, 2, 3]
    print("All assertions passed.")

    # Adversarial worst-case input for naive O(n*m) search: 500,000 'a's + 'b'
    haystack = ("a" * 500_000) + "b"
    needle = ("a" * 1_000) + "b"

    t0 = time.perf_counter()
    idx = str_str(haystack, needle)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert idx == 499_000
    print(f"Adversarial Benchmark: Matched 1,001-char needle across 500,001 chars in {elapsed_ms:.2f} ms.")