import hashlib
import time
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple


class TreeNode:
    __slots__ = ("val", "left", "right")

    def __init__(
        self,
        val: int = 0,
        left: Optional["TreeNode"] = None,
        right: Optional["TreeNode"] = None,
    ) -> None:
        self.val = val
        self.left = left
        self.right = right


def find_duplicate_subtrees(root: Optional[TreeNode]) -> List[TreeNode]:
    """
    LeetCode #652 (Find Duplicate Subtrees) — Bottom-Up Canonical ID Interning.
    Assigns each distinct (val, left_id, right_id) structure a unique integer ID so
    structural subtree hashing runs in strict O(N) time instead of O(N^2) string concat.

    Time Complexity:  O(N)
    Space Complexity: O(N)
    """
    triple_to_id: Dict[Tuple[int, int, int], int] = {}
    id_counts: Counter[int] = Counter()
    duplicates: List[TreeNode] = []

    def dfs(node: Optional[TreeNode]) -> int:
        if node is None:
            return 0
        triple = (node.val, dfs(node.left), dfs(node.right))
        sub_id = triple_to_id.get(triple)
        if sub_id is None:
            sub_id = len(triple_to_id) + 1
            triple_to_id[triple] = sub_id
        id_counts[sub_id] += 1
        if id_counts[sub_id] == 2:
            duplicates.append(node)
        return sub_id

    dfs(root)
    return duplicates


def _sha256_hex(data: str) -> str:
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


class MerkleTree:
    """
    Cryptographic Merkle Tree for O(1) catalog root verification and O(log N) inclusion proofs.
    Used to pin MCP tool schemas and detect silent post-approval rug-pull mutations.
    """

    def __init__(self, items: Sequence[str]) -> None:
        self.items: Tuple[str, ...] = tuple(items)
        self._levels: List[List[str]] = []

        if not items:
            self._levels = [[_sha256_hex("empty")]]
            return

        current = [_sha256_hex(f"leaf:{item}") for item in items]
        self._levels.append(current)

        while len(current) > 1:
            nxt: List[str] = []
            for i in range(0, len(current), 2):
                left = current[i]
                right = current[i + 1] if (i + 1) < len(current) else left
                nxt.append(_sha256_hex(f"node:{left}:{right}"))
            self._levels.append(nxt)
            current = nxt

    @property
    def root(self) -> str:
        return self._levels[-1][0]

    def inclusion_proof(self, index: int) -> List[Tuple[str, str]]:
        """Returns O(log N) sibling hashes as (side, sibling_hash) from leaf to root."""
        if not (0 <= index < len(self.items)):
            raise IndexError(f"Leaf index {index} out of range")
        proof: List[Tuple[str, str]] = []
        idx = index
        for level in self._levels[:-1]:
            if idx % 2 == 0:
                sib_idx = idx + 1 if (idx + 1) < len(level) else idx
                proof.append(("right", level[sib_idx]))
            else:
                proof.append(("left", level[idx - 1]))
            idx //= 2
        return proof

    @staticmethod
    def verify_proof(item: str, proof: Sequence[Tuple[str, str]], expected_root: str) -> bool:
        digest = _sha256_hex(f"leaf:{item}")
        for side, sibling in proof:
            if side == "right":
                digest = _sha256_hex(f"node:{digest}:{sibling}")
            else:
                digest = _sha256_hex(f"node:{sibling}:{digest}")
        return digest == expected_root


if __name__ == "__main__":
    print("Testing Find Duplicate Subtrees (LC #652) & Merkle Tree Integrity...")

    # LC #652 classic tree: [1, 2, 3, 4, null, 2, 4, null, null, 4]
    root = TreeNode(
        1,
        TreeNode(2, TreeNode(4), None),
        TreeNode(3, TreeNode(2, TreeNode(4), None), TreeNode(4)),
    )
    dups = find_duplicate_subtrees(root)
    assert sorted(node.val for node in dups) == [2, 4]

    # Merkle tree root & tamper detection
    tools = [f"tool_{i}:schema_v1" for i in range(16)]
    mt = MerkleTree(tools)
    proof_5 = mt.inclusion_proof(5)
    assert len(proof_5) == 4  # log2(16) = 4 hashes
    assert MerkleTree.verify_proof("tool_5:schema_v1", proof_5, mt.root) is True
    assert MerkleTree.verify_proof("tool_5:schema_rugpull", proof_5, mt.root) is False

    tampered = list(tools)
    tampered[11] = "tool_11:mutated_description"
    assert MerkleTree(tampered).root != mt.root
    print("All assertions passed.")

    # Throughput benchmark: 8,192 leaf Merkle tree + proof verification
    big_items = [f"mcp_tool_{i}:v1" for i in range(8_192)]
    t0 = time.perf_counter()
    big_tree = MerkleTree(big_items)
    build_ms = (time.perf_counter() - t0) * 1000.0

    proof = big_tree.inclusion_proof(4_096)
    assert len(proof) == 13
    assert MerkleTree.verify_proof(big_items[4_096], proof, big_tree.root) is True
    print(f"Benchmark: Built 8,192-leaf Merkle tree (proof len={len(proof)}) in {build_ms:.2f} ms.")