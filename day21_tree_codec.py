import time
from collections import deque
from typing import List, Optional


class TreeNode:
    __slots__ = ("val", "left", "right")

    def __init__(self, val: int = 0, left: Optional["TreeNode"] = None, right: Optional["TreeNode"] = None) -> None:
        self.val = val
        self.left = left
        self.right = right


class TreeCodec:
    """
    LeetCode #297: Lossless Binary Tree Serialization & Deserialization.
    Uses iterative BFS with '#' null sentinels to guarantee O(n) time, O(n) space,
    and zero recursion-depth risk on deeply skewed trees.
    """

    NULL_TOKEN = "#"

    def serialize(self, root: Optional[TreeNode]) -> str:
        if root is None:
            return ""
        tokens: List[str] = []
        queue: deque[Optional[TreeNode]] = deque([root])
        while queue:
            node = queue.popleft()
            if node is None:
                tokens.append(self.NULL_TOKEN)
            else:
                tokens.append(str(node.val))
                queue.append(node.left)
                queue.append(node.right)
        # Trim trailing null sentinels for compact wire representation
        while tokens and tokens[-1] == self.NULL_TOKEN:
            tokens.pop()
        return ",".join(tokens)

    def deserialize(self, data: str) -> Optional[TreeNode]:
        if not data:
            return None
        tokens = data.split(",")
        root = TreeNode(int(tokens[0]))
        queue: deque[TreeNode] = deque([root])
        idx = 1
        n = len(tokens)

        while queue and idx < n:
            parent = queue.popleft()
            if idx < n and tokens[idx] != self.NULL_TOKEN:
                parent.left = TreeNode(int(tokens[idx]))
                queue.append(parent.left)
            idx += 1

            if idx < n and tokens[idx] != self.NULL_TOKEN:
                parent.right = TreeNode(int(tokens[idx]))
                queue.append(parent.right)
            idx += 1

        return root


def trees_equal(a: Optional[TreeNode], b: Optional[TreeNode]) -> bool:
    stack = [(a, b)]
    while stack:
        n1, n2 = stack.pop()
        if n1 is None and n2 is None:
            continue
        if n1 is None or n2 is None or n1.val != n2.val:
            return False
        stack.append((n1.left, n2.left))
        stack.append((n1.right, n2.right))
    return True


if __name__ == "__main__":
    print("Testing Tree Serialization Codec (LeetCode #297)...")
    codec = TreeCodec()

    # Empty tree & standard balanced tree
    assert codec.deserialize(codec.serialize(None)) is None
    sample = TreeNode(1, TreeNode(2), TreeNode(3, TreeNode(-4), TreeNode(5)))
    encoded = codec.serialize(sample)
    assert trees_equal(sample, codec.deserialize(encoded))

    # Skewed 20,000-node tree (would crash recursive DFS with RecursionError)
    n_nodes = 20_000
    root = TreeNode(0)
    curr = root
    for i in range(1, n_nodes):
        curr.right = TreeNode(i)
        curr = curr.right

    t0 = time.perf_counter()
    wire = codec.serialize(root)
    rebuilt = codec.deserialize(wire)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert trees_equal(root, rebuilt)
    print(f"All assertions passed. Round-tripped {n_nodes:,}-node skewed tree in {elapsed_ms:.2f} ms.")