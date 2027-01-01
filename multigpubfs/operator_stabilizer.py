"""Exact operator orbits under a product of row-symmetric stabilizers."""
from array import array
from dataclasses import dataclass

from .structural_storage import ProofStorage, optional_proof


def _conjugate(move, n, i, j, kind):
    swap = list(range(n))
    swap[i], swap[j] = j, i
    if kind == "permutation":
        return tuple(swap[move[a]] for a in swap)
    mod, matrix = move
    return mod, tuple(matrix[a*n+b] for a in swap for b in swap)


@dataclass
class OperatorStabilizer:
    """Operator permutations for certified root-normalizing anchor swaps.

    The physical operator support is exact and deduplicated for distance
    layers. This cannot be used to count labeled words or return path labels.
    """
    blocks: tuple
    anchor_maps: dict
    labels: int

    @classmethod
    @optional_proof
    def compile(cls, moves, blocks, kind, check):
        tick = check if check is not None else lambda: None
        n = sum(map(len, blocks))
        labels = len(moves)
        support = {move: i for i, move in enumerate(moves)}
        if len(support) != labels:
            raise ValueError("OPERATOR_SUPPORT_NOT_DISTINCT")
        storage = ProofStorage(check)
        itemsize = array("I").itemsize
        compact = labels <= 1 << (8*itemsize)
        maps = {}
        for block in blocks:
            anchor = block[0]
            for j in block[1:]:
                tick()
                storage.retain(labels*itemsize if compact else storage.tuple_bytes(labels))
                image = array("I") if compact else []
                for move in moves:
                    tick()
                    child = _conjugate(move,n,anchor,j,kind)
                    if child not in support:
                        # Do not use an unverified transposition map.
                        return None
                    image.append(support[child])
                maps[(anchor,j)] = image if compact else tuple(image)
        if not maps:
            return None
        return cls(blocks,maps,labels)

    def pattern(self, rows):
        """Equality partition in each certified root block, not row values."""
        groups = []
        for block in self.blocks:
            parts = {}
            for i in block:
                parts.setdefault(rows[i],[]).append(i)
            groups.append(tuple(tuple(row) for row in parts.values()))
        return tuple(groups)

    def representatives(self, pattern, check=None):
        """One label per exact orbit; no enumeration of the stabilizer."""
        tick = check if check is not None else lambda: None
        parent = list(range(self.labels))
        size = [1]*self.labels

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a,b):
            a,b = find(a),find(b)
            if a != b:
                if size[a] < size[b]:
                    a,b = b,a
                parent[b] = a
                size[a] += size[b]

        for block, parts in zip(self.blocks,pattern):
            anchor = block[0]
            for part in parts:
                i = part[0]
                for j in part[1:]:
                    tick()
                    if i == anchor:
                        image = self.anchor_maps[(anchor,j)]
                        for label, other in enumerate(image):
                            if label != other:
                                union(label,other)
                    else:
                        # (i j)=(a i)(a j)(a i) in the root block.
                        left = self.anchor_maps[(anchor,i)]
                        right = self.anchor_maps[(anchor,j)]
                        for label in range(self.labels):
                            other = left[right[left[label]]]
                            if label != other:
                                union(label,other)
        result, seen = [], set()
        for label in range(self.labels):
            root = find(label)
            if root not in seen:
                seen.add(root)
                result.append(label)
        return tuple(result)
