"""Deterministic prefix-only request grouping for a compact Base dictionary."""

COMPACT_GROUP_STRATEGIES = ("SINGLETON", "CONTIG4", "OVERLAP4")


def prefix_overlap_order(prefixes):
    """Return caller row numbers in internal four-request group order.

    Take the first unassigned row as the next seed and pick three remaining
    rows that add the fewest new token types, breaking ties by caller order.
    Request-local histories, positions and answers are independent of the
    group order. Only the common dictionary is shared.
    """
    types = [set(row) for row in prefixes]
    remaining = set(range(len(types)))
    order = []
    while len(remaining) > 4:
        first = min(remaining)
        group = [first]
        remaining.remove(first)
        union = types[first].copy()
        for _ in range(3):
            chosen = min(remaining, key=lambda index: (len(types[index] - union), index))
            group.append(chosen)
            remaining.remove(chosen)
            union.update(types[chosen])
        order.extend(sorted(group))
    order.extend(sorted(remaining))
    return order
