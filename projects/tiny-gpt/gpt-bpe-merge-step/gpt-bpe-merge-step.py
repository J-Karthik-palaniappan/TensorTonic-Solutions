def merge_most_frequent(ids: list, new_id: int) -> tuple:
    """
    Returns (pair, new_ids): the most frequent neighbouring pair and the list with it merged.
    """
    l = len(ids)
    pair_counts = {}
    for i in range(l-1):
        pair = (ids[i], ids[i+1])
        pair_counts[pair] = pair_counts.get(pair, 0) + 1

    best_pair = max(pair_counts, key=pair_counts.get)

    out = []
    i = 0
    while i < l:
        if (i < l-1) and (ids[i], ids[i+1]) == best_pair:
            out.append(new_id)
            i += 1
        else:
            out.append(ids[i])
        i += 1

    return (best_pair, out)