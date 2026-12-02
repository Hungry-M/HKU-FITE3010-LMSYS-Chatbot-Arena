"""Batch Qwen preference sequences by actual length and padded token budget."""

MODES = {
    "exact4096": (0, 4096),
    "near4096": (64, 4096),
    "near6144": (64, 6144),
    "near8192": (64, 8192),
}


def groups(ordered, mode, *, max_batch=8):
    """Yield (row index, answer order, packed sequence) batches in length order."""
    allowed_gap, tokens = (64, 12288) if mode == "near12288" else MODES[mode]
    position = 0
    while position < len(ordered):
        width = len(ordered[position][2].input_ids)
        capacity = min(max_batch, max(1, tokens // width))
        limit = min(len(ordered), position + capacity)
        stop = position + 1
        while stop < limit and width - len(ordered[stop][2].input_ids) <= allowed_gap:
            stop += 1
        yield ordered[position:stop]
        position = stop
