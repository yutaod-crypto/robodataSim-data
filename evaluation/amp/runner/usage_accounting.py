"""Staged AMP client hook. Frozen provider is intentionally unchanged."""
def prompt_tokens(usage):
    # AMP Turn usage separates uncached input, cache reads, and cache writes.
    # Context calibration must include all three, unlike billing's input subtotal.
    return sum(usage.get(k, 0) or 0 for k in (
        'input_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens'))
