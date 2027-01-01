"""Small shared worker placement primitives, independent of server state."""
def validate_names(workers, *, max_name_length=256):
    """An empty list is automatic selection; preserve an explicit pool's order."""
    if not isinstance(workers, list) or len(workers) > 256 or any(
        not isinstance(w, str) or not w or w != w.strip()
        or len(w) > max_name_length or any(ord(c) < 32 for c in w)
        for w in workers
    ):
        raise ValueError("Worker Pool needs a list of valid worker names")
    if len(set(workers)) != len(workers):
        raise ValueError("Worker Pool contains duplicate names")
    if "auto" in workers:
        raise ValueError("Leave the Worker Pool empty for automatic selection")
    return workers.copy()


def configured_names(workers, *, local_name=None):
    """Resolve the local alias before checking membership or pinning a pool."""
    names = validate_names(workers)
    if local_name is not None:
        names = [local_name if name == "local" else name for name in names]
    return validate_names(names)


def select_names(workers, available, *, local_name=None):
    """Filter eligible workers by an explicit allowlist, never broadening it."""
    available = list(available)
    names = configured_names(workers, local_name=local_name)
    return [name for name in names if name in available] if names else available
