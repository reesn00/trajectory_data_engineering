from .graph import path_to
from .reachability import Analysis


def _links(analysis):
    # Line shifts and changes in resolver confidence must not look like removed calls.
    return {(e.caller, e.callee) for e in analysis.selected if e.caller in analysis.parents}


def compare(old: Analysis, new: Analysis) -> dict:
    before, after = old.graph.functions, new.graph.functions
    old_links, new_links = _links(old), _links(new)
    lost = (old.parents.keys() & after) - new.parents.keys()
    return {
        "base": old.revision,
        "added_functions": sorted(after - before),
        "deleted_functions": sorted(before - after),
        "newly_unreachable": sorted(lost),
        "previous_paths": {key: path_to(old.parents, key) for key in sorted(lost)},
        "newly_reachable": sorted((new.parents.keys() & before) - old.parents.keys()),
        "removed_edges": sorted(old_links - new_links),
        "added_edges": sorted(new_links - old_links),
        "cut_edges": sorted((a, b) for a, b in old_links - new_links
                            if a in new.parents and b not in new.parents),
        "profiles": {p: sorted((seen & after) - new.profiles[p])
                     for p, seen in old.profiles.items() if p in new.profiles},
    }
