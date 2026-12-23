from __future__ import annotations


class Skip(Exception):
    """Raised by a test that cannot run yet (e.g. cache not built); reported as SKIPPED."""


def skip(msg):
    raise Skip(msg)


def need_cache(ds, split, kind="feature"):
    from src.ugl_net import context_features as cf
    from src.ugl_net import feature_cache as fc
    ok = fc.is_complete(ds, split) if kind == "feature" else cf.is_complete(ds, split)
    if not ok:
        skip(f"{kind} cache {ds}/{split} not built yet")
