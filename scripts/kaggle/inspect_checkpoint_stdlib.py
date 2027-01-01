"""Structural inspection of a PyTorch checkpoint WITHOUT torch (stdlib only).

A torch.save archive is a zip holding a pickle plus tensor storages. The pickle
is read with a restricted unpickler: only a few safe builtins are resolved,
every torch/numpy global becomes an inert stub and tensor storages are never
materialised, so the top-level structure (keys, ints, the config dict) can be
checked on a host that has no PyTorch installed.

Usage: inspect_checkpoint_stdlib.py CHECKPOINT.pt [--require KEY ...]
Exit codes: 0 structure OK, 1 structure incomplete / unreadable.
"""
import collections
import copyreg
import pickle
import sys
import zipfile

REQUIRED = ("model", "optimizer", "scheduler", "scaler", "epoch", "step", "rng", "config", "best")


class _Inert:
    """Stands in for any torch/numpy class or tensor: callable, stateless, inert."""
    def __init__(self, *a, **k): pass
    def __call__(self, *a, **k): return _Inert()
    def __setstate__(self, state): pass
    def __repr__(self): return "<inert>"


_SAFE = {
    ("collections", "OrderedDict"): collections.OrderedDict,
    ("_codecs", "encode"): __import__("_codecs").encode,
    ("copyreg", "_reconstructor"): copyreg._reconstructor,
    ("builtins", "set"): set, ("builtins", "frozenset"): frozenset,
    ("builtins", "slice"): slice, ("builtins", "complex"): complex,
    ("builtins", "bytearray"): bytearray,
}


class _Restricted(pickle.Unpickler):
    def find_class(self, module, name):
        key = (module, name)
        if key in _SAFE:
            return _SAFE[key]
        if module == "builtins" and hasattr(__import__("builtins"), name):
            return getattr(__import__("builtins"), name)
        if module.split(".")[0] in ("torch", "numpy"):
            # a class-like stub: NEWOBJ/REDUCE/BUILD/CALL all succeed and stay inert
            return type(name, (_Inert,), {"__new__": lambda cls, *a, **k: object.__new__(cls)})
        raise pickle.UnpicklingError(f"refusing to resolve global {module}.{name}")

    def persistent_load(self, pid):
        return _Inert()  # tensor storage: never materialised


def inspect(path):
    with zipfile.ZipFile(path) as zf:
        pkl = [n for n in zf.namelist() if n.endswith("/data.pkl") or n == "data.pkl"]
        if not pkl:
            raise ValueError("not a torch.save zip archive (no data.pkl)")
        obj = _Restricted(zf.open(pkl[0])).load()
    if not isinstance(obj, dict):
        raise ValueError(f"top-level object is {type(obj).__name__}, expected dict")
    return obj


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__.splitlines()[0]); return 2
    path, required = argv[0], REQUIRED
    if "--require" in argv:
        required = tuple(argv[argv.index("--require") + 1:])
    try:
        ck = inspect(path)
    except Exception as exc:
        print(f"unreadable checkpoint: {type(exc).__name__}: {exc}")
        return 1
    missing = [k for k in required if k not in ck or ck[k] is None]
    ints = {k: ck.get(k) for k in ("epoch", "step", "epoch_batches_done") if k in ck}
    config = ck.get("config") if isinstance(ck.get("config"), dict) else {}
    non_int = [k for k in ("epoch", "step") if not isinstance(ck.get(k), int)]
    problems = ([f"lacks {missing}"] if missing else []) + ([f"non-integer {non_int}"] if non_int else [])
    print(f"checkpoint: keys={len(ck)} {ints} planned_epochs={config.get('epochs')} "
          f"one_cycle={config.get('one_cycle')} batch_size={config.get('batch_size')}")
    if problems:
        print("; ".join(problems)); return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
