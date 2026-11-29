"""CPU-only import shims for the Ling-3.2-air reference (own code, no math).

`fla` (fla-core) imports `triton` at module import time; triton is a CUDA JIT
and is not installed here.  We register an inert stand-in so that the *pure
torch* parts of fla (fla.ops.kda.naive, fla.ops.kda.gate.naive_*, the nn.Module
wrappers) can be imported.  Any attempt to actually launch a Triton kernel
raises, so nothing can silently "run" through the stub.
"""
import importlib.abc
import importlib.machinery
import sys
import types


class _Inert:
    """Decorator-transparent placeholder: @x, @x(...), x.y, x[...] all work."""

    def __init__(self, name="triton"):
        self._name = name

    def __getattr__(self, item):
        if item.startswith("__") and item.endswith("__"):
            raise AttributeError(item)
        return _Inert(f"{self._name}.{item}")

    def __call__(self, *args, **kwargs):
        if self._name.endswith(("get_current_target", "get_device_properties")):
            raise RuntimeError("no triton device (CPU-only stub)")  # fla then selects 'cpu'
        if len(args) == 1 and not kwargs and isinstance(args[0], types.FunctionType):
            return _KernelStub(args[0])
        if len(args) == 1 and not kwargs and isinstance(args[0], (_KernelStub, _AnyBase)):
            return args[0]  # stacked decorators keep the refusing kernel stub
        return _Inert(self._name + "()")

    def __getitem__(self, item):
        return _Inert(self._name + "[]")

    def __mro_entries__(self, bases):  # `class X(triton.Something)` -> permissive base
        return (_AnyBase,)

    def __iter__(self):
        return iter(())

    def __repr__(self):
        return f"<inert {self._name}>"


class _AnyBase:
    """Base for fla classes that subclass triton classes (e.g. its Autotuner)."""

    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, item):
        if item.startswith("__") and item.endswith("__"):
            raise AttributeError(item)
        return _Inert(item)

    def __getitem__(self, grid):
        raise RuntimeError("Triton kernel cannot run on CPU (triton is stubbed)")


class _KernelStub:
    """What @triton.jit returns here: keeps the python source, refuses to run."""

    def __init__(self, fn):
        self.fn = fn
        self.__name__ = getattr(fn, "__name__", "kernel")
        self.__wrapped__ = fn

    def __getattr__(self, item):
        if item.startswith("__") and item.endswith("__"):
            raise AttributeError(item)
        return _Inert(item)

    def __getitem__(self, grid):
        raise RuntimeError(f"Triton kernel {self.__name__} cannot run on CPU (triton is stubbed)")

    def __call__(self, *args, **kwargs):
        # decorator stacking: @triton.heuristics(...)(kernel) etc. hands us back
        if len(args) == 1 and not kwargs and isinstance(args[0], (types.FunctionType, _KernelStub)):
            return args[0]
        raise RuntimeError(f"Triton kernel {self.__name__} cannot run on CPU (triton is stubbed)")


class _StubModule(types.ModuleType):
    def __getattr__(self, item):
        if item.startswith("__") and item.endswith("__"):
            raise AttributeError(item)
        return _Inert(f"{self.__name__}.{item}")


class _TritonFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "triton" or fullname.startswith("triton."):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        m = _StubModule(spec.name)
        m.__path__ = []
        if spec.name == "triton":
            m.__version__ = "3.3.0"  # only to silence fla's version warning
            m.next_power_of_2 = lambda n: 1 << (int(n) - 1).bit_length()
            m.cdiv = lambda a, b: -(-a // b)
        return m

    def exec_module(self, module):
        pass


def install_triton_stub():
    try:
        import triton  # noqa: F401  (real triton present: leave it alone)
        return False
    except ImportError:
        pass
    if not any(isinstance(f, _TritonFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _TritonFinder())
    return True


class no_torch_compile:
    """fla decorates a few helpers with @torch.compile at import time; with the
    triton stub in place torch's inductor must not be pulled in.  Identity here
    (eager execution; numerically the same functions)."""

    def __enter__(self):
        import torch
        self._torch, self._orig = torch, torch.compile
        torch.compile = lambda fn=None, *a, **k: fn if fn is not None else (lambda f: f)
        return self

    def __exit__(self, *exc):
        self._torch.compile = self._orig
        return False
