"""Bind a worksheet case to the source of a native SGLang layer.

The generation host reads Python as data. Only the device worker imports
SGLang, after selecting the requested installation or project tree.
"""

import ast
import hashlib
import importlib
import inspect
import os
from pathlib import Path
import re
import subprocess
import sys


VERSION = "0.5.18"


def _relative(module):
    if not isinstance(module, str) or not re.fullmatch(r"sglang(?:\.[A-Za-z_]\w*)+", module):
        raise ValueError(f"invalid SGLang module {module!r}")
    return module.replace(".", "/") + ".py"


def _python_root(root):
    root = Path(root).expanduser().resolve()
    for candidate in (root / "python", root):
        if (candidate / "sglang" / "__init__.py").is_file():
            return candidate
    raise ValueError(f"No python/sglang or sglang package in {root}")


def _sha(data):
    # A Windows checkout may use CRLF for the same source stored as LF in Git.
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


class SourceTree:
    """Read either the working files or an immutable Git revision, never both."""

    def __init__(self, root, ref=None):
        if not root:
            raise ValueError("specify an SGLang source tree")
        self.root = Path(root).expanduser().resolve()
        self._files = {}
        self._classes = {}
        self.revision = "WORKTREE"
        if ref is None:
            self.python = _python_root(self.root)
        else:
            sha = self._git("rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}")
            self.revision = sha.decode("ascii").strip()
            if not re.fullmatch(r"[a-f0-9]{40,64}", self.revision):
                raise ValueError(f"invalid SGLang revision {ref!r}")

    def _git(self, *args):
        try:
            return subprocess.run(
                ["git", "-C", str(self.root), *args], check=True, capture_output=True
            ).stdout
        except subprocess.CalledProcessError as exc:
            raise ValueError(exc.stderr.decode(errors="replace").strip()) from exc
        except OSError as exc:
            raise ValueError(f"cannot read SGLang revision: {exc}") from exc

    def describe_file(self, module):
        relative = _relative(module)
        if module not in self._files:
            path = "python/" + relative
            if self.revision == "WORKTREE":
                file = (self.python / relative).resolve()
                if not file.is_relative_to(self.python):
                    raise ValueError(f"source outside SGLang project: {file}")
                try:
                    data = file.read_bytes()
                except OSError as exc:
                    raise ValueError(f"cannot read {file}: {exc}") from exc
            else:
                data = self._git("cat-file", "blob", f"{self.revision}:{path}")
            self._files[module] = (data, dict(module=module, path=path, sha256=_sha(data),
                                              version=VERSION, revision=self.revision))
        return self._files[module][1].copy()

    def describe(self, module, class_name):
        source = self.describe_file(module)
        if module not in self._classes:
            try:
                tree = ast.parse(self._files[module][0], filename=source["path"])
            except SyntaxError as exc:
                raise ValueError(f"cannot parse {source['path']}: {exc}") from exc
            self._classes[module] = [node for node in tree.body if isinstance(node, ast.ClassDef)]
        classes = [node for node in self._classes[module] if node.name == class_name]
        if len(classes) != 1:
            raise ValueError(f"expected a unique native class {module}.{class_name}")
        cls = classes[0]
        methods = [m for m in cls.body if isinstance(m, ast.FunctionDef) and m.name == "forward"]
        if len(methods) != 1:
            raise ValueError(f"expected a native forward in {module}.{class_name}")
        method = methods[0]
        params = method.args
        args = params.posonlyargs + params.args + params.kwonlyargs
        return dict(source, class_name=class_name, class_line=cls.lineno, forward_line=method.lineno,
                    forward_args=[a.arg for a in args if a.arg != "self"])


def bootstrap():
    """Run before capture hooks or model loading can bind another SGLang."""
    root = os.environ.get("SGLANG_ROOT")
    if not root:
        return
    try:
        python = _python_root(root)
    except ValueError as exc:
        raise NotImplementedError(str(exc)) from exc
    existing = sys.modules.get("sglang")
    if existing is not None and Path(existing.__file__).resolve().parent != python / "sglang":
        raise NotImplementedError(f"SGLang already imported from {existing.__file__}, expected {python}")
    if not sys.path or sys.path[0] != str(python):
        sys.path.insert(0, str(python))


def load_native(native):
    """Verify source, version and actual forward owner before constructing a layer."""
    source = native.get("source") or {}
    module, name = native.get("module"), native.get("class_name")
    if (not isinstance(module, str) or not module.startswith("sglang.srt.models.")
            or not isinstance(name, str) or not name.isidentifier()
            or source.get("module") != module or source.get("class_name") != name
            or source.get("version") != VERSION or not source.get("sha256")):
        raise NotImplementedError(f"missing or incompatible native source for {module}.{name}")
    bootstrap()
    package = importlib.import_module("sglang")
    version = str(getattr(package, "__version__", "unknown"))
    if not re.match(rf"^v?{re.escape(VERSION)}(?:$|[.+-])", version):
        raise NotImplementedError(f"expected SGLang DAS {VERSION}, found {version} at {package.__file__}")
    python = Path(package.__file__).resolve().parent.parent
    try:
        tree = SourceTree(python)
        actual = tree.describe(module, name)
        if native.get("parent_module"):
            parent = tree.describe_file(native["parent_module"])
            if parent["sha256"] != native.get("parent_source", {}).get("sha256"):
                raise NotImplementedError(f"mismatched parent module source: {parent['path']}")
        if native.get("backend_source"):
            expected_backend = native["backend_source"]
            backend = tree.describe_file(expected_backend["module"])
            if backend["sha256"] != expected_backend["sha256"]:
                raise NotImplementedError(f"mismatched native backend source: {backend['path']}")
    except ValueError as exc:
        raise NotImplementedError(str(exc)) from exc
    for key in ("path", "sha256", "class_line", "forward_line", "forward_args"):
        if actual[key] != source.get(key):
            raise NotImplementedError(
                f"native source mismatch for {module}.{name} in {python}, "
                f"{key}: expected {source.get(key)}, found {actual[key]}"
            )
    expected = (python / _relative(module)).resolve()
    imported = importlib.import_module(module)
    cls = getattr(imported, name, None)
    if (Path(imported.__file__).resolve() != expected or not inspect.isclass(cls)
            or cls.__module__ != module or cls.__name__ != name):
        raise NotImplementedError(f"expected {module}.{name} defined in {expected}")
    forward = inspect.unwrap(cls.forward)
    if (forward.__qualname__ != name + ".forward" or forward.__module__ != module
            or Path(inspect.getfile(forward)).resolve() != expected):
        raise NotImplementedError(f"unexpected forward implementation for {module}.{name}")
    evidence = dict(source, sglang_version=version, file=str(expected),
                    forward=module + "." + forward.__qualname__)
    if "backend_source" in native:
        evidence["backend_source"] = native["backend_source"]
    return cls, evidence
