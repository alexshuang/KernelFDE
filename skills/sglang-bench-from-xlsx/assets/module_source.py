"""Bind a worksheet case to the source of a native SGLang layer.

The generation host reads Python as data. Only the device worker imports
SGLang, after selecting the requested installation or project tree.
"""

import ast
import hashlib
import importlib
import importlib.util
import inspect
import os
from pathlib import Path
import re
import subprocess
import sys
import warnings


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
        self._bodies = {}
        self.revision = "WORKTREE"
        if ref is None:
            self.python = _python_root(self.root)
            self.version = "source"
        else:
            sha = self._git("rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}")
            self.revision = sha.decode("ascii").strip()
            if not re.fullmatch(r"[a-f0-9]{40,64}", self.revision):
                raise ValueError(f"invalid SGLang revision {ref!r}")
            # The revision identifies the generation input, not a runtime dependency.
            self.version = "git:" + self.revision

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
                if self.python not in file.parents:
                    raise ValueError(f"source outside SGLang project: {file}")
                try:
                    data = file.read_bytes()
                except OSError as exc:
                    raise ValueError(f"cannot read {file}: {exc}") from exc
            else:
                data = self._git("cat-file", "blob", f"{self.revision}:{path}")
            self._files[module] = (data, dict(module=module, path=path, sha256=_sha(data),
                                              version=self.version, revision=self.revision))
        return self._files[module][1].copy()

    def read_file(self, module):
        self.describe_file(module)
        return self._files[module][0]

    def _body(self, module):
        if module not in self._bodies:
            source = self.describe_file(module)
            try:
                tree = ast.parse(self._files[module][0], filename=source["path"])
            except SyntaxError as exc:
                raise ValueError(f"cannot parse {source['path']}: {exc}") from exc
            self._bodies[module] = tree.body
        return self._bodies[module]

    def _class(self, module, class_name):
        classes = [node for node in self._body(module)
                   if isinstance(node, ast.ClassDef) and node.name == class_name]
        if len(classes) != 1:
            raise ValueError(f"expected a unique native class {module}.{class_name}")
        return classes[0]

    def _method(self, module, cls):
        methods = [m for m in cls.body if isinstance(m, ast.FunctionDef) and m.name == "forward"]
        if len(methods) != 1:
            raise ValueError(f"expected a native forward in {module}.{cls.name}")
        method = methods[0]
        params = method.args
        args = params.posonlyargs + params.args + params.kwonlyargs
        return dict(forward_line=method.lineno, forward_args=[a.arg for a in args if a.arg != "self"])

    def _platform_binding(self, module, name):
        """Resolve V4's two concrete classes without importing either backend."""
        cls = self._class(module, name)
        owner, owner_module = cls, module
        if not any(isinstance(node, ast.FunctionDef) and node.name == "forward" for node in cls.body):
            # The non-CUDA branch inherits forward from the first imported mixin.
            base = cls.bases[0] if cls.bases else None
            imports = [(node.module, item.name) for node in self._body(module)
                       if isinstance(node, ast.ImportFrom) and not node.level and node.module
                       and node.module.startswith("sglang.srt.models.")
                       for item in node.names if isinstance(base, ast.Name)
                       and (item.asname or item.name) == base.id]
            if len(imports) != 1:
                raise ValueError(f"unresolved native forward owner of {module}.{name}")
            owner_module, owner_name = imports[0]
            owner = self._class(owner_module, owner_name)
        return dict(class_name=name, class_line=cls.lineno, forward_class=owner.name,
                    forward_module=owner_module, sha256=self.describe_file(owner_module)["sha256"],
                    **self._method(owner_module, owner))

    def describe(self, module, class_name):
        source = self.describe_file(module)
        if any(isinstance(n, ast.ImportFrom) and n.module == "sglang.srt.layers.layer_boundary"
               and any(item.name in ("append_stages", "layer_stack") for item in n.names)
               for n in self._body(module)):
            source["layer_stack"] = True
        aliases = [n for n in self._body(module) if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == class_name for t in n.targets)]
        if len(aliases) == 1 and isinstance(aliases[0].value, ast.IfExp):
            expr = aliases[0].value
            if (not isinstance(expr.test, ast.Name) or expr.test.id != "_is_cuda"
                    or not all(isinstance(x, ast.Name) for x in (expr.body, expr.orelse))):
                raise ValueError(f"unsupported platform alias {module}.{class_name}")
            variants = {key: self._platform_binding(module, node.id)
                        for key, node in (("cuda", expr.body), ("platform", expr.orelse))}
            return dict(source, class_name=class_name, class_line=aliases[0].lineno,
                        variants=variants, forward_line=variants["platform"]["forward_line"],
                        forward_args=variants["platform"]["forward_args"])
        cls = self._class(module, class_name)
        return dict(source, class_name=class_name, class_line=cls.lineno, **self._method(module, cls))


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


def _glm_registry_matches(tree, native):
    """GLM substitutes the registered model before loading the actual DeepSeek layer."""
    arch = "GlmMoeDsaForCausalLM"
    architectures = native.get("params", {}).get("architectures")
    if (native.get("module") != "sglang.srt.models.deepseek_v2"
            or native.get("class_name") != "DeepseekV2DecoderLayer"
            or native.get("parent_module") != "sglang.srt.models.glm4_moe"
            or native.get("backend_source", {}).get("module") != "sglang.srt.layers.attention.dsa_backend"
            or architectures not in ([arch], [arch + "NextN"])):
        return False
    parent = native["parent_module"]
    body = tree._body(parent)
    entries = [node.value for node in body if isinstance(node, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == "EntryClass" for t in node.targets)]
    if len(entries) != 1 or not isinstance(entries[0], (ast.List, ast.Tuple)):
        return False
    registered = {n.id for n in entries[0].elts if isinstance(n, ast.Name)}
    imports = {(n.module, item.name) for n in body if isinstance(n, ast.ImportFrom) and not n.level
               for item in n.names if not item.asname}
    required = {arch: ("sglang.srt.models.deepseek_v2", "DeepseekV2ForCausalLM")}
    if architectures == [arch + "NextN"]:
        required[arch + "NextN"] = ("sglang.srt.models.deepseek_nextn", "DeepseekV3ForCausalLMNextN")
    for name, (module, base) in required.items():
        if name not in registered or (module, base) not in imports:
            return False
        bases = tree._class(parent, name).bases
        if len(bases) != 1 or not isinstance(bases[0], ast.Name) or bases[0].id != base:
            return False
    return True


def installed_tree():
    """Find the selected package without importing SGLang or touching the GPU."""
    if os.environ.get("SGLANG_ROOT"):
        return SourceTree(os.environ["SGLANG_ROOT"])
    spec = importlib.util.find_spec("sglang")
    if spec and spec.origin:
        return SourceTree(Path(spec.origin).resolve().parent.parent)
    return None


# These adapters move residual into the batch on newer DAS builds. Other
# decoders, notably HYV3, still accept residual even with a layer stack.
BATCH_RESIDUAL = {"DeepseekV2DecoderLayer", "Qwen3DecoderLayer", "Qwen3_5AttentionDecoderLayer"}


def _forward_inputs(source, actual):
    """Keyword arguments the one-layer adapters supply, excluding optional defaults."""
    name = actual["class_name"]
    inputs = set(source["forward_args"])
    if name == "Qwen3_VisionBlock":
        return {"x", "cu_seqlens", "rotary_pos_emb_cos", "rotary_pos_emb_sin", "forward_metadata"}
    if name == "Qwen3_5ForCausalLMMTP":
        return {"input_ids", "positions", "forward_batch"}
    if "positions" in inputs and "hidden_states" in inputs:
        inputs = {"positions", "hidden_states", "forward_batch"}
        if name == "DeepseekV4DecoderLayer":
            inputs.update(("input_ids", "input_ids_global"))
        if name == "DeepseekV2DecoderLayer":
            inputs.add("zero_allocator")
        if name == "HYV4DecoderLayer":
            inputs.update(("zero_allocator", "prev_topk_indices"))
        if name == "HYV3DecoderLayer" or (name in BATCH_RESIDUAL and not actual.get("layer_stack")):
            inputs.add("residual")
    elif name in BATCH_RESIDUAL and actual.get("layer_stack"):
        inputs.discard("residual")
    return inputs


def _check_forward(tree, source, actual, binding):
    """Check callable inputs, not source lines or the complete list of optional parameters."""
    module = binding.get("forward_module", actual["module"])
    name = binding.get("forward_class", binding["class_name"])
    cls = tree._class(module, name)
    args = next(m.args for m in cls.body if isinstance(m, ast.FunctionDef) and m.name == "forward")
    positional = args.posonlyargs + args.args
    if not positional or positional[0].arg != "self":
        raise ValueError(f"{module}.{name}.forward requires an instance method")
    required = {a.arg for a in positional[1:len(positional) - len(args.defaults)]}
    required.update(a.arg for a, default in zip(args.kwonlyargs, args.kw_defaults) if default is None)
    accepted = {a.arg for a in args.args + args.kwonlyargs}
    supplied = _forward_inputs(source, actual)
    missing = required - supplied
    unexpected = supplied - accepted if not args.kwarg else set()
    if missing or unexpected:
        raise ValueError(f"incompatible {module}.{name}.forward: extra required inputs {sorted(missing)}, "
                         f"unsupported wrapper keywords {sorted(unexpected)}")


def _check_files(tree, native):
    """Bind to this installation. The generated digests describe provenance only."""
    source = native.get("source") or {}
    module, name = native.get("module"), native.get("class_name")
    if (not isinstance(module, str) or not module.startswith("sglang.srt.models.")
            or not isinstance(name, str) or not name.isidentifier()
            or source.get("module") != module or source.get("class_name") != name
            or not source.get("forward_args") or not source.get("sha256")):
        raise NotImplementedError(f"missing or incompatible native source for {module}.{name}")
    checks = [("source", module)]
    if native.get("parent_module"):
        checks.append(("parent_source", native["parent_module"]))
    if native.get("backend_source"):
        checks.append(("backend_source", native["backend_source"]["module"]))
    files, errors, changes = {}, [], []
    for role, module in checks:
        expected = native.get(role, {})
        try:
            if role == "source":
                actual = tree.describe(module, name)
                for key, binding in actual.get("variants", {"default": actual}).items():
                    planned = source.get("variants", {}).get(key, source)
                    _check_forward(tree, planned, actual, binding)
            else:
                actual = tree.describe_file(module)
                tree._body(module)
                if (role == "parent_source" and module == "sglang.srt.models.glm4_moe"
                        and not _glm_registry_matches(tree, native)):
                    raise ValueError("incompatible GLM DSA registration or base class")
            path = tree.python / _relative(module)
            exact = actual["sha256"] == expected.get("sha256")
            for key, variant in actual.get("variants", {}).items():
                if variant["sha256"] != expected.get("variants", {}).get(key, {}).get("sha256"):
                    exact = False
            actual.update(file=str(path), expected_sha256=expected.get("sha256"),
                          expected_revision=expected.get("revision"), match="exact" if exact else "compatible")
            if not exact:
                changes.append(path.name)
            files[role] = actual
        except ValueError as exc:
            errors.append(f"{module}: {exc}")
    if errors:
        raise NotImplementedError(f"Unsupported SGLang interface in {tree.python}:\n" + "\n".join(errors))
    if changes:
        warnings.warn("Using installed SGLang interfaces for changed files: " + ", ".join(changes),
                      RuntimeWarning)
    return files


def load_native(native):
    """Verify the class and forward owner in the actual installation."""
    bootstrap()
    package = importlib.import_module("sglang")
    version = str(getattr(package, "__version__", "unknown"))
    python = Path(package.__file__).resolve().parent.parent
    files = _check_files(SourceTree(python), native)
    actual = files["source"]
    module, name = actual["module"], actual["class_name"]
    expected = (python / _relative(module)).resolve()
    imported = importlib.import_module(module)
    cls = getattr(imported, name, None)
    binding = actual
    if "variants" in actual:
        binding = actual["variants"]["cuda" if imported._is_cuda else "platform"]
        if cls is not getattr(imported, binding["class_name"], None):
            raise NotImplementedError(f"unexpected platform class for {module}.{name}")
    if (Path(imported.__file__).resolve() != expected or not inspect.isclass(cls)
            or cls.__module__ != module or cls.__name__ != binding["class_name"]):
        raise NotImplementedError(f"expected {module}.{name} defined in {expected}")
    forward = inspect.unwrap(cls.forward)
    owner = binding.get("forward_class", name)
    owner_module = binding.get("forward_module", module)
    if (forward.__qualname__ != owner + ".forward" or forward.__module__ != owner_module
            or Path(inspect.getfile(forward)).resolve() != (python / _relative(owner_module)).resolve()):
        raise NotImplementedError(f"unexpected forward implementation for {module}.{name}")
    evidence = dict(actual, sglang_version=version, file=str(expected),
                    actual_class=cls.__name__, forward=owner_module + "." + forward.__qualname__,
                    actual_forward_line=binding["forward_line"])
    if "backend_source" in files:
        evidence["backend_source"] = files["backend_source"]
    if "parent_source" in files:
        evidence["parent_source"] = files["parent_source"]
    return cls, evidence


def check_sheet(path):
    """Inspect installed sources without importing SGLang, Torch, or device plugins."""
    import json

    tree = installed_tree()
    if tree is None:
        raise SystemExit(f"No sglang package for {sys.executable}. Check PYTHON or SGLANG_ROOT.")
    print(f"Python {sys.executable} ({sys.version.split()[0]})\nSGLang {tree.python / 'sglang'}")
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if cfg.get("dsa_choices"):
        from module_models.glm_dsa import dsa_choices
        try:
            for key, choices in dsa_choices(tree).items():
                print(key, ", ".join(choices))
        except (ValueError, SyntaxError) as exc:
            print(f"Cannot read DSA choices: {exc}")
    seen = set()
    failed = False
    for case in cfg["cases"]:
        native = case.get("native") or {}
        if not native.get("source"):
            continue
        key = (native["module"], native["class_name"],
               tuple((native.get(role) or {}).get("sha256")
                     for role in ("source", "parent_source", "backend_source")),
               tuple(native.get("params", {}).get("architectures", [])))
        if key in seen:
            continue
        seen.add(key)
        print(f"{case['id']} generated from {native['source'].get('revision')}")
        try:
            for record in _check_files(tree, native).values():
                print(f"{record['match']} {record['file']} {record['sha256']}")
        except NotImplementedError as exc:
            print(exc)
            failed = True
    return int(failed or not seen)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 module_source.py WORKSHEET.json")
    try:
        sys.exit(check_sheet(sys.argv[1]))
    except (NotImplementedError, OSError, ValueError) as exc:
        sys.exit(str(exc))
