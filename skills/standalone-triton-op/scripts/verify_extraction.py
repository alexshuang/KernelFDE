"""Verify preserved Python definitions and write an original-to-extracted diff.

This checks signatures, decorators and definition bodies. It reports added and
removed definitions, while call-graph completeness and module-level executable
statements remain review responsibilities. Exit 0 means these checks passed,
1 means a disallowed change, and 2 means a configuration edit needs review.
No operator module is imported or executed.
"""

from __future__ import annotations

import argparse
import ast
import copy
import difflib
import json
import symtable
from pathlib import Path

import profile_workspace as workspace


def fingerprint(node):
    return ast.dump(node, include_attributes=False)


def definitions(tree):
    result = {}

    def collect(body, prefix=""):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = prefix + node.name
                if name in result:
                    raise ValueError(f"Ambiguous repeated definition: {name}")
                result[name] = node
                collect(node.body, name + ".")
            else:
                collect(list(ast.iter_child_nodes(node)), prefix)

    collect(tree.body)
    return result


def definition_text(text, node):
    # Whole lines preserve original CRLF and avoid slicing Unicode with AST's
    # byte-based column offsets. The definition excludes decorator lines.
    return "".join(text.splitlines(keepends=True)[node.lineno - 1:node.end_lineno])


def decorator_name(node):
    return ast.unparse(node.func if isinstance(node, ast.Call) else node)


def signature(node):
    if isinstance(node, ast.ClassDef):
        return fingerprint(ast.Tuple(elts=[*node.bases, *node.keywords], ctx=ast.Load()))
    return (fingerprint(node.args), fingerprint(node.returns) if node.returns else None,
            node.type_comment, tuple(fingerprint(t) for t in getattr(node, "type_params", [])))


class RemoveImports(ast.NodeTransformer):
    def visit_Import(self, node):
        return None

    def visit_ImportFrom(self, node):
        return None


class UnresolvedKey(Exception):
    pass


def resolve_key(node, constants, active=()):
    """Resolve literal key sequences without evaluating Python expressions."""
    if isinstance(node, (ast.List, ast.Tuple)):
        if any(not isinstance(item, ast.Constant) for item in node.elts):
            raise UnresolvedKey("Key sequence contains a nonliteral item")
        if any(not isinstance(item.value, str) for item in node.elts):
            raise ValueError("Autotune keys must be strings")
        values = [item.value for item in node.elts]
        return tuple(values) if isinstance(node, ast.Tuple) else values
    if isinstance(node, ast.Name):
        if node.id in active or constants.get(node.id) is None:
            raise UnresolvedKey(f"Unresolved key constant {node.id}")
        return resolve_key(constants[node.id], constants, (*active, node.id))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = resolve_key(node.left, constants, active)
        right = resolve_key(node.right, constants, active)
        if type(left) is not type(right):
            raise ValueError("Autotune key concatenation mixes list and tuple")
        return left + right
    raise UnresolvedKey(f"Unsupported key expression: {ast.unparse(node)}")


def check_autotune_keys(before, after, constants, name, errors, review):
    parameters = {arg.arg for arg in (*before.args.posonlyargs, *before.args.args, *before.args.kwonlyargs)}
    for decorator in after.decorator_list:
        if not isinstance(decorator, ast.Call) or decorator_name(decorator) != "triton.autotune":
            continue
        key = next((kw.value for kw in decorator.keywords if kw.arg == "key"), None)
        if key is None and len(decorator.args) >= 2:
            key = decorator.args[1]
        if key is None:
            if any(kw.arg is None for kw in decorator.keywords):
                review.append({"definition": name, "reason": "Autotune key may come from unresolved **kwargs"})
            else:
                errors.append(f"Missing autotune key: {name}")
            continue
        try:
            keys = resolve_key(key, constants)
        except UnresolvedKey as error:
            review.append({"definition": name, "reason": str(error)})
            continue
        except ValueError as error:
            errors.append(f"Invalid autotune key for {name}: {error}")
            continue
        if len(set(keys)) != len(keys):
            errors.append(f"Duplicate autotune key in {name}: {keys}")
        invalid = sorted(set(keys) - parameters)
        if invalid:
            errors.append(f"Autotune key uses parameters absent from original {name}: {invalid}")
        strides = [key for key in keys if "stride" in key.lower()]
        if strides:
            errors.append(f"Stride parameters are excluded from autotune key in {name}: {strides}")


def check_removed_helpers(source_definitions, new_definitions, extracted, errors):
    removed = {name for name in source_definitions if "." not in name} - set(new_definitions)

    def visit(table, path="module"):
        for symbol in table.get_symbols():
            if symbol.is_global() and symbol.is_referenced() and symbol.get_name() in removed:
                errors.append(f"Missing original helper {symbol.get_name()} referenced by {path}")
        for child in table.get_children():
            visit(child, child.get_name() if path == "module" else path + "." + child.get_name())

    visit(symtable.symtable(extracted, "<extracted>", "exec"))


def normalized_configuration(original, extracted, tuned):
    """Remove only old launch keywords and their now-dead geometry assignments.

    Deleted calls in local assignments cannot be proved side-effect-free and
    are explicitly returned for human review, even if the remaining AST matches.
    """
    node = copy.deepcopy(original)
    geometry = set()
    deleted_calls = []
    target_calls = {fingerprint(n.func): n for n in ast.walk(extracted)
                    if isinstance(n, ast.Call) and isinstance(n.func, ast.Subscript)}
    originally_loaded = {n.id for n in ast.walk(node)
                         if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    for call in ast.walk(node):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Subscript):
            target = target_calls.get(fingerprint(call.func))
            if target is None:
                continue
            target_keywords = {k.arg for k in target.keywords}
            removed = [k for k in call.keywords if k.arg in tuned and k.arg not in target_keywords]
            for keyword in removed:
                geometry.update(n.id for n in ast.walk(keyword.value) if isinstance(n, ast.Name))
            call.keywords = [k for k in call.keywords if k not in removed]

    class Prune(ast.NodeTransformer):
        def visit_Assign(self, statement):
            names = {n.id for target in statement.targets for n in ast.walk(target)
                     if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
            if names and names <= geometry:
                if any(isinstance(n, (ast.Call, ast.Await, ast.Yield)) for n in ast.walk(statement.value)):
                    deleted_calls.append(ast.unparse(statement))
                return None
            return statement

        def visit_If(self, statement):
            statement = self.generic_visit(statement)
            if not statement.body and not statement.orelse:
                if any(isinstance(n, ast.Call) for n in ast.walk(statement.test)):
                    deleted_calls.append(ast.unparse(statement.test))
                return None
            if not statement.body:
                statement.body = [ast.Pass()]
            return statement

    for _ in range(len(list(ast.walk(node)))):
        previous = fingerprint(node)
        node = Prune().visit(node)
        loaded = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        # Temporary metadata such as is_fp8/bucket can become dead after the
        # launch-geometry branch is removed. Nothing still read is deleted.
        for statement in ast.walk(node):
            if isinstance(statement, ast.Assign):
                names = {n.id for target in statement.targets for n in ast.walk(target)
                         if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
                if names and names <= originally_loaded and not names & loaded:
                    geometry.update(names)
        if fingerprint(node) == previous:
            break
    return fingerprint(ast.Module(body=node.body, type_ignores=[])) == \
        fingerprint(ast.Module(body=extracted.body, type_ignores=[])), sorted(set(deleted_calls))


def verify(source, extracted, entries=(), wrappers=(), import_only=(), tuned=()):
    old_tree, new_tree = ast.parse(source), ast.parse(extracted)
    old, new = definitions(old_tree), definitions(new_tree)
    errors, review, checked = [], [], []
    data = extracted.encode("utf-8")
    if workspace.normalize_config_loader(data) != data:
        errors.append(f"Use {workspace.CONFIG_DIRECTORY}/ for the extracted inference configuration loader")
    constants = {}
    for node in new_tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    constants[target.id] = None if target.id in constants else node.value
    check_removed_helpers(old, new, extracted, errors)
    for name in sorted(new.keys() - old.keys()):
        if any(decorator_name(d) == "triton.autotune" for d in new[name].decorator_list):
            errors.append(f"Autotuned definition has no original signature to verify: {name}")
    for name in set(entries) | set(wrappers) | set(import_only):
        if name not in old or name not in new:
            errors.append(f"Requested definition missing from source or extraction: {name}")
    for name in sorted(old.keys() & new.keys()):
        before, after = old[name], new[name]
        if type(before) is not type(after) or signature(before) != signature(after):
            errors.append(f"Signature changed: {name}")
            continue
        old_decorators = [fingerprint(d) for d in before.decorator_list]
        new_decorators = [fingerprint(d) for d in after.decorator_list
                          if decorator_name(d) != "triton.autotune"]
        had_autotune = any(decorator_name(d) == "triton.autotune" for d in before.decorator_list)
        if had_autotune:
            new_decorators = [fingerprint(d) for d in after.decorator_list]
        if old_decorators != new_decorators:
            errors.append(f"Original decorators changed: {name}")
        added_autotune = not had_autotune and any(
            decorator_name(d) == "triton.autotune" for d in after.decorator_list)
        if added_autotune and not any(decorator_name(d) == "triton.jit" for d in before.decorator_list):
            errors.append(f"Autotune added to a definition without triton.jit: {name}")
        if isinstance(before, (ast.FunctionDef, ast.AsyncFunctionDef)):
            check_autotune_keys(before, after, constants, name, errors, review)
        old_body = ast.Module(body=before.body, type_ignores=[])
        new_body = ast.Module(body=after.body, type_ignores=[])
        mode = "unchanged"
        if fingerprint(old_body) != fingerprint(new_body):
            if name in wrappers and isinstance(before, (ast.FunctionDef, ast.AsyncFunctionDef)):
                matches, calls = normalized_configuration(before, after, set(tuned) | {"num_warps", "num_stages"})
                if not matches:
                    errors.append(f"Changes exceed geometry/launch-keyword deletion: {name}")
                elif calls:
                    review.append({"definition": name, "deleted_expressions": calls,
                                   "reason": "Review purity of deleted configuration calls"})
                mode = "configuration_deletions"
            elif name in import_only and fingerprint(RemoveImports().visit(copy.deepcopy(old_body))) == \
                    fingerprint(RemoveImports().visit(copy.deepcopy(new_body))):
                mode = "imports_only"
            else:
                errors.append(f"Body changed without an applicable allowance: {name}")
        original_text = definition_text(source, before)
        new_text = definition_text(extracted, after)
        text_equal = original_text.replace("\r\n", "\n") == new_text.replace("\r\n", "\n")
        if mode == "unchanged" and not text_equal:
            review.append({"definition": name, "reason": "AST matches but source text was reformatted or comments changed"})
        checked.append({"definition": name, "mode": mode,
                        "source_bytes_identical": original_text.encode() == new_text.encode(),
                        "source_text_identical_except_line_endings": text_equal})
    return {"status": "failed" if errors else "needs_manual_review" if review else "verified",
            "errors": errors, "manual_review": review, "checked": checked,
            "removed_definitions": sorted(old.keys() - new.keys()),
            "added_definitions": sorted(new.keys() - old.keys()),
            "review_scope": ["dynamic/imported call graph and removed/added definitions", "module-level executable statements"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--extracted", required=True, type=Path)
    parser.add_argument("--entry", action="append", default=[])
    parser.add_argument("--config-wrapper", action="append", default=[])
    parser.add_argument("--import-only", action="append", default=[])
    parser.add_argument("--tuned-param", action="append", default=[])
    parser.add_argument("--diff", required=True, type=Path)
    parser.add_argument("--diff-only", action="store_true",
                        help="write a portable unified patch for two Python scripts")
    args = parser.parse_args()
    try:
        source = args.source.read_bytes().decode("utf-8")
        extracted = args.extracted.read_bytes().decode("utf-8")
        compile(source, str(args.source), "exec", dont_inherit=True)
        compile(extracted, str(args.extracted), "exec", dont_inherit=True)
        fromfile, tofile = str(args.source), str(args.extracted)
        if args.diff_only:
            source, extracted = source.replace("\r\n", "\n"), extracted.replace("\r\n", "\n")
            fromfile, tofile = f"a/{args.source.name}", f"b/{args.extracted.name}"
        diff_lines = difflib.unified_diff(
            source.splitlines(keepends=True), extracted.splitlines(keepends=True),
            fromfile=fromfile, tofile=tofile, n=3)
        difference = "".join(line if line.endswith(("\n", "\r")) else
                             line + "\n\\ No newline at end of file\n" for line in diff_lines)
        args.diff.parent.mkdir(parents=True, exist_ok=True)
        args.diff.write_bytes(difference.encode("utf-8"))
        if args.diff_only:
            report = {"status": "diff_written", "errors": [], "manual_review": []}
        else:
            report = verify(source, extracted, args.entry, args.config_wrapper, args.import_only, args.tuned_param)
        report["diff"] = str(args.diff)
    except (OSError, ValueError, SyntaxError) as error:
        report = {"status": "failed", "errors": [str(error)], "manual_review": []}
    print(json.dumps(report, indent=2))
    raise SystemExit(1 if report["errors"] else 2 if report["manual_review"] else 0)


if __name__ == "__main__":
    main()
