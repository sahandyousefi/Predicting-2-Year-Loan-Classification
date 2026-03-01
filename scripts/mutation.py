"""Mutation testing of the modules whose errors would be hard to notice.

``python scripts/mutation.py`` changes one operator, constant or mapping entry
at a time in the metric, capital and reason code modules and runs the unit
tests of that module against each change. A mutant that no test fails on has
survived: either a test is missing, or the change has no effect on results. The
second kind is listed with a reason in ``scripts/mutation_reviewed.yaml``. The
script exits with status 1 when a survivor is not listed there, or when a listed
mutant no longer exists or no longer survives.

Only the unit tests of a module are used. Property-based tests draw new inputs
in every run, so the status of a mutant could change between runs.

Each mutant runs in a forked child of a process that has already imported the
third-party libraries, which takes a fraction of a second instead of the
seconds a new interpreter needs. Forking limits the script to Linux and macOS.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import importlib.abc
import importlib.util
import multiprocessing
import os
import sys
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import CodeType

import yaml

ROOT = Path(__file__).resolve().parents[1]
REVIEWED = ROOT / "scripts" / "mutation_reviewed.yaml"
TARGETS: dict[str, tuple[str, ...]] = {
    "credit_risk.evaluation.metrics": ("tests/test_metrics.py",),
    "credit_risk.portfolio.capital": ("tests/test_capital.py",),
    "credit_risk.explain.reason_codes": ("tests/test_reason_codes.py",),
}
PRELOAD = ("numpy", "pandas", "scipy.stats", "sklearn.linear_model", "pytest")

# The boundary and the opposite of each ordering, so that a test must cover
# both sides of a cut-off and the cut-off itself.
COMPARISONS: dict[type[ast.cmpop], tuple[type[ast.cmpop], ...]] = {
    ast.Lt: (ast.LtE, ast.GtE),
    ast.LtE: (ast.Lt, ast.Gt),
    ast.Gt: (ast.GtE, ast.LtE),
    ast.GtE: (ast.Gt, ast.Lt),
    ast.Eq: (ast.NotEq,),
    ast.NotEq: (ast.Eq,),
    ast.In: (ast.NotIn,),
    ast.NotIn: (ast.In,),
}
OPERATORS: dict[type[ast.operator], type[ast.operator]] = {
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
    ast.Mult: ast.Div,
    ast.Div: ast.Mult,
    ast.FloorDiv: ast.Div,
    ast.Pow: ast.Mult,
}
FUNCTIONS = {"max": "min", "min": "max", "any": "all", "all": "any"}


@dataclass(frozen=True)
class Mutant:
    """One changed version of a module.

    ``key`` names the enclosing function and the change, and does not contain a
    line number, so reviewed mutants survive unrelated edits of the file.
    """

    key: str
    line: int
    code: CodeType


@dataclass(frozen=True)
class _Edit:
    """Replacement of a field or list item, and the text that describes it."""

    owner: ast.AST | list
    slot: str | int
    new: object
    describe: Callable[[], str]

    def swap(self, value: object) -> object:
        """Put ``value`` in place and return the previous one."""
        if isinstance(self.owner, list):
            assert isinstance(self.slot, int)
            old, self.owner[self.slot] = self.owner[self.slot], value
            return old
        old = getattr(self.owner, str(self.slot))
        setattr(self.owner, str(self.slot), value)
        return old


def _changed_constant(value: object) -> object | None:
    """Return the changed value of a constant, or None if it is left alone."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return value * 1.1 if value else 1.0
    return None


def _dict_edits(node: ast.Dict) -> Iterator[_Edit]:
    """Give each entry the value of the next entry that has another value."""
    texts = [ast.unparse(v) for v in node.values]
    for i, (key, value) in enumerate(zip(node.keys, node.values)):
        following = [*range(i + 1, len(texts)), *range(i)]
        other = next((j for j in following if texts[j] != texts[i]), None)
        if key is None or other is None or not isinstance(value, ast.Constant):
            continue
        yield _Edit(node.values, i, node.values[other], partial(_entry, node, i))


def _entry(node: ast.Dict, i: int) -> str:
    key = node.keys[i]
    assert key is not None
    return f"{ast.unparse(key)}: {ast.unparse(node.values[i])}"


def _in_context(node: ast.Constant, parent: ast.AST) -> str:
    """Return the expression around a constant, or ``name=value`` of a default."""
    if not isinstance(parent, ast.arguments):
        return ast.unparse(parent)
    positional = [*parent.posonlyargs, *parent.args]
    with_default = positional[len(positional) - len(parent.defaults) :]
    pairs = [*zip(with_default, parent.defaults)]
    pairs += [(a, d) for a, d in zip(parent.kwonlyargs, parent.kw_defaults) if d]
    name = next(arg.arg for arg, default in pairs if default is node)
    return f"{name}={ast.unparse(node)}"


def _edits(node: ast.AST, parent: ast.AST) -> Iterator[_Edit]:
    def text() -> str:
        return ast.unparse(node)

    if isinstance(node, ast.Compare):
        for i, op in enumerate(node.ops):
            for new in COMPARISONS.get(type(op), ()):
                yield _Edit(node.ops, i, new(), text)
    elif isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        yield _Edit(node, "op", OPERATORS[type(node.op)](), text)
    elif isinstance(node, ast.BoolOp):
        flipped = ast.Or() if isinstance(node.op, ast.And) else ast.And()
        yield _Edit(node, "op", flipped, text)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        yield _Edit(node, "op", ast.UAdd(), text)
    elif isinstance(node, ast.Attribute) and node.attr in FUNCTIONS:
        yield _Edit(node, "attr", FUNCTIONS[node.attr], text)
    elif isinstance(node, ast.Constant):
        value = _changed_constant(node.value)
        if value is not None:
            yield _Edit(node, "value", value, partial(_in_context, node, parent))
    elif isinstance(node, ast.Dict):
        yield from _dict_edits(node)


def _walk(
    node: ast.AST, parent: ast.AST, scope: tuple[str, ...]
) -> Iterator[tuple[ast.AST, ast.AST, str]]:
    """Yield nodes with their parent and enclosing name.

    Annotations and decorators are left out, since they compute nothing.
    """
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        scope = (*scope, node.name)
    yield node, parent, ".".join(scope) or "module"
    for field, value in ast.iter_fields(node):
        if field in ("annotation", "returns", "decorator_list"):
            continue
        for child in value if isinstance(value, list) else [value]:
            if isinstance(child, ast.AST):
                yield from _walk(child, node, scope)


def mutants(source: str, filename: str = "<mutant>") -> list[Mutant]:
    """Return every mutant of a module, in the order of the source."""
    tree = ast.parse(source, filename)
    found: list[Mutant] = []
    seen: dict[str, int] = {}
    for node, parent, scope in list(_walk(tree, tree, ())):
        line = getattr(node, "lineno", 0)
        for edit in list(_edits(node, parent)):
            before = edit.describe()
            old = edit.swap(edit.new)
            after = edit.describe()
            code = compile(ast.fix_missing_locations(tree), filename, "exec")
            edit.swap(old)
            key = f"{scope}: {before} -> {after}"
            seen[key] = seen.get(key, 0) + 1
            if seen[key] > 1:
                key = f"{key} (#{seen[key]})"
            found.append(Mutant(" ".join(key.split()), line, code))
    return found


class _Replacement(importlib.abc.MetaPathFinder, importlib.abc.InspectLoader):
    """Import one module from given code and all others as usual."""

    def __init__(self, name: str, code: CodeType, origin: str) -> None:
        self.name, self.code, self.origin = name, code, origin

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.name:
            return None
        return importlib.util.spec_from_loader(fullname, self, origin=self.origin)

    def get_source(self, fullname: str) -> None:
        return None

    def get_code(self, fullname: str) -> CodeType:
        return self.code


def _run_tests(module: str, code: CodeType, origin: str, tests: Sequence[str]) -> None:
    """Run the tests with the module replaced; the exit code is that of pytest."""
    import pytest

    with open(os.devnull, "w") as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
    sys.meta_path.insert(0, _Replacement(module, code, origin))
    args = ["-x", "-q", "-p", "no:cacheprovider", "--rootdir", str(ROOT)]
    os._exit(int(pytest.main([*args, *(str(ROOT / t) for t in tests)])))


def survives(
    module: str, code: CodeType, origin: str, tests: Sequence[str], timeout: float = 120
) -> bool:
    """Whether all tests pass on the changed module.

    A run that does not end within ``timeout`` seconds counts as a failure,
    since a change can turn a loop into an endless one.
    """
    context = multiprocessing.get_context("fork")
    process = context.Process(target=_run_tests, args=(module, code, origin, tests))
    process.start()
    process.join(timeout)
    if process.is_alive():
        process.kill()
        process.join()
        return False
    return process.exitcode == 0


@dataclass(frozen=True)
class Result:
    """Outcome of one module: the mutants and those that survived."""

    module: str
    mutants: list[Mutant]
    survivors: list[Mutant]


def run(module: str, tests: Sequence[str], workers: int = 2) -> Result:
    """Test every mutant of one module."""
    spec = importlib.util.find_spec(module)
    if spec is None or spec.origin is None:
        raise ValueError(f"cannot find {module}")
    source = Path(spec.origin).read_text()
    original = compile(source, spec.origin, "exec")
    if not survives(module, original, spec.origin, tests):
        raise RuntimeError(f"the tests of {module} fail without any change")
    found = mutants(source, spec.origin)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        alive = list(
            pool.map(lambda m: survives(module, m.code, spec.origin, tests), found)
        )
    return Result(module, found, [m for m, a in zip(found, alive) if a])


def read_reviewed(path: Path = REVIEWED) -> dict[str, dict[str, str]]:
    """Return the reviewed survivors by module, each with its reason."""
    return yaml.safe_load(path.read_text()) if path.exists() else {}


def problems(result: Result, reviewed: dict[str, str]) -> list[str]:
    """Compare the survivors of a module with the reviewed ones."""
    survivors = {m.key: m for m in result.survivors}
    out = [
        f"line {m.line}: survived: {key}"
        for key, m in survivors.items()
        if key not in reviewed
    ]
    out += [
        f"reviewed mutant is killed or gone, remove it: {key}"
        for key in reviewed
        if key not in survivors
    ]
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """Run the script and return its exit status."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("modules", nargs="*", help="modules to test; all if absent")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args(argv)
    unknown = sorted(set(args.modules) - set(TARGETS))
    if unknown:
        parser.error(f"not a target: {', '.join(unknown)}")
    for name in PRELOAD:
        importlib.import_module(name)

    reviewed = read_reviewed()
    failed = False
    for module in args.modules or TARGETS:
        result = run(module, TARGETS[module], args.workers)
        accepted = reviewed.get(module, {})
        found = problems(result, accepted)
        killed = len(result.mutants) - len(result.survivors)
        print(
            f"{module}: {killed} of {len(result.mutants)} mutants killed, "
            f"{len(result.survivors)} survived, {len(accepted)} reviewed"
        )
        for problem in found:
            print(f"  {problem}")
        failed |= bool(found)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
