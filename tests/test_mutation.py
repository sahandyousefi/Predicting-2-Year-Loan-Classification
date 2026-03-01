import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("mutation", ROOT / "scripts/mutation.py")
assert _spec is not None and _spec.loader is not None
mutation = importlib.util.module_from_spec(_spec)
sys.modules["mutation"] = mutation
_spec.loader.exec_module(mutation)

SOURCE = '''
"""Docstrings and annotations are not changed."""
CODES = {"a": "x", "b": "x", "c": "y"}


def rule(p: "1 + 1", cut=0.5, strict=True) -> float:
    """Docstring with the number 3."""
    if strict and p < cut:
        return -p
    return p * 2 + max([p, 1])
'''


def keys(source):
    return [m.key for m in mutation.mutants(source)]


def test_changes_are_named_by_function_and_expression():
    assert keys(SOURCE) == [
        "module: 'a': 'x' -> 'a': 'y'",
        "module: 'b': 'x' -> 'b': 'y'",
        "module: 'c': 'y' -> 'c': 'x'",
        "rule: cut=0.5 -> cut=0.55",
        "rule: strict=True -> strict=False",
        "rule: strict and p < cut -> strict or p < cut",
        "rule: p < cut -> p <= cut",
        "rule: p < cut -> p >= cut",
        "rule: -p -> +p",
        "rule: p * 2 + max([p, 1]) -> p * 2 - max([p, 1])",
        "rule: p * 2 -> p / 2",
        "rule: p * 2 -> p * 3",
        "rule: [p, 1] -> [p, 2]",
    ]


def test_each_mutant_holds_its_own_change_only():
    values = []
    for mutant in mutation.mutants("a = 3 - 1\n"):
        namespace: dict[str, int] = {}
        exec(mutant.code, namespace)
        values.append((mutant.key, namespace["a"]))
    assert values == [
        ("module: 3 - 1 -> 3 + 1", 4),
        ("module: 3 - 1 -> 4 - 1", 3),
        ("module: 3 - 1 -> 3 - 2", 1),
    ]


def test_repeated_changes_get_a_number():
    assert keys("a = 1\na = 1\n") == [
        "module: a = 1 -> a = 2",
        "module: a = 1 -> a = 2 (#2)",
    ]


def test_methods_are_named_with_their_class():
    assert keys("class A:\n    def f(self):\n        return x.max()\n") == [
        "A.f: x.max -> x.min"
    ]


def test_new_survivors_and_stale_reviews_are_reported():
    found = mutation.mutants("a = 3 - 1\n")
    result = mutation.Result("m", found, [found[0]])
    key = found[0].key
    assert mutation.problems(result, {key: "reason"}) == []
    assert mutation.problems(result, {}) == [f"line 1: survived: {key}"]
    assert mutation.problems(result, {key: "r", "gone": "r"}) == [
        "reviewed mutant is killed or gone, remove it: gone"
    ]


def test_reviewed_mutants_exist_and_have_a_reason():
    for module, entries in mutation.read_reviewed().items():
        assert module in mutation.TARGETS
        source = Path(importlib.util.find_spec(module).origin).read_text()
        assert set(entries) <= set(keys(source))
        assert all(len(reason) > 20 for reason in entries.values())


@pytest.mark.skipif(sys.platform == "win32", reason="needs fork")
def test_a_wrong_formula_is_killed_and_the_original_passes():
    # In a new process, since forking one that already runs threads is unsafe.
    script = f"""
import importlib.util, sys
sys.path.insert(0, {str(ROOT / "scripts")!r})
import mutation
name = "credit_risk.evaluation.metrics"
origin = importlib.util.find_spec(name).origin
source = open(origin).read()
tests = mutation.TARGETS[name]
for text in (source, source.replace("tpr - fpr", "tpr + fpr")):
    code = compile(text, origin, "exec")
    print(mutation.survives(name, code, origin, tests))
"""
    run = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, cwd=ROOT
    )
    assert run.stdout.split() == ["True", "False"], run.stderr
