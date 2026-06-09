"""
Unit tests for aggregate_answers() logic.

Tests cover:
    - any_yes: basic yes detection, all-no fallback, unclear propagation
    - all_yes: basic all-pass, no-detection, unclear propagation
    - Edge cases: empty list, single element

Run:
    python scripts/test_aggregation.py
"""

import sys
import os

# Import aggregate_answers without triggering heavy dependencies (openai, decord, etc.)
# We use importlib to selectively extract just the function
import importlib.util
import types

def _import_function_only(module_path, function_name):
    """Import a single function by parsing the module without executing top-level imports."""
    # Read source and extract function via exec in a controlled namespace
    with open(module_path, "r") as f:
        source = f.read()

    # Extract just the function definition
    import ast
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == function_name:
            func_source = ast.get_source_segment(source, node)
            namespace = {}
            exec(func_source, namespace)
            return namespace[function_name]
    raise ImportError(f"Function '{function_name}' not found in {module_path}")

_script_dir = os.path.dirname(os.path.abspath(__file__))
aggregate_answers = _import_function_only(
    os.path.join(_script_dir, "eval_physics.py"),
    "aggregate_answers"
)


def test_any_yes():
    """Test any_yes aggregation mode."""

    # Case A: s1 穿模检测 — one yes among nos
    answers = ["no", "no", "yes", "no"]
    result = aggregate_answers(answers, "any_yes")
    assert result == "yes", f"Expected 'yes', got '{result}'"

    # Case B: all no → final is no
    answers = ["no", "no", "no"]
    result = aggregate_answers(answers, "any_yes")
    assert result == "no", f"Expected 'no', got '{result}'"

    # Case C: unclear propagation — no yes, but not all no
    answers = ["no", "unclear", "no"]
    result = aggregate_answers(answers, "any_yes")
    assert result == "unclear", f"Expected 'unclear', got '{result}'"

    # Case D: yes overrides unclear
    answers = ["unclear", "yes", "no"]
    result = aggregate_answers(answers, "any_yes")
    assert result == "yes", f"Expected 'yes', got '{result}'"

    # Case E: all unclear → unclear
    answers = ["unclear", "unclear"]
    result = aggregate_answers(answers, "any_yes")
    assert result == "unclear", f"Expected 'unclear', got '{result}'"

    print("  [PASS] test_any_yes: all 5 sub-cases passed")


def test_all_yes():
    """Test all_yes aggregation mode."""

    # Case A: all yes → yes
    answers = ["yes", "yes", "yes"]
    result = aggregate_answers(answers, "all_yes")
    assert result == "yes", f"Expected 'yes', got '{result}'"

    # Case B: one no → no (early failure)
    answers = ["yes", "no", "yes"]
    result = aggregate_answers(answers, "all_yes")
    assert result == "no", f"Expected 'no', got '{result}'"

    # Case C: unclear propagation — no explicit no, but not all yes
    answers = ["yes", "unclear", "yes"]
    result = aggregate_answers(answers, "all_yes")
    assert result == "unclear", f"Expected 'unclear', got '{result}'"

    # Case D: no overrides unclear
    answers = ["yes", "unclear", "no"]
    result = aggregate_answers(answers, "all_yes")
    assert result == "no", f"Expected 'no', got '{result}'"

    # Case E: all unclear → unclear
    answers = ["unclear", "unclear"]
    result = aggregate_answers(answers, "all_yes")
    assert result == "unclear", f"Expected 'unclear', got '{result}'"

    print("  [PASS] test_all_yes: all 5 sub-cases passed")


def test_edge_cases():
    """Test edge cases."""

    # Empty list → unclear
    result = aggregate_answers([], "any_yes")
    assert result == "unclear", f"Expected 'unclear' for empty list, got '{result}'"

    result = aggregate_answers([], "all_yes")
    assert result == "unclear", f"Expected 'unclear' for empty list, got '{result}'"

    # Single element
    assert aggregate_answers(["yes"], "any_yes") == "yes"
    assert aggregate_answers(["no"], "any_yes") == "no"
    assert aggregate_answers(["unclear"], "any_yes") == "unclear"
    assert aggregate_answers(["yes"], "all_yes") == "yes"
    assert aggregate_answers(["no"], "all_yes") == "no"
    assert aggregate_answers(["unclear"], "all_yes") == "unclear"

    # Invalid mode → should raise
    try:
        aggregate_answers(["yes"], "invalid_mode")
        assert False, "Should have raised ValueError"
    except ValueError:
        pass

    print("  [PASS] test_edge_cases: all sub-cases passed")


def test_matching_logic():
    """Test that final_answer vs expected_answer matching works correctly."""

    # s1: 穿模检测 (any_yes, expected=no)
    # If any batch sees clipping → final=yes → doesn't match expected(no) → FAIL
    answers = ["no", "no", "yes", "no"]
    final = aggregate_answers(answers, "any_yes")
    assert final == "yes"
    assert (final == "no") == False  # Does NOT match expected

    # If no clipping → final=no → matches expected(no) → PASS
    answers = ["no", "no", "no", "no"]
    final = aggregate_answers(answers, "any_yes")
    assert final == "no"
    assert (final == "no") == True  # Matches expected

    # s2: 碰撞响应 (any_yes, expected=yes)
    # If any batch sees response → final=yes → matches expected(yes) → PASS
    answers = ["no", "no", "yes"]
    final = aggregate_answers(answers, "any_yes")
    assert final == "yes"
    assert (final == "yes") == True

    # unclear → does NOT match expected yes OR no
    answers = ["no", "unclear", "no"]
    final = aggregate_answers(answers, "any_yes")
    assert final == "unclear"
    assert (final == "yes") == False
    assert (final == "no") == False

    print("  [PASS] test_matching_logic: all sub-cases passed")


if __name__ == "__main__":
    print("Running aggregate_answers() unit tests...")
    print()
    test_any_yes()
    test_all_yes()
    test_edge_cases()
    test_matching_logic()
    print()
    print("=" * 40)
    print("ALL TESTS PASSED!")
    print("=" * 40)
