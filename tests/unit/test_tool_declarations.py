"""Contract tests that run over every tool at once.

A tool the model cannot call correctly is worse than a missing tool, and the
failure is silent: ADK builds the declaration from the signature and docstring,
so a missing type hint or an undocumented argument degrades the model's calls
without raising anything. These checks make that a test failure instead.
"""

from __future__ import annotations

import ast
import enum
import inspect
import textwrap
import typing

import pytest
from google.adk.tools import FunctionTool, ToolContext

from app.tools import ALL_TOOLS
from app.tools.guardrails import _COERCED_ENUMS

TOOL_IDS = [tool.__name__ for tool in ALL_TOOLS]


@pytest.fixture(params=ALL_TOOLS, ids=TOOL_IDS)
def tool(request: pytest.FixtureRequest):
    return request.param


def _enum_coercions(tool) -> list[tuple[str, str]]:
    """Find every ``SomeEnum(param)`` in a tool's body.

    A parameter the model supplies as a bare string but the code turns into an
    enum is a hidden closed vocabulary. The model cannot see the enum, so unless
    the docstring spells the values out it guesses -- and it guesses badly. This
    walks the source rather than trusting a hand-kept list, so a new enum-valued
    parameter cannot be added without the docstring check below noticing.

    Args:
        tool: The decorated tool function.

    Returns:
        ``(enum_class_name, parameter_name)`` pairs.
    """
    unwrapped = inspect.unwrap(tool)
    source = textwrap.dedent(inspect.getsource(unwrapped))
    module_globals = unwrapped.__globals__
    parameters = set(inspect.signature(tool).parameters)
    found = []
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and len(node.args) == 1
        ):
            argument = node.args[0]
            called = module_globals.get(node.func.id)
            if (
                isinstance(argument, ast.Name)
                and argument.id in parameters
                and isinstance(called, type)
                and issubclass(called, enum.Enum)
            ):
                found.append((node.func.id, argument.id))
    return found


def test_enum_valued_arguments_spell_out_their_values(tool) -> None:
    """A closed vocabulary the model cannot see is a vocabulary it will guess at."""
    doc = inspect.getdoc(tool) or ""
    for enum_name, parameter in _enum_coercions(tool):
        enum_type = _COERCED_ENUMS.get(enum_name)
        assert enum_type is not None, (
            f"{tool.__name__} coerces {parameter} to {enum_name}, which is not "
            "registered in app.tools.guardrails._COERCED_ENUMS, so a bad value "
            "gets an error message that does not say what the good values are"
        )
        for member in enum_type:
            assert f'"{member.value}"' in doc, (
                f"{tool.__name__} docstring does not list "
                f'"{member.value}" as a valid {parameter}'
            )


def test_declaration_builds(tool) -> None:
    declaration = FunctionTool(tool)._get_declaration()
    assert declaration is not None
    assert declaration.name == tool.__name__


def test_tool_context_is_never_exposed_to_the_model(tool) -> None:
    declaration = FunctionTool(tool)._get_declaration()
    schema = declaration.parameters_json_schema or {}
    assert "tool_context" not in (schema.get("properties") or {})
    assert "tool_context" not in (declaration.description or "")


def test_every_argument_is_documented(tool) -> None:
    """The docstring is the only description the model gets for an argument."""
    declaration = FunctionTool(tool)._get_declaration()
    schema = declaration.parameters_json_schema or {}
    description = declaration.description or ""
    for name in schema.get("properties") or {}:
        assert f"{name}:" in description, f"{tool.__name__} does not document {name}"


def test_no_argument_has_a_default(tool) -> None:
    """ADK cannot express defaults in a function declaration, so a default means
    the model is asked for a value the code then silently ignores."""
    signature = inspect.signature(tool)
    for name, parameter in signature.parameters.items():
        assert parameter.default is inspect.Parameter.empty, (
            f"{tool.__name__}.{name} has a default value"
        )


def test_every_argument_is_annotated(tool) -> None:
    hints = typing.get_type_hints(tool)
    signature = inspect.signature(tool)
    for name in signature.parameters:
        assert name in hints, f"{tool.__name__}.{name} has no type hint"


def test_every_tool_takes_a_tool_context_and_returns_a_dict(tool) -> None:
    hints = typing.get_type_hints(tool)
    assert hints.get("tool_context") is ToolContext
    assert typing.get_origin(hints["return"]) is dict


def test_docstring_has_args_and_returns_sections(tool) -> None:
    doc = inspect.getdoc(tool) or ""
    assert "Args:" in doc
    assert "Returns:" in doc
