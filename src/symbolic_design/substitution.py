"""Giving symbols values, or relating them to each other, by substitution.

A substitution is a mapping from symbols to values: numbers, or expressions
in other symbols. ``{groove.inner: mount - pin.radius, pin.radius: 1/2}``
says that the groove's inner radius is the mount's radius less the pin's,
and that the pin's radius is a half. Substituting follows such chains to
the end, so the groove's inner radius becomes ``mount - 1/2``.
"""

from collections.abc import Mapping
from typing import TypeVar

import sympy as sp
from sympy.logic.boolalg import Boolean

from symbolic_design.exact import Value, as_expression

#: What a substitution can be made in: an expression, a condition such as whether a point is in a region, or a
#: matrix such as a frame.
Target = TypeVar("Target", sp.Expr, Boolean, sp.ImmutableMatrix)
#: The kind of symbol a substitution replaces, so a mapping of any kind of symbol, a ``Dummy`` among them, is accepted.
Replaced = TypeVar("Replaced", bound=sp.Symbol)


def substitute(target: Target, substitution: Mapping[Replaced, Value]) -> Target:
    """``target`` with every symbol in ``substitution`` replaced, following chains of relations to the end.

    Raises
    ------
    ValueError
        When the relations form a cycle, so that a symbol is defined in terms
        of itself, or a symbol known to be positive is given a value that is
        not: zero or a negative number, or an expression that is never
        positive.
    """
    resolved = _resolved(substitution)
    match target:
        case sp.Expr():
            return _replaced(target, resolved)
        case Boolean():
            settled = target.xreplace(resolved)
            assert isinstance(settled, Boolean), "symbols replaced in a condition leave a condition"
            return settled
        case sp.ImmutableMatrix():
            return target.applyfunc(lambda entry: _replaced(entry, resolved))


def _resolved(substitution: Mapping[Replaced, Value]) -> dict[sp.Symbol, sp.Expr]:
    """``substitution`` with every value exact, checked, and free of the symbols it replaces."""
    exact: dict[sp.Symbol, sp.Expr] = {symbol: as_expression(value) for symbol, value in substitution.items()}
    resolved: dict[sp.Symbol, sp.Expr] = {symbol: _followed(symbol, exact, ()) for symbol in exact}
    for symbol, value in resolved.items():
        if symbol.is_positive and value.is_positive is False:
            raise ValueError(f"{symbol} is positive, so it cannot be {value}")
    return resolved


def _followed(symbol: sp.Symbol, exact: dict[sp.Symbol, sp.Expr], path: tuple[sp.Symbol, ...]) -> sp.Expr:
    """The value of ``symbol`` with the chains in ``exact`` followed to the end; ``path`` is the chain so far."""
    if symbol in path:
        cycle = " -> ".join(str(step) for step in (*path[path.index(symbol) :], symbol))
        raise ValueError(f"these relations form a cycle: {cycle}")
    value = exact[symbol]
    inner = {
        free: _followed(free, exact, (*path, symbol))
        for free in value.free_symbols
        if isinstance(free, sp.Symbol) and free in exact
    }
    return _replaced(value, inner)


def _replaced(expression: sp.Expr, values: Mapping[sp.Symbol, sp.Expr]) -> sp.Expr:
    """``expression`` with ``values`` put in place of their symbols, all at once."""
    replaced = expression.xreplace(dict(values))
    assert isinstance(replaced, sp.Expr), "symbols replaced in an expression leave an expression"
    return replaced
