"""Kleene's three-valued connectives."""

from itertools import product

from symbolic_design.semialgebraic.truth import Truth, conjunction, disjunction, negation

T, F, U = Truth.TRUE, Truth.FALSE, Truth.UNDECIDED


def test_conjunction_table() -> None:
    """FALSE wins, then UNDECIDED; only all TRUE is TRUE."""
    expected = {(T, T): T, (T, U): U, (T, F): F, (U, U): U, (U, F): F, (F, F): F}
    for a, b in product(Truth, repeat=2):
        assert conjunction([a, b]) == expected.get((a, b), expected.get((b, a)))


def test_disjunction_table() -> None:
    """TRUE wins, then UNDECIDED; only all FALSE is FALSE."""
    expected = {(F, F): F, (F, U): U, (F, T): T, (U, U): U, (U, T): T, (T, T): T}
    for a, b in product(Truth, repeat=2):
        assert disjunction([a, b]) == expected.get((a, b), expected.get((b, a)))


def test_empty_connectives() -> None:
    """The empty conjunction is TRUE and the empty disjunction FALSE."""
    assert conjunction([]) is T
    assert disjunction([]) is F


def test_negation_and_de_morgan() -> None:
    """Negation swaps TRUE and FALSE, keeps UNDECIDED, and De Morgan's laws hold."""
    assert [negation(t) for t in (T, F, U)] == [F, T, U]
    for a, b in product(Truth, repeat=2):
        assert negation(conjunction([a, b])) == disjunction([negation(a), negation(b)])


def test_iterables_are_read_once() -> None:
    """A generator is a valid argument: each connective reads it exactly once."""
    assert conjunction(t for t in (T, U)) is U
    assert disjunction(t for t in (F, U)) is U
