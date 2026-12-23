"""Three-valued truth: a question about every value of some symbols is true, false or undecided.

``TRUE`` and ``FALSE`` are proved; ``UNDECIDED`` means the question was not
settled, either because the answer differs between values of the symbols or
because nothing yet decides it. The connectives are Kleene's: an
undecided part leaves a conjunction undecided unless another part is
``FALSE``, and a disjunction undecided unless another part is ``TRUE``. They
never prove anything that does not hold, though they can leave undecided what
is in fact settled, such as ``t < 0 or t >= 0``.
"""

from collections.abc import Iterable
from enum import Enum


class Truth(Enum):
    """Whether a statement holds for every value of its symbols, fails for every value, or neither is known."""

    FALSE = "false"
    UNDECIDED = "undecided"
    TRUE = "true"


def conjunction(truths: Iterable[Truth]) -> Truth:
    """Whether every one holds: ``FALSE`` if any is, else ``TRUE`` if all are; ``TRUE`` for none."""
    collected = list(truths)
    if Truth.FALSE in collected:
        return Truth.FALSE
    if all(truth is Truth.TRUE for truth in collected):
        return Truth.TRUE
    return Truth.UNDECIDED


def disjunction(truths: Iterable[Truth]) -> Truth:
    """Whether any one holds: ``TRUE`` if any is, else ``FALSE`` if all are; ``FALSE`` for none."""
    collected = list(truths)
    if Truth.TRUE in collected:
        return Truth.TRUE
    if all(truth is Truth.FALSE for truth in collected):
        return Truth.FALSE
    return Truth.UNDECIDED


def negation(truth: Truth) -> Truth:
    """The opposite of ``truth``; undecided stays undecided."""
    if truth is Truth.TRUE:
        return Truth.FALSE
    if truth is Truth.FALSE:
        return Truth.TRUE
    return Truth.UNDECIDED
