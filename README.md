# symbolic-design

A CAD kernel built on exact symbolic algebra.

> **Status: planning.** The repository holds the package scaffold and the
> roadmap in [PLAN.md](PLAN.md). Nothing is modeled yet.

Conventional CAD kernels decide the topology of a solid from floating-point
geometry, and much of their complexity goes into keeping those decisions
consistent. symbolic-design makes every decision exactly instead: a solid is a
semi-algebraic set described symbolically in its design parameters, and every
view of it (membership, mass properties, boundary, and the rest) is derived
from that description and checked against it.

## Development

```bash
uv sync
uv run pytest
uv run ruff check .
uv run pyright
```
