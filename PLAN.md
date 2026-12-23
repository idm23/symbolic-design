# Plan

symbolic-design is a CAD kernel built on exact symbolic algebra. The aim is a
modeler that can stand next to the well-known parametric CAD programs, with
two things they cannot offer: every decision the kernel makes is exact, and
every design is a function of its parameters that can be differentiated,
checked and reasoned about, not a cached shape that has to be rebuilt.

This file is the roadmap. It is revised as the work teaches us things, and
open questions stay open until the work reaches them.

## The principle

**Every decision is an exact computation in arithmetic where "is this zero?"
always has a correct answer.**

Conventional kernels fail because they decide topology (does this curve cross
that edge, is this point on that face) from floating-point geometry, and the
decisions disagree with each other. Here:

- Coefficients live where equality is decidable: the rationals, rational
  functions of the design parameters, algebraic extensions where they are
  intrinsic, and constants such as pi treated as indeterminates (sound, since
  pi is transcendental).
- Decisions go through canonical polynomial forms. A simplifier's opinion
  that something is zero is never a decision.
- A float is accepted only at the user boundary, where it is read as the
  decimal it prints as, and in compiled numerical kernels. It never reaches a
  decision.
- When a question cannot be decided from what is known (a sign that depends on
  a parameter whose range does not fix it), the answer says so. It is never
  guessed.

## The design: one denotation, many checked views

- **Denotation.** A solid means one set of points: a semi-algebraic set,
  written as polynomial sign conditions combined with and, or and not. The
  class is closed under rigid motion, booleans and Minkowski sums with balls,
  and it contains every quadric, the torus, polyhedra and (piecewise) rational
  splines.
- **Views.** A solid is used through views: point membership, ray intervals,
  mass properties, support functions, and eventually its boundary. Views are
  computed from named constructions, where the closed forms are, and **every
  view is tested against the denotation**, never against a formula copied from
  a textbook.
- **Parameters with validity.** A design is symbolic in its parameters, and
  every construction carries the conditions under which it means what it says
  (a radius is positive, a hole stays inside its plate). Substituting values
  checks them; a violated condition is a result, not a broken model.
- **Booleans as a tree.** Union, intersection and difference stay symbolic.
  Queries are answered from the tree; a boundary is only built where it is
  needed, and its topology is decided exactly, not rediscovered from
  floating-point intersections.

## Stages

Each stage is a sequence of small PRs, each reviewed before the next begins.
Only the first stages are planned in detail.

### 1. Foundation

- **SymPy as the algebra.** Expressions are SymPy expressions, used
  directly. This layer adds only what SymPy leaves out: a float boundary
  (a float is read as the decimal it prints as) and exact decisions (whether
  an expression is zero, later its sign),
  since SymPy's `==` compares how expressions are written and `simplify` is a
  heuristic. Side relations such as `c^2 + s^2 = 1` follow. When SymPy
  strains, alternatives are discussed then.
- **Conditions.** Parameter domains and validity conditions as a first-class
  value, with exact checking at given values and an "undecided" answer when
  the conditions do not fix a sign.
- **Rigid transforms.** Exact, composable, symbolic in their parameters.

### 2. Denotation

- **Formulas.** Polynomial sign atoms under and, or and not.
- **Exact membership** at rational points, and at symbolic points where the
  conditions decide it.
- **Transforming a formula** by substitution, tested against composition.

### 3. Solids, denotation only

- **Primitives:** half-space, ball, box, cylinder, cone, ellipsoid, torus,
  capsule.
- **Tree nodes:** placement by a transform, rounding (Minkowski sum with a
  ball), union, intersection, difference.
- **One closed union type** for solids, so every operation over the tree
  is checked to handle every case.

### 4. Views

Each view is its own PR, tested against the denotation:

- **Mass properties:** volume, centroid and inertia, symbolic in the
  parameters. A boolean whose closed form is not known answers "not
  available", never a wrong value.
- **Ray intervals:** exact entry and exit for each primitive, combined through
  the tree, which also gives point classification for any tree.
- **Support functions** for convex solids.
- **Compilation:** numeric kernels for the views, with derivatives in every
  parameter, checked against the exact values.

### 5. Modeling (outlined, not yet planned)

- **Sketches:** 2D curves with geometric and dimensional constraints, solved
  exactly where possible; the solution set of a sketch is itself a polynomial
  system.
- **Features:** extrude, revolve, sweep, loft, fillet, chamfer, shell, draft,
  pattern, mirror. Each feature knows the topology of its result and the
  exact conditions under which that topology holds, and names its own faces
  and edges, which addresses the topological naming problem.
- **History:** a design is the feature list; changing a parameter
  re-evaluates it, and a failure names the condition that broke.

### 6. Boundary (outlined)

- **Boundary representation** where it is needed, with topology decided
  exactly from feature templates and the denotation.
- **Tessellation** to a stated tolerance, for display and mesh export.

### 7. Assemblies (outlined)

- **Mates** between named features (coincident, concentric, parallel, at a
  distance), with the remaining freedom computed exactly.
- **Closed loops** and every assembly configuration of a mechanism.

### 8. Interchange and interaction (outlined)

- **Import and export:** STL and other mesh formats, STEP.
- **Drawings and sections.**
- **An interactive modeler** on top of the kernel.

## Quality bar

- ruff (the full rule set) and pyright clean, no `Any`, no ignores.
- Frozen dataclasses and closed union types; result types for expected
  failures, exceptions only for programmer error.
- No file over 600 lines; a docstring on every public function.
- Every claim in a docstring is tested. Exact results are tested exactly.
- Randomized tests are seeded and reproducible.
- Each PR description states what it proves, what it only samples, and what
  it defers.

## Open questions

Decided when the work reaches them, not before:

- How directions are stored: normalized (bringing in square roots) or as
  unnormalized rational vectors.
- Default conventions for primitives: placement, axes, full sizes or
  half-extents.
- Whether to add a property-based testing library.
- Units, and how a design states them.
- What replaces SymPy, if it begins to strain.
- How a solid tells its spatial coordinates from its design parameters:
  symbols of different kinds, or each solid naming its own coordinates.
