"""Fragment shaders that ray cast an assembly on the GPU, written out from its regions' conditions.

A shader does for each pixel what :func:`~symbolic_design.rays.cast` does for
each ray, in GLSL ES 3.00 for WebGL2. Every inequality of a part's condition
becomes, along the pixel's ray, a polynomial in the distance, whose
coefficients are written out as polynomials in the eye and the ray's
direction; the condition itself is written out as a test of a point. Roots
are found in closed form, so a part can be drawn when each of its
inequalities is of degree at most two along a ray: planes, spheres and
cylinders, and anything combined from them.

The GPU works in single precision, so pieces of a ray are passed over when
shorter than :data:`GPU_TOLERANCE`, relative to their distance, rather than
:data:`~symbolic_design.rays.TOLERANCE`.
"""

import math
from collections.abc import Mapping, Sequence
from string import Template

import sympy as sp
from sympy.logic.boolalg import Boolean, BooleanFalse, BooleanTrue

from symbolic_design.assembly import Assembly
from symbolic_design.exact import Value
from symbolic_design.rays import Coordinates, along_ray, excess, inequalities_of
from symbolic_design.substitution import Replaced, substitute
from symbolic_design.views.render import AMBIENT, BACKGROUND, FROM_ABOVE, FROM_THE_EYE

#: Pieces of a ray shorter than this, relative to their distance along it, are no piece at all, in single precision.
GPU_TOLERANCE = 1e-4
#: The highest degree, along a ray, of an inequality the shader finds the roots of.
HIGHEST_DEGREE = 2

#: The eye, a ray's direction from it, and a point, as the shader names them.
_EYE: Coordinates = (sp.Symbol("eye.x"), sp.Symbol("eye.y"), sp.Symbol("eye.z"))
_HEADING: Coordinates = (sp.Symbol("d.x"), sp.Symbol("d.y"), sp.Symbol("d.z"))
_POINT: Coordinates = (sp.Symbol("p.x"), sp.Symbol("p.y"), sp.Symbol("p.z"))

_SHADER = Template("""#version 300 es
precision highp float;

uniform vec3 eye;
uniform vec3 forward;
uniform vec3 right;
uniform vec3 upward;
uniform float spread;
uniform vec2 resolution;
out vec4 colour;

const float INF = 1e30;
const float TOLERANCE = $tolerance;
const int SIZE = $size;
const vec3 BACKGROUND = $background;

void push(float t, int source, inout float breaks[SIZE], inout int sources[SIZE], inout int count) {
    if (t > 0.0 && count < SIZE) {
        breaks[count] = t;
        sources[count] = source;
        count++;
    }
}

void linear(float b, float c, int source, inout float breaks[SIZE], inout int sources[SIZE], inout int count) {
    if (abs(b) > TOLERANCE * abs(c)) {
        push(-c / b, source, breaks, sources, count);
    }
}

void quadratic(
    float a, float b, float c, int source, inout float breaks[SIZE], inout int sources[SIZE], inout int count
) {
    if (abs(a) <= TOLERANCE * max(abs(b), abs(c))) {
        linear(b, c, source, breaks, sources, count);
        return;
    }
    float discriminant = b * b - 4.0 * a * c;
    if (discriminant < 0.0) {
        return;
    }
    float q = -0.5 * (b + (b >= 0.0 ? 1.0 : -1.0) * sqrt(discriminant));
    push(q / a, source, breaks, sources, count);
    if (q != 0.0) {
        push(c / q, source, breaks, sources, count);
    }
}

void sorted(inout float breaks[SIZE], inout int sources[SIZE], int count) {
    for (int i = 1; i < SIZE; i++) {
        if (i >= count) {
            break;
        }
        float t = breaks[i];
        int source = sources[i];
        int j = i - 1;
        while (j >= 0 && breaks[j] > t) {
            breaks[j + 1] = breaks[j];
            sources[j + 1] = sources[j];
            j--;
        }
        breaks[j + 1] = t;
        sources[j + 1] = source;
    }
}
$parts
void main() {
    vec2 offset = (gl_FragCoord.xy - 0.5 * resolution) * spread;
    vec3 d = normalize(forward + offset.x * right + offset.y * upward);
    float nearest = INF;
    vec3 normal = vec3(0.0);
    vec3 base = BACKGROUND;
$calls
    if (nearest >= INF) {
        colour = vec4(BACKGROUND, 1.0);
        return;
    }
    normal = normalize(normal);
    if (dot(normal, d) > 0.0) {
        normal = -normal;
    }
    float shade = $ambient + $from_the_eye * clamp(-dot(normal, d), 0.0, 1.0) + $from_above * clamp(normal.z, 0.0, 1.0);
    colour = vec4(min(base * shade, vec3(1.0)), 1.0);
}
""")

_PART = Template("""
bool inside$index(vec3 p) {
    return $condition;
}

vec3 gradient$index(int source, vec3 p) {
$gradients
    return vec3(0.0);
}

float meet$index(vec3 d, out vec3 normal) {
    normal = vec3(0.0);
    float breaks[SIZE];
    int sources[SIZE];
    int count = 1;
    breaks[0] = 0.0;
    sources[0] = -1;
$pushes
    sorted(breaks, sources, count);
    for (int i = 0; i < SIZE; i++) {
        if (i >= count) {
            break;
        }
        float start = breaks[i];
        float end = i + 1 < count ? breaks[i + 1] : INF;
        float middle = end >= INF ? 2.0 * start + 1.0 : 0.5 * (start + end);
        if (end - start > TOLERANCE * (1.0 + start) && inside$index(eye + middle * d)) {
            normal = sources[i] < 0 ? -d : gradient$index(sources[i], eye + start * d);
            return start;
        }
    }
    return INF;
}
""")

_CALL = Template("""    {
        vec3 met;
        float t = meet$index(d, met);
        if (t < nearest) {
            nearest = t;
            normal = met;
            base = $colour;
        }
    }""")


def fragment_shader(
    assembly: Assembly, substitution: Mapping[Replaced, Value], colours: Sequence[tuple[float, float, float]]
) -> str:
    """The GLSL of a fragment shader ray casting the parts of ``assembly``, each in its colour from ``colours``.

    Every symbol in the parts' sizes and frames is given a value by
    ``substitution``. Colours are red, green and blue between 0 and 1, and
    are taken in turn. The shader expects the uniforms ``eye``, and
    ``forward``, ``right`` and ``upward`` as unit vectors; ``spread``, the
    tangent of the view's half height over half the picture's height in
    pixels; and ``resolution``, the picture's size in pixels.

    Raises
    ------
    ValueError
        When ``substitution`` leaves a symbol in a part without a value, or
        a part has an inequality of degree more than two along a ray.
    TypeError
        When a part's condition is built of something other than
        inequalities, *and*, *or* and *not*.
    """
    coordinates = (assembly.x, assembly.y, assembly.z)
    parts: list[str] = []
    calls: list[str] = []
    size = 1
    for index, region in enumerate(assembly.regions):
        condition = substitute(assembly.closed_inside(region), substitution)
        left = sorted(str(symbol) for symbol in condition.free_symbols - set(coordinates))
        if left:
            raise ValueError(f"to draw {region.name}, give values for {', '.join(left)}")
        source, needed = _part(index, region.name, condition, coordinates)
        parts.append(source)
        size = max(size, needed)
        calls.append(_CALL.substitute(index=index, colour=_vector(colours[index % len(colours)])))
    return _SHADER.substitute(
        tolerance=_number(GPU_TOLERANCE),
        size=size,
        background=_vector(tuple(channel / 255 for channel in BACKGROUND)),
        parts="".join(parts),
        calls="\n".join(calls),
        ambient=_number(AMBIENT),
        from_the_eye=_number(FROM_THE_EYE),
        from_above=_number(FROM_ABOVE),
    )


def _part(index: int, name: str, condition: Boolean, coordinates: Coordinates) -> tuple[str, int]:
    """The GLSL of part ``index``'s functions, and how many breaks along a ray they need room for.

    Raises
    ------
    ValueError
        When an inequality is of degree more than two along a ray.
    """
    point = dict(zip(coordinates, _POINT, strict=True))
    pushes: list[str] = []
    gradients: list[str] = []
    size = 1
    for source, inequality in enumerate(inequalities_of(condition)):
        margin = excess(inequality)
        coefficients = [_polynomial(c, (*_EYE, *_HEADING)) for c in along_ray(margin, coordinates, _EYE, _HEADING)]
        degree = len(coefficients) - 1
        if degree > HIGHEST_DEGREE:
            raise ValueError(f"{name} has an inequality of degree {degree} along a ray, and only up to 2 are drawn")
        if degree >= 1:
            solve = "linear" if degree == 1 else "quadratic"
            pushes.append(f"    {solve}({', '.join(coefficients)}, {source}, breaks, sources, count);")
            size += degree
        at_point = margin.xreplace(point)
        slope = ", ".join(_polynomial(sp.diff(at_point, axis), _POINT) for axis in _POINT)
        gradients.append(f"    if (source == {source}) {{\n        return vec3({slope});\n    }}")
    on_point = condition.xreplace(point)
    assert isinstance(on_point, Boolean), "symbols replaced in a condition leave a condition"
    body = _PART.substitute(
        index=index,
        condition=_condition(on_point),
        gradients="\n".join(gradients),
        pushes="\n".join(pushes),
    )
    return body, size


def _condition(condition: Boolean) -> str:
    """``condition``, on the point ``p``, as a GLSL test.

    Raises
    ------
    TypeError
        When the condition is built of something other than inequalities,
        *and*, *or* and *not*.
    """
    parts = [argument for argument in condition.args if isinstance(argument, Boolean)]
    match condition:
        case sp.And():
            return "(" + " && ".join(_condition(part) for part in parts) + ")"
        case sp.Or():
            return "(" + " || ".join(_condition(part) for part in parts) + ")"
        case sp.Not():
            (negated,) = parts
            return f"!{_condition(negated)}"
        case sp.Le() | sp.Ge():
            return f"({_polynomial(excess(condition), _POINT)} >= 0.0)"
        case sp.Lt() | sp.Gt():
            return f"({_polynomial(excess(condition), _POINT)} > 0.0)"
        case BooleanTrue():
            return "true"
        case BooleanFalse():
            return "false"
        case _:
            raise TypeError(f"only inequalities, and, or and not can be drawn, not {type(condition).__name__}")


def _polynomial(expression: sp.Expr, variables: Sequence[sp.Symbol]) -> str:
    """``expression``, a polynomial in ``variables`` with numbers for coefficients, as GLSL: a sum of products.

    Powers are written as products, since GLSL leaves ``pow`` of a negative
    number undefined.
    """
    polynomial = sp.Poly(sp.expand(expression), *variables)
    terms = []
    for powers, coefficient in polynomial.terms():
        factors = [str(variable) for variable, power in zip(variables, powers, strict=True) for _ in range(power)]
        terms.append("*".join([_number(float(coefficient)), *factors]))
    return " + ".join(terms) if terms else "0.0"


def _number(value: float) -> str:
    """``value`` as a GLSL float literal, in brackets when negative so it can stand anywhere in a sum.

    Raises
    ------
    ValueError
        When ``value`` is not finite.
    """
    if not math.isfinite(value):
        raise ValueError(f"a shader cannot hold {value}")
    literal = repr(value)
    if "." not in literal and "e" not in literal:
        literal += ".0"
    return f"({literal})" if value < 0 else literal


def _vector(components: Sequence[float]) -> str:
    """Three numbers as a GLSL ``vec3``."""
    return f"vec3({', '.join(_number(float(component)) for component in components)})"
