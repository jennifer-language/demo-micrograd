# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (C) 2026 mplx <mplx@jennifer-lang.dev>
# pragma-jennifer-version: >=0.29.0

/**
 * Forward-mode automatic differentiation with dual numbers.
 *
 * The other half of autodiff, and the shortest way to see what the tape is
 * actually for.
 *
 * A dual number is a value paired with a derivative, `v + d*eps`, where `eps` is
 * an infinitesimal with `eps*eps = 0`. Every operation carries both parts along:
 * multiplication, for instance, gives `(a.v * b.v) + (a.d*b.v + a.v*b.d)*eps`,
 * which is the product rule falling out of the algebra rather than being
 * programmed in.
 *
 * **There is no tape here.** No arena, no node indices, no `resetTo`, no backward
 * pass, no global state of any kind - the whole file is pure functions over a
 * two-field struct. Derivatives flow *forward*, alongside the values, so nothing
 * needs to be remembered once a value has been consumed. That is the trade the
 * rest of this project is built around:
 *
 *   * **forward mode** costs one pass per *input*, and O(1) memory;
 *   * **reverse mode** costs one pass per *output*, and O(graph) memory - the
 *     tape is exactly that memory.
 *
 * Training has one output (a scalar loss) and thousands of inputs (the
 * parameters), which is why every training framework is reverse mode. Turn the
 * shape around - one input, many outputs - and forward mode wins instead. `forward.j`
 * measures both directions.
 *
 * Value semantics suit this perfectly: a `Dual` is small and immutable in
 * practice, so copying it on every call is exactly the right thing, and the
 * awkwardness that forced the arena design in v1 never arises.
 *
 * @module dual
 * @author mplx <mplx@jennifer-lang.dev>
 * @license MIT
 * @see autograd.j
 */

use math;

/**
 * A value paired with its derivative with respect to one chosen input.
 *
 * @field v {float} the value
 * @field d {float} the derivative, d(this)/d(seed)
 */
def struct Dual {
    v as float,
    d as float
};

/**
 * A constant: it has a value and no dependence on the seed.
 *
 * @param x {float} the value
 * @return {Dual} `x` with derivative 0
 */
func dConst(x as float) {
    return Dual{v: $x, d: 0.0};
}

/**
 * The seed: the one input we are differentiating with respect to.
 *
 * Exactly one variable per pass gets `d = 1`. To get the gradient with respect to
 * `n` inputs, run `n` passes and seed a different one each time - that "one pass
 * per input" is forward mode's whole cost story.
 *
 * @param x {float} the value
 * @return {Dual} `x` with derivative 1
 */
func dSeed(x as float) {
    return Dual{v: $x, d: 1.0};
}

/**
 * Adds two duals: `(a + b)' = a' + b'`.
 *
 * @param a {Dual} left operand
 * @param b {Dual} right operand
 * @return {Dual} the sum and its derivative
 */
func dAdd(a as Dual, b as Dual) {
    return Dual{v: $a.v + $b.v, d: $a.d + $b.d};
}

/**
 * Subtracts two duals: `(a - b)' = a' - b'`.
 *
 * @param a {Dual} left operand
 * @param b {Dual} right operand
 * @return {Dual} the difference and its derivative
 */
func dSub(a as Dual, b as Dual) {
    return Dual{v: $a.v - $b.v, d: $a.d - $b.d};
}

/**
 * Multiplies two duals - the product rule, straight out of `eps*eps = 0`.
 *
 * @param a {Dual} left operand
 * @param b {Dual} right operand
 * @return {Dual} the product and its derivative
 */
func dMul(a as Dual, b as Dual) {
    return Dual{v: $a.v * $b.v, d: $a.d * $b.v + $a.v * $b.d};
}

/**
 * Divides two duals: the quotient rule.
 *
 * @param a {Dual} numerator
 * @param b {Dual} denominator
 * @return {Dual} the quotient and its derivative
 * @throws {Error} if the denominator is zero
 */
func dDiv(a as Dual, b as Dual) {
    return Dual{v: $a.v / $b.v, d: ($a.d * $b.v - $a.v * $b.d) / ($b.v * $b.v)};
}

/**
 * Raises a dual to a constant power: `d/dx x^k = k*x^(k-1)`.
 *
 * @param a {Dual} the base
 * @param k {float} the constant exponent
 * @return {Dual} the power and its derivative
 * @throws {Error} if the result or its derivative is undefined
 */
func dPow(a as Dual, k as float) {
    return Dual{v: math.pow($a.v, $k), d: $k * math.pow($a.v, $k - 1.0) * $a.d};
}

/**
 * Applies tanh: `d/dx tanh(x) = 1 - tanh(x)^2`.
 *
 * @param a {Dual} the operand
 * @return {Dual} the result and its derivative
 */
func dTanh(a as Dual) {
    def t as float init math.tanh($a.v);
    return Dual{v: $t, d: (1.0 - $t * $t) * $a.d};
}

/**
 * Exponentiates: `d/dx exp(x) = exp(x)`.
 *
 * @param a {Dual} the operand
 * @return {Dual} the result and its derivative
 * @throws {Error} if the result overflows
 */
func dExp(a as Dual) {
    def e as float init math.exp($a.v);
    return Dual{v: $e, d: $e * $a.d};
}

/**
 * Takes the natural logarithm: `d/dx ln(x) = 1/x`.
 *
 * @param a {Dual} the operand
 * @return {Dual} the result and its derivative
 * @throws {Error} if the operand is not positive
 */
func dLog(a as Dual) {
    return Dual{v: math.ln($a.v), d: $a.d / $a.v};
}

/**
 * Applies the rectifier, passing the derivative through only where active.
 *
 * Same convention as the tape engine: nothing passes at exactly 0.
 *
 * @param a {Dual} the operand
 * @return {Dual} the result and its derivative
 */
func dRelu(a as Dual) {
    if ($a.v > 0.0) {
        return Dual{v: $a.v, d: $a.d};
    }
    return Dual{v: 0.0, d: 0.0};
}
