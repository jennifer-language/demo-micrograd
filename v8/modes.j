# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (C) 2026 mplx <mplx@jennifer-lang.dev>
# pragma-jennifer-version: >=0.29.0

/**
 * The same derivatives, computed both ways.
 *
 * Includes **both** engines - `dual.j`, which has no tape at all, and
 * `autograd.j`, which is nothing but tape - and defines each computation twice so
 * the two can be compared. Every pair of functions here must return the same
 * numbers; `modes_test.j` asserts exactly that, which cross-validates two
 * independent implementations of the chain rule against each other.
 *
 * A program includes this file instead of either engine, never as well as one -
 * `include` is a textual splice with no include guard.
 *
 * @module modes
 * @author mplx <mplx@jennifer-lang.dev>
 * @license MIT
 * @see dual.j
 * @see autograd.j
 */

include "dual.j";
include "autograd.j";

/**
 * `tanh(x*w + b)` in dual arithmetic.
 *
 * @param x {Dual} the input
 * @param w {Dual} the weight
 * @param b {Dual} the bias
 * @return {Dual} the value and its derivative w.r.t. whichever argument was seeded
 */
func tanhOfProduct(x as Dual, w as Dual, b as Dual) {
    return dTanh(dAdd(dMul($x, $w), $b));
}

/**
 * The full gradient of `tanh(sum w_i * c_i)` by forward mode.
 *
 * One complete pass per weight: the cost grows with the number of *inputs*, and
 * each pass is itself O(n), so the total is quadratic in n.
 *
 * @param ws {list of float} the weights
 * @param cs {list of float} the constant inputs
 * @return {list of float} d(out)/d(w_i) for every i
 */
func forwardGradient(ws as list of float, cs as list of float) {
    def out as list of float init [];
    def seed as int init 0;
    while ($seed < len($ws)) {
        def acc as Dual init dConst(0.0);
        def k as int init 0;
        while ($k < len($ws)) {
            def wk as Dual init dConst($ws[$k]);
            if ($k == $seed) {
                $wk = dSeed($ws[$k]);
            }
            $acc = dAdd($acc, dMul($wk, dConst($cs[$k])));
            $k = $k + 1;
        }
        $out[] = dTanh($acc).d;
        $seed = $seed + 1;
    }
    return $out;
}

/**
 * The same gradient by reverse mode: build the graph once, one backward pass.
 *
 * @param ws {list of float} the weights
 * @param cs {list of float} the constant inputs
 * @return {list of float} d(out)/d(w_i) for every i
 */
func reverseGradient(ws as list of float, cs as list of float) {
    resetTo(0);
    def params as list of int init [];
    def k as int init 0;
    while ($k < len($ws)) {
        $params[] = leaf($ws[$k]);
        $k = $k + 1;
    }
    def acc as int init leaf(0.0);
    $k = 0;
    while ($k < len($ws)) {
        $acc = add($acc, mulc($params[$k], $cs[$k]));
        $k = $k + 1;
    }
    backward(tanhOp($acc));

    def out as list of float init [];
    $k = 0;
    while ($k < len($params)) {
        $out[] = gradOf($params[$k]);
        $k = $k + 1;
    }
    return $out;
}

/**
 * Every `d(tanh(x * c_j))/dx` in a single forward pass.
 *
 * One seed, many outputs: the derivative rides along with the value, so each
 * output arrives with its derivative already attached.
 *
 * @param x {float} the single input
 * @param cs {list of float} one constant per output
 * @return {list of float} d(y_j)/dx for every j
 */
func forwardFanOut(x as float, cs as list of float) {
    def seeded as Dual init dSeed($x);
    def out as list of float init [];
    def k as int init 0;
    while ($k < len($cs)) {
        $out[] = dTanh(dMul($seeded, dConst($cs[$k]))).d;
        $k = $k + 1;
    }
    return $out;
}

/**
 * The same derivatives by reverse mode: one backward pass per output.
 *
 * `zeroGrads` between passes is required since v5, where `backward` stopped
 * zeroing the tape itself - without it the second output's gradient would land on
 * top of the first.
 *
 * @param x {float} the single input
 * @param cs {list of float} one constant per output
 * @return {list of float} d(y_j)/dx for every j
 */
func reverseFanOut(x as float, cs as list of float) {
    resetTo(0);
    def xn as int init leaf($x);
    def outs as list of int init [];
    def k as int init 0;
    while ($k < len($cs)) {
        $outs[] = tanhOp(mulc($xn, $cs[$k]));
        $k = $k + 1;
    }

    def result as list of float init [];
    $k = 0;
    while ($k < len($outs)) {
        zeroGrads();
        backward($outs[$k]);
        $result[] = gradOf($xn);
        $k = $k + 1;
    }
    return $result;
}
