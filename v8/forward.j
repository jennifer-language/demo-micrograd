#!/usr/bin/env -S jennifer run
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (C) 2026 mplx <mplx@jennifer-lang.dev>
# pragma-jennifer-version: >=0.29.0

/**
 * Forward mode against reverse mode, on the same functions.
 *
 * `modes.j` defines each computation twice, once per engine, so every number here
 * is produced two entirely different ways and the two must agree.
 *
 *   1. **agreement** - the same gradient v1 checks by hand, from both engines;
 *   2. **many inputs, one output** - the training shape, where reverse wins;
 *   3. **one input, many outputs** - the shape turned around, where forward wins.
 *
 * Run with `jennifer run forward.j`.
 *
 * @module forward
 * @author mplx <mplx@jennifer-lang.dev>
 * @license MIT
 * @see modes.j
 */

include "modes.j";
use io;
use time;

# ============================================================================
# 1. Agreement: f = tanh(x*w + b) at x=2, w=-3, b=1 - v1's Demo 1.
# ============================================================================
io.printf("f = tanh(x*w + b)  at x=2, w=-3, b=1\n\n");

# Forward mode: one pass per input. Each pass seeds a different variable, and
# every other variable is a constant in that pass.
def fdx as Dual init tanhOfProduct(dSeed(2.0), dConst(-3.0), dConst(1.0));
def fdw as Dual init tanhOfProduct(dConst(2.0), dSeed(-3.0), dConst(1.0));
def fdb as Dual init tanhOfProduct(dConst(2.0), dConst(-3.0), dSeed(1.0));

io.printf("forward mode (3 passes, one per input)\n");
io.printf("  f = %f\n", $fdx.v);
io.printf("  df/dx = %v\n", $fdx.d);
io.printf("  df/dw = %v\n", $fdw.d);
io.printf("  df/db = %v\n", $fdb.d);

# Reverse mode: one pass, all three at once.
resetTo(0);
def xi as int init leaf(2.0);
def wi as int init leaf(-3.0);
def bi as int init leaf(1.0);
def fi as int init tanhOp(add(mul($xi, $wi), $bi));
backward($fi);

io.printf("\nreverse mode (1 pass, all inputs at once)\n");
io.printf("  f = %f\n", valueOf($fi));
io.printf("  df/dx = %v\n", gradOf($xi));
io.printf("  df/dw = %v\n", gradOf($wi));
io.printf("  df/db = %v\n", gradOf($bi));

io.printf(
    "\n  identical: %t\n\n",
    $fdx.d == gradOf($xi) and $fdw.d == gradOf($wi) and $fdb.d == gradOf($bi));

# ============================================================================
# 2. Many inputs, one output - the training shape.
#    A neuron of n weights: forward mode needs n passes, reverse mode needs 1.
# ============================================================================
io.printf("gradient of tanh(sum w_i * c_i) over n weights\n");
io.printf("  n     forward      reverse\n");

def sizes as list of int init [20, 50, 100, 200];
def si as int init 0;
while ($si < len($sizes)) {
    def n as int init $sizes[$si];
    def ws as list of float init [];
    def cs as list of float init [];
    def make as int init 0;
    while ($make < $n) {
        $ws[] = 0.5 - 1.0 * $make / $n;
        $cs[] = 0.25 + 1.0 * $make / $n;
        $make = $make + 1;
    }

    def fStart as time.Time init time.now();
    def fwd as list of float init forwardGradient($ws, $cs);
    def fMs as int init time.milliseconds(time.sub(time.now(), $fStart));

    def rStart as time.Time init time.now();
    def rev as list of float init reverseGradient($ws, $cs);
    def rMs as int init time.milliseconds(time.sub(time.now(), $rStart));

    def worst as float init 0.0;
    def cmp as int init 0;
    while ($cmp < $n) {
        def gap as float init $fwd[$cmp] - $rev[$cmp];
        if ($gap < 0.0) {
            $gap = -$gap;
        }
        if ($gap > $worst) {
            $worst = $gap;
        }
        $cmp = $cmp + 1;
    }

    io.printf(
        "  %d|pad=4  %d|pad=6 ms  %d|pad=6 ms   (worst difference %v)\n",
        $n,
        $fMs,
        $rMs,
        $worst);
    $si = $si + 1;
}

# ============================================================================
# 3. One input, many outputs - the shape turned around.
#    y_j = tanh(x * c_j). Forward mode gets every dy_j/dx in a single pass;
#    reverse mode needs one backward per output.
# ============================================================================
io.printf("\nderivatives of m outputs y_j = tanh(x * c_j) w.r.t. one input x\n");
io.printf("  m     forward      reverse\n");

def widths as list of int init [20, 50, 100, 200];
def wi2 as int init 0;
while ($wi2 < len($widths)) {
    def m as int init $widths[$wi2];
    def cs2 as list of float init [];
    def mk as int init 0;
    while ($mk < $m) {
        $cs2[] = 0.1 + 1.0 * $mk / $m;
        $mk = $mk + 1;
    }

    def fStart2 as time.Time init time.now();
    def fwd2 as list of float init forwardFanOut(0.7, $cs2);
    def fMs2 as int init time.milliseconds(time.sub(time.now(), $fStart2));

    def rStart2 as time.Time init time.now();
    def rev2 as list of float init reverseFanOut(0.7, $cs2);
    def rMs2 as int init time.milliseconds(time.sub(time.now(), $rStart2));

    def worst2 as float init 0.0;
    def cmp2 as int init 0;
    while ($cmp2 < $m) {
        def gap2 as float init $fwd2[$cmp2] - $rev2[$cmp2];
        if ($gap2 < 0.0) {
            $gap2 = -$gap2;
        }
        if ($gap2 > $worst2) {
            $worst2 = $gap2;
        }
        $cmp2 = $cmp2 + 1;
    }

    io.printf(
        "  %d|pad=4  %d|pad=6 ms  %d|pad=6 ms   (worst difference %v)\n",
        $m,
        $fMs2,
        $rMs2,
        $worst2);
    $wi2 = $wi2 + 1;
}
