#!/usr/bin/env -S jennifer run
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (C) 2026 mplx <mplx@jennifer-lang.dev>
# pragma-jennifer-version: >=0.29.0

/**
 * demo-micrograd - three demos driving the tiny autograd engine in `autograd.j`.
 *
 * Demo 1 gradient-checks a scalar expression against the hand-derived chain rule.
 * Demo 2 fits `y = 2x + 1` with a single linear neuron and SGD, rebuilding the
 * graph each epoch on top of two persistent parameter leaves.
 * Demo 3 gradient-checks the four operations v2 adds.
 *
 * Run with `jennifer run main.j`.
 *
 * @module main
 * @author mplx <mplx@jennifer-lang.dev>
 * @license MIT
 * @see autograd.j
 */

include "autograd.j";
use io;

# ============================================================================
# Demo 1 - gradient check on a scalar expression.
#   loss = tanh(x*w + b),  with x=2, w=-3, b=1
# We verify the gradients the engine computes against the hand-derived chain rule.
# ============================================================================
def x as int init leaf(2.0);
def w as int init leaf(-3.0);
def b as int init leaf(1.0);
def xw as int init mul($x, $w); # -6
def z as int init add($xw, $b); # -5
def out as int init tanhOp($z); # tanh(-5)
backward($out);

# hand-derived: let t = tanh(z); dloss/dz = 1 - t*t
#   dloss/dx = w * (1 - t*t)   dloss/dw = x * (1 - t*t)   dloss/db = 1 - t*t
def t as float init valueOf($out);
def dz as float init 1.0 - $t * $t;

io.printf("Demo 1 - loss = tanh(x*w + b)   [x=2, w=-3, b=1]\n");
io.printf("  loss     = %f\n", valueOf($out));
io.printf("  dloss/dx = %f   (check %f)\n", gradOf($x), valueOf($w) * $dz);
io.printf("  dloss/dw = %f   (check %f)\n", gradOf($w), valueOf($x) * $dz);
io.printf("  dloss/db = %f   (check %f)\n", gradOf($b), $dz);

# ============================================================================
# Demo 2 - fit a line y = 2x + 1 with one linear neuron via gradient descent.
#   The two parameters (weight, bias) are the first two leaf nodes and persist;
#   each epoch rebuilds the loss graph on top of them with resetTo(2).
# ============================================================================
io.printf("\nDemo 2 - fit y = 2x + 1 with SGD\n");
resetTo(0);
def wp as int init leaf(0.0); # tape index 0
def bp as int init leaf(0.0); # tape index 1

def xs as list of float init [1.0, 2.0, 3.0, 4.0];
def ys as list of float init [3.0, 5.0, 7.0, 9.0]; # y = 2x + 1

def lr as float init 0.005;
def epoch as int init 0;
while ($epoch < 400) {
    resetTo(2); # keep wp, bp; drop last epoch's graph
    def total as int init leaf(0.0); # accumulate sum of squared errors
    def k as int init 0;
    while ($k < len($xs)) {
        def xi as int init leaf($xs[$k]);
        def yi as int init leaf($ys[$k]);
        def pred as int init add(mul($wp, $xi), $bp); # wp*xi + bp
        def diff as int init sub($pred, $yi);
        $total = add($total, mul($diff, $diff));
        $k = $k + 1;
    }
    backward($total);
    sgd($wp, $lr);
    sgd($bp, $lr);
    if ($epoch % 100 == 0) {
        io.printf(
            "  epoch %d: loss=%f  w=%f  b=%f\n",
            $epoch,
            valueOf($total),
            valueOf($wp),
            valueOf($bp));
    }
    $epoch = $epoch + 1;
}
io.printf("  final:      w=%f  b=%f   (target w=2, b=1)\n", valueOf($wp), valueOf($bp));

# ============================================================================
# Demo 3 - gradient check on the four operations v2 adds.
#   Each op is checked on its own tape: backward() zeroes every gradient and
#   seeds a single output, so one output is differentiated at a time.
# ============================================================================
io.printf("\nDemo 3 - the ops v2 adds, at x = 2\n");

resetTo(0);
def xp as int init leaf(2.0);
def cube as int init powc($xp, 3.0);
backward($cube);
io.printf(
    "  x^3      = %f   d/dx = %f   (check %f)\n",
    valueOf($cube),
    gradOf($xp),
    3.0 * 2.0 * 2.0);

resetTo(0);
def xl as int init leaf(2.0);
def lg as int init logOp($xl);
backward($lg);
io.printf("  ln(x)    = %f   d/dx = %f   (check %f)\n", valueOf($lg), gradOf($xl), 1.0 / 2.0);

resetTo(0);
def xe as int init leaf(2.0);
def ex as int init expOp($xe);
backward($ex);
io.printf("  exp(x)   = %f   d/dx = %f   (check %f)\n", valueOf($ex), gradOf($xe), valueOf($ex));

# relu is checked on both sides of its kink: it passes gradient through where it
# is active and blocks it where it is not.
resetTo(0);
def xr as int init leaf(2.0);
def rp as int init reluOp($xr);
backward($rp);
io.printf("  relu(x)  = %f   d/dx = %f   (check %f)\n", valueOf($rp), gradOf($xr), 1.0);

resetTo(0);
def xn2 as int init leaf(-2.0);
def rn as int init reluOp($xn2);
backward($rn);
io.printf("  relu(-x) = %f   d/dx = %f   (check %f)\n", valueOf($rn), gradOf($xn2), 0.0);
