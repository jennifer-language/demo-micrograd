#!/usr/bin/env -S jennifer run
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (C) 2026 mplx <mplx@jennifer-lang.dev>
# pragma-jennifer-version: >=0.29.0

/**
 * Data-parallel training on two moons.
 *
 * Four things, in order:
 *
 *   1. **correctness** - the gradient computed across workers must match the one
 *      computed inline;
 *   2. **scaling, small model** - where the deep copy costs more than it saves;
 *   3. **scaling, larger model** - where it starts paying;
 *   4. **training** - full-batch parallel gradient descent, and an honest look at
 *      what that does to the result.
 *
 * Run with `jennifer run parallel.j`.
 *
 * @module parallel
 * @author mplx <mplx@jennifer-lang.dev>
 * @license MIT
 * @see par.j
 */

include "par.j";
include "moons.j";
use io;
use time;
use math;

math.randSeed(7);

def const SAMPLES as int init 100;
def const NOISE as float init 0.1;
def const EPOCHS as int init 40;
def const ALPHA as float init 0.0001;

def data as Dataset init makeMoons(SAMPLES, NOISE);
def net as Mlp init mlpNewClassifier(2, [8, 8, 1]);
def params as list of int init mlpParams($net);
def numParams as int init len($params);
def everySample as list of int init 0..SAMPLES;

io.printf("two moons: %d samples | MLP 2 -> 8 -> 8 -> 1, %d parameters\n\n", SAMPLES, $numParams);

# ============================================================================
# 1. Correctness. Sharding changes who adds the numbers up, not what they are.
# ============================================================================
def reference as ShardResult init batchGradient(
    $net,
    $params,
    $numParams,
    $data.xs,
    $data.ys,
    $everySample,
    1);
def sharded as ShardResult init batchGradient(
    $net,
    $params,
    $numParams,
    $data.xs,
    $data.ys,
    $everySample,
    4);

def worst as float init 0.0;
def pIdx as int init 0;
while ($pIdx < $numParams) {
    def diff as float init math.abs($reference.grads[$pIdx] - $sharded.grads[$pIdx]);
    if ($diff > $worst) {
        $worst = $diff;
    }
    $pIdx = $pIdx + 1;
}
io.printf("1 worker vs 4 workers\n");
io.printf("  loss %f  vs  %f\n", $reference.loss, $sharded.loss);
io.printf("  worst gradient difference: %v\n", $worst);
io.printf("  (reassociation, not error: each worker sums its own samples first)\n\n");

# ============================================================================
# 2 + 3. Scaling, on a small model and a larger one.
# ============================================================================
benchScaling(
    "2 -> 8 -> 8 -> 1 over 100 samples",
    $net,
    $params,
    $numParams,
    $data.xs,
    $data.ys,
    $everySample,
    3);

# resetTo(0) first: a second network's parameters must also be the *leading* nodes
# of the tape, or `keep` truncates live parameters instead of the graph. Building
# it on top of the first model's arena fails with an out-of-bounds tape index -
# one arena, one model at a time.
resetTo(0);
def bigData as Dataset init makeMoons(150, NOISE);
def bigNet as Mlp init mlpNewClassifier(2, [16, 16, 1]);
def bigParams as list of int init mlpParams($bigNet);
def bigEvery as list of int init 0..150;
io.printf("\n");
benchScaling(
    "2 -> 16 -> 16 -> 1 over 150 samples",
    $bigNet,
    $bigParams,
    len($bigParams),
    $bigData.xs,
    $bigData.ys,
    $bigEvery,
    1);

# ============================================================================
# Control. The same 4-way split on pure arithmetic - no allocation, and a scope
# of one int to copy. This is what the runtime *can* do, which is how we know the
# ceiling above belongs to the workload and not to `spawn`.
# ============================================================================
io.printf("\ncontrol: pure arithmetic, nothing to copy\n");
def cSeqStart as time.Time init time.now();
def cAcc as float init 0.0;
def cRun as int init 0;
while ($cRun < 4) {
    $cAcc = $cAcc + burnLoop(400000);
    $cRun = $cRun + 1;
}
def cSeqMs as int init time.milliseconds(time.sub(time.now(), $cSeqStart));

def cParStart as time.Time init time.now();
def cTasks as list of task of float init [];
$cRun = 0;
while ($cRun < 4) {
    $cTasks[] = spawn {
        return burnLoop(400000);
    };
    $cRun = $cRun + 1;
}
def cResults as list of float init task.waitAll($cTasks);
def cParMs as int init time.milliseconds(time.sub(time.now(), $cParStart));
io.printf("  1 worker(s): %d|pad=4 ms  (1.00 x)\n", $cSeqMs);
io.printf("  4 worker(s): %d|pad=4 ms  (%f|prec=2 x)\n", $cParMs, 1.0 * $cSeqMs / $cParMs);

# ============================================================================
# 4. Training. One full-batch step per epoch, gradient computed by 4 workers.
# ============================================================================
resetTo(0);
math.randSeed(7);
def data2 as Dataset init makeMoons(SAMPLES, NOISE);
def net2 as Mlp init mlpNewClassifier(2, [8, 8, 1]);
def params2 as list of int init mlpParams($net2);
def numParams2 as int init len($params2);

io.printf("\ntraining: %d full-batch epochs, 4 workers\n", EPOCHS);
def trainStart as time.Time init time.now();
def epoch as int init 0;
while ($epoch < EPOCHS) {
    def batch as ShardResult init batchGradient(
        $net2,
        $params2,
        $numParams2,
        $data2.xs,
        $data2.ys,
        $everySample,
        4);

    resetTo($numParams2);
    applyGradients($params2, $batch.grads, 1.0 / SAMPLES);
    def rate as float init 1.0 - 0.9 * $epoch / EPOCHS;
    sgdStepDecay($params2, $rate, ALPHA);

    if ($epoch % 15 == 0) {
        io.printf(
            "  epoch %d: loss=%f  accuracy=%f\n",
            $epoch,
            $batch.loss / SAMPLES,
            accuracyOf($net2, $data2.xs, $data2.ys, $numParams2));
    }
    $epoch = $epoch + 1;
}
def trainMs as int init time.milliseconds(time.sub(time.now(), $trainStart));

io.printf(
    "\nfinal accuracy: %f in %d ms  (v5, mini-batch and sequential: 1.0)\n",
    accuracyOf($net2, $data2.xs, $data2.ys, $numParams2),
    $trainMs);

/**
 * Times one full-batch gradient at 1, 2, 4 and 8 workers and prints the speedup.
 *
 * @param label {string} what is being measured
 * @param m {Mlp} the network
 * @param ps {list of int} tape indices of the parameters
 * @param numP {int} how many parameters there are
 * @param xs {list of list of float} one `[x1, x2]` row per sample
 * @param ys {list of float} one label per sample
 * @param idx {list of int} the samples to include
 * @param reps {int} repetitions to average over
 * @return {null}
 */
func benchScaling(
    label as string,
    m as Mlp,
    ps as list of int,
    numP as int,
    xs as list of list of float,
    ys as list of float,
    idx as list of int,
    reps as int) {
    io.printf("%s\n", $label);
    def base as int init 0;
    def counts as list of int init [1, 2, 4, 8];
    def wIdx as int init 0;
    while ($wIdx < len($counts)) {
        def workers as int init $counts[$wIdx];
        def started as time.Time init time.now();
        def rep as int init 0;
        def lastLoss as float init 0.0;
        while ($rep < $reps) {
            def once as ShardResult init batchGradient($m, $ps, $numP, $xs, $ys, $idx, $workers);
            $lastLoss = $once.loss;
            $rep = $rep + 1;
        }
        def ms as int init time.milliseconds(time.sub(time.now(), $started)) // $reps;
        if ($workers == 1) {
            $base = $ms;
        }
        io.printf(
            "  %d worker(s): %d|pad=4 ms  (%f|prec=2 x)  loss %f|prec=4\n",
            $workers,
            $ms,
            1.0 * $base / $ms,
            $lastLoss);
        $wIdx = $wIdx + 1;
    }
}

/**
 * A pure-arithmetic loop: no allocation, no tape, nothing to copy but one int.
 *
 * The control for the scaling table - it establishes what `spawn` achieves on
 * this machine when the workload is not allocation-bound.
 *
 * @param n {int} iterations
 * @return {float} an accumulated sum, so the loop cannot be optimized away
 */
func burnLoop(n as int) {
    def acc as float init 0.0;
    def step as int init 0;
    while ($step < $n) {
        $acc = $acc + 1.0 / (1.0 + $step);
        $step = $step + 1;
    }
    return $acc;
}
