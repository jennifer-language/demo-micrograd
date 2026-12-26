# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (C) 2026 mplx <mplx@jennifer-lang.dev>
# pragma-jennifer-version: >=0.29.0

/**
 * Data-parallel gradients: split a batch across workers, sum what they return.
 *
 * `spawn` deep-copies its enclosing scope at launch, and that includes the global
 * `tape`. So each worker gets a **private arena**: it can `resetTo`, build its
 * shard's graph, run `backward` and read gradients without any of it being visible
 * to the parent or to its siblings. The data race that would make this dangerous
 * in a shared-memory language is not avoided here - it is impossible to express.
 *
 * That is the same property that forced the arena design in v1. Value semantics
 * made a shared mutable graph impossible, so nodes became integer indices into one
 * global list; now value semantics make that global list private per task, so
 * sharding it costs nothing but the copy.
 *
 * A worker returns a `list of float` of parameter gradients - not tape indices,
 * which would be meaningless in another task's arena.
 *
 * @module par
 * @author mplx <mplx@jennifer-lang.dev>
 * @license MIT
 * @see nn.j
 */

include "nn.j";
use task;

/**
 * One worker's contribution: the summed loss over its shard, and the gradient of
 * that loss with respect to every parameter.
 *
 * @field loss {float} the shard's summed (not averaged) loss
 * @field grads {list of float} one gradient per parameter, in `mlpParams` order
 */
def struct ShardResult {
    loss as float,
    grads as list of float
};

/**
 * Computes the margin loss and parameter gradients for a subset of the data.
 *
 * Runs entirely on the caller's own tape. Called inside a `spawn`, "the caller's
 * own tape" is a private copy, which is what makes this safe to run concurrently.
 *
 * The loss is summed rather than averaged so shards of different sizes can simply
 * be added together by `reduceShards`.
 *
 * @param m {Mlp} the network
 * @param ps {list of int} tape indices of the parameters
 * @param keep {int} how many leading tape nodes are parameters
 * @param xs {list of list of float} one `[x1, x2]` row per sample
 * @param ys {list of float} one label per sample
 * @param idx {list of int} which samples belong to this shard
 * @return {ShardResult} the shard's loss and gradients
 */
func shardResult(
    m as Mlp,
    ps as list of int,
    keep as int,
    xs as list of list of float,
    ys as list of float,
    idx as list of int) {
    resetTo($keep);
    def total as int init leaf(0.0);
    def k as int init 0;
    while ($k < len($idx)) {
        def si as int init $idx[$k];
        def inputs as list of int init [leaf($xs[$si][0]), leaf($xs[$si][1])];
        def scores as list of int init mlpForward($m, $inputs);
        def margin as int init reluOp(addc(mulc($scores[0], -$ys[$si]), 1.0));
        $total = add($total, $margin);
        $k = $k + 1;
    }
    backward($total);

    def gs as list of float init [];
    $k = 0;
    while ($k < len($ps)) {
        $gs[] = gradOf($ps[$k]);
        $k = $k + 1;
    }
    return ShardResult{loss: valueOf($total), grads: $gs};
}

/**
 * Splits a list of sample indices into `workers` contiguous shards.
 *
 * The remainder is spread over the first shards, so no worker is more than one
 * sample behind another.
 *
 * @param idx {list of int} the indices to split
 * @param workers {int} how many shards to produce
 * @return {list of list of int} the shards, none of them empty
 */
func shardsOf(idx as list of int, workers as int) {
    def out as list of list of int init [];
    def n as int init len($idx);
    def w as int init 0;
    def start as int init 0;
    while ($w < $workers) {
        def size as int init $n // $workers;
        if ($w < $n % $workers) {
            $size = $size + 1;
        }
        if ($size > 0) {
            $out[] = $idx[$start..$start + $size];
        }
        $start = $start + $size;
        $w = $w + 1;
    }
    return $out;
}

/**
 * Sums shard results into one loss and one gradient vector.
 *
 * @param parts {list of ShardResult} what the workers returned
 * @param numParamsArg {int} how many parameters each gradient vector has
 * @return {ShardResult} the summed loss and element-wise summed gradients
 */
func reduceShards(parts as list of ShardResult, numParamsArg as int) {
    def gs as list of float init [];
    def k as int init 0;
    while ($k < $numParamsArg) {
        $gs[] = 0.0;
        $k = $k + 1;
    }
    def loss as float init 0.0;
    def p as int init 0;
    while ($p < len($parts)) {
        $loss = $loss + $parts[$p].loss;
        $k = 0;
        while ($k < $numParamsArg) {
            $gs[$k] = $gs[$k] + $parts[$p].grads[$k];
            $k = $k + 1;
        }
        $p = $p + 1;
    }
    return ShardResult{loss: $loss, grads: $gs};
}

/**
 * Computes the gradient over a set of samples, optionally across workers.
 *
 * `workers = 1` runs inline with no `spawn` at all, and is the reference the
 * parallel path is checked against. The two agree to about 1e-14, **not exactly**:
 * sharding re-associates the sum, since each worker adds its own samples before
 * the shard totals are added together, and floating-point addition is not
 * associative. That is reassociation, not error - but it does mean "the parallel
 * result is bit-identical" would be a false claim to make.
 *
 * @param m {Mlp} the network
 * @param ps {list of int} tape indices of the parameters
 * @param keep {int} how many leading tape nodes are parameters
 * @param xs {list of list of float} one `[x1, x2]` row per sample
 * @param ys {list of float} one label per sample
 * @param idx {list of int} which samples to include
 * @param workers {int} how many shards to spawn; 1 runs inline
 * @return {ShardResult} the summed loss and gradients over `idx`
 */
func batchGradient(
    m as Mlp,
    ps as list of int,
    keep as int,
    xs as list of list of float,
    ys as list of float,
    idx as list of int,
    workers as int) {
    if ($workers <= 1) {
        return shardResult($m, $ps, $keep, $xs, $ys, $idx);
    }
    def chunks as list of list of int init shardsOf($idx, $workers);
    def ts as list of task of ShardResult init [];
    def w as int init 0;
    while ($w < len($chunks)) {
        # $chunk is copied into the task at launch, so each worker gets its own -
        # there is no closure here to capture the loop variable by reference.
        def chunk as list of int init $chunks[$w];
        $ts[] = spawn {
            return shardResult($m, $ps, $keep, $xs, $ys, $chunk);
        };
        $w = $w + 1;
    }
    def parts as list of ShardResult init task.waitAll($ts);
    return reduceShards($parts, len($ps));
}

/**
 * Applies a gradient vector to the parameters on the caller's tape.
 *
 * The workers' gradients mean nothing as tape indices - they came from other
 * arenas - so they are pushed back in as plain numbers with `accum`, and the
 * ordinary SGD step follows.
 *
 * @param ps {list of int} tape indices of the parameters
 * @param grads {list of float} one gradient per parameter
 * @param scale {float} factor applied to each gradient, e.g. `1/n` to average
 * @return {null}
 */
func applyGradients(ps as list of int, grads as list of float, scale as float) {
    def k as int init 0;
    while ($k < len($ps)) {
        accum($ps[$k], $grads[$k] * $scale);
        $k = $k + 1;
    }
}

/**
 * Measures accuracy over a dataset: a prediction is right when the score and the
 * label share a sign.
 *
 * @param m {Mlp} the network
 * @param xs {list of list of float} one `[x1, x2]` row per sample
 * @param ys {list of float} one label per sample
 * @param keep {int} how many leading tape nodes are parameters
 * @return {float} the fraction classified correctly
 */
func accuracyOf(m as Mlp, xs as list of list of float, ys as list of float, keep as int) {
    def right as int init 0;
    def k as int init 0;
    while ($k < len($ys)) {
        resetTo($keep);
        def inputs as list of int init [leaf($xs[$k][0]), leaf($xs[$k][1])];
        def scores as list of int init mlpForward($m, $inputs);
        if ((valueOf($scores[0]) > 0.0) == ($ys[$k] > 0.0)) {
            $right = $right + 1;
        }
        $k = $k + 1;
    }
    resetTo($keep);
    return $right / len($ys);
}
