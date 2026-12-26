# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (C) 2026 mplx <mplx@jennifer-lang.dev>
# pragma-jennifer-version: >=0.29.0

/**
 * demo-micrograd: a tiny scalar reverse-mode autodiff engine, in Jennifer.
 *
 * Jennifer has no closures and uses value semantics, so this is deliberately NOT a
 * closure-per-node port of Karpathy's micrograd. It is an ARENA / tape design:
 *
 *   * every value is a Node in one global list (`tape`);
 *   * a node references its operands by integer INDEX, never by a shared struct
 *     (value semantics would copy a struct, so shared mutable nodes are impossible);
 *   * backward is a single reverse pass that dispatches on an `Op` enum instead of a
 *     per-node closure.
 *
 * The key trick: a node is always appended AFTER its operands, so the tape is
 * already in topological order - walking it in reverse index order is exactly
 * reverse-topological order, and no explicit sort is needed.
 *
 * Every function here addresses a node by its tape index, so an index outside
 * `0..len(tape)` raises a catchable out-of-range Error.
 *
 * This file is `include`d (a textual splice), not `import`ed: a module top level is
 * declarations-only and could not hold the mutable global `tape` the arena needs.
 *
 * @module autograd
 * @author mplx <mplx@jennifer-lang.dev>
 * @license MIT
 * @see https://github.com/karpathy/micrograd
 */

use math;

/**
 * The operation that produced a node.
 *
 * `Leaf` is an input or a learnable parameter (no operands); `Add`, `Sub` and `Mul`
 * are binary; `Tanh` is unary. Adding a variant here leaves `backward`'s `match`
 * non-exhaustive until its backward rule is written, so an op cannot ship without
 * one.
 */
def enum Op {
    Leaf,
    Add,
    Sub,
    Mul,
    Tanh
};

/**
 * One value in the computation graph.
 *
 * @field data {float} the forward value
 * @field grad {float} accumulates d(output)/d(this) during backward
 * @field op {Op} the operation that produced this node
 * @field a {int} first operand's index into `tape`, or -1 for none
 * @field b {int} second operand's index into `tape`, or -1 for none
 */
def struct Node {
    data as float,
    grad as float,
    op as Op,
    a as int,
    b as int
};

# The arena. Every node created below is appended here; its index is its identity.
# (A doc comment attaches to a func / struct / enum / const, so this mutable global
# keeps a plain comment.)
def tape as list of Node init [];

/**
 * Appends a node to the tape.
 *
 * @param d {float} the node's forward value
 * @param o {Op} the operation that produced it
 * @param a {int} first operand's tape index, or -1 for none
 * @param bArg {int} second operand's tape index, or -1 for none
 * @return {int} the new node's index, which is its identity from here on
 */
func node(d as float, o as Op, a as int, bArg as int) {
    $tape[] = Node{data: $d, grad: 0.0, op: $o, a: $a, b: $bArg};
    return len($tape) - 1;
}

# --- forward: each op computes its value and records how it was made ----------

/**
 * Creates a leaf: an input or a learnable parameter, with no operands.
 *
 * @param xArg {float} the value
 * @return {int} the new node's tape index
 */
func leaf(xArg as float) {
    return node($xArg, Op.Leaf, -1, -1);
}

/**
 * Adds two nodes.
 *
 * @param i {int} left operand's tape index
 * @param j {int} right operand's tape index
 * @return {int} tape index of a node holding `i + j`
 */
func add(i as int, j as int) {
    return node($tape[$i].data + $tape[$j].data, Op.Add, $i, $j);
}

/**
 * Subtracts one node from another.
 *
 * @param i {int} minuend's tape index
 * @param j {int} subtrahend's tape index
 * @return {int} tape index of a node holding `i - j`
 */
func sub(i as int, j as int) {
    return node($tape[$i].data - $tape[$j].data, Op.Sub, $i, $j);
}

/**
 * Multiplies two nodes.
 *
 * @param i {int} left operand's tape index
 * @param j {int} right operand's tape index
 * @return {int} tape index of a node holding `i * j`
 */
func mul(i as int, j as int) {
    return node($tape[$i].data * $tape[$j].data, Op.Mul, $i, $j);
}

/**
 * Applies tanh to a node - the engine's one nonlinearity.
 *
 * Named `tanhOp` rather than `tanh` so it does not collide with `math.tanh`.
 *
 * @param i {int} operand's tape index
 * @return {int} tape index of a node holding `tanh(i)`
 */
func tanhOp(i as int) {
    return node(math.tanh($tape[$i].data), Op.Tanh, $i, -1);
}

# --- backward: one reverse pass, dispatching on the op ------------------------

/**
 * Adds `g` into node i's gradient.
 *
 * Accumulating (rather than assigning) is what makes a value reused by several
 * consumers collect the gradient of every path through it.
 *
 * @param i {int} the node's tape index
 * @param g {float} the gradient contribution to add
 * @return {null}
 */
func accum(i as int, g as float) {
    $tape[$i].grad = $tape[$i].grad + $g;
}

/**
 * Runs the backward pass, filling in every node's `grad`.
 *
 * Zeroes every gradient, seeds d(out)/d(out) = 1, then walks the tape in reverse
 * (= reverse-topological) order, pushing each node's gradient to its operands by
 * the chain rule. Because a node's parents all sit at higher indices, its gradient
 * is fully accumulated by the time the walk reaches it. The `match` on `Op` is
 * exhaustive, so every operation is guaranteed to have a backward rule.
 *
 * @param outArg {int} tape index of the output node to differentiate
 * @return {null}
 */
func backward(outArg as int) {
    def i as int init 0;
    while ($i < len($tape)) {
        $tape[$i].grad = 0.0;
        $i = $i + 1;
    }
    $tape[$outArg].grad = 1.0;
    $i = len($tape) - 1;
    while ($i >= 0) {
        def n as Node init $tape[$i];
        match ($n.op) {
            when Leaf {
                # an input / parameter has no operands
            }
            when Add {
                accum($n.a, $n.grad);
                accum($n.b, $n.grad);
            }
            when Sub {
                accum($n.a, $n.grad);
                accum($n.b, -$n.grad);
            }
            when Mul {
                accum($n.a, $tape[$n.b].data * $n.grad);
                accum($n.b, $tape[$n.a].data * $n.grad);
            }
            when Tanh {
                # d/dx tanh(x) = 1 - tanh(x)^2, and n.data == tanh(operand)
                accum($n.a, (1.0 - $n.data * $n.data) * $n.grad);
            }
        }
        $i = $i - 1;
    }
}

# --- reading / updating nodes (the tape is the single source of truth) --------

/**
 * Reads a node's forward value.
 *
 * @param i {int} the node's tape index
 * @return {float} the node's `data`
 */
func valueOf(i as int) {
    return $tape[$i].data;
}

/**
 * Reads a node's gradient, as left by the last `backward` call.
 *
 * @param i {int} the node's tape index
 * @return {float} the node's `grad`
 */
func gradOf(i as int) {
    return $tape[$i].grad;
}

/**
 * Truncates the tape to its first `keep` nodes and zeroes their gradients.
 *
 * A training loop rebuilds the graph each step on top of a fixed prefix of
 * parameter leaves: `resetTo(numParams)` drops last step's graph while those
 * leading parameter nodes (and their indices) persist. `resetTo(0)` empties it.
 *
 * @param keep {int} how many leading nodes to keep
 * @return {null}
 */
func resetTo(keep as int) {
    $tape = $tape[..$keep];
    def i as int init 0;
    while ($i < len($tape)) {
        $tape[$i].grad = 0.0;
        $i = $i + 1;
    }
}

/**
 * Nudges a parameter node one gradient-descent step against its gradient.
 *
 * @param i {int} the parameter node's tape index
 * @param lrArg {float} the learning rate
 * @return {null}
 */
func sgd(i as int, lrArg as float) {
    $tape[$i].data = $tape[$i].data - $lrArg * $tape[$i].grad;
}
