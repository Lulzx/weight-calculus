# Wλ — A Bidirectional Compiler for Neural Computation

Run `cargo run -- demo` to recover an eight-peak wave from flat weights,
prove the round trip on [0,1], then double the peak count by editing one integer.

## Try it

```sh
cargo build
target/debug/wl lift examples/mystery.json > recovered.wl
target/debug/wl compile recovered.wl > rebuilt.json
target/debug/wl verify examples/mystery.json rebuilt.json
target/debug/wl flatten rebuilt.json > flat.json
```

Change 4 to 5 in recovered.wl, then compile and verify again.
Verification exits with status 1 and prints an exact counterexample when functions differ.

## Source

```
repeat 4 fold
point 0 0
point 1 1
```

Apply the map F(x) = 1 − |2x − 1| four times, then apply the piecewise linear
function interpolating the points. Here that final function is the identity.
Use repeat 0 for a plain spline. Coordinates are integers or fractions such
as 1/3. Inputs must increase strictly from 0 to 1. Comments start with #.

## How it works

Weights are a JSON array of dense layers. Each layer has a weights matrix
(one row per output) and a bias vector. Entries are quoted rationals.
Every layer except the last uses ReLU. Input and output are scalar.

- Compilation emits a hinge per slope change, using ReLU(x) for the initial
  slope on this domain. Each fold adds two layers.
- Lifting takes the union of input knots at each layer, inserts exact
  zero crossings before rectification, and drops collinear vertices.
- For symmetric f, the function g(t) = f(t/2) satisfies f = g ∘ F.
  Lifting repeats this reduction until symmetry or progress ends.
- Verification compares values on the union of both knot sets. Between
  adjacent knots the difference is affine, so endpoint equality suffices.

The demo fixture is synthetic. Recovery uses a built-in fold hypothesis
and proves functional equality, leaving the original implementation unknown.
There is no training or approximate matching. Exact lifting can take exponential
space in network depth. Keep repeat counts small when lifting or verifying.

Run `cargo test` for the algebra and round-trip tests.
