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

Every command that takes a network also accepts a .wl source, and - reads
standard input, so the steps chain:

```sh
target/debug/wl verify examples/mystery.json examples/wave.wl
target/debug/wl lift examples/mystery.json | target/debug/wl compile - | target/debug/wl lift -
```

To measure how far apart two networks are, rather than asking whether they
are equal, use diff. It prints the exact maximum of |A − B| on [0,1] and
where it occurs. With a tolerance it exits with status 1 when the gap
exceeds it, which suits checks that a pruned or quantized network stays
within a bound of the original.

```sh
target/debug/wl diff original.json quantized.json 1e-3
```

The difference is affine between adjacent knots of either network, so the
maximum is found at a knot. The bound is exact, not sampled.

## Source

```
repeat 4 fold
point 0 0
point 1 1
```

Apply the map F(x) = 1 − |2x − 1| four times, then apply the piecewise linear
function interpolating the points. Here that final function is the identity.
Use repeat 0 for a plain spline. Coordinates are integers, fractions such
as 1/3, or decimals such as 0.25 or 1.5e-3, all read exactly. Inputs must increase strictly from 0 to 1. Comments start with #.

## How it works

Weights are a JSON array of dense layers. Each layer has a weights matrix
(one row per output) and a bias vector. Entries are JSON numbers or strings
in the source number syntax. Numbers keep their literal decimal value, so
0.1 means exactly 1/10, not the nearest double. Output entries are strings.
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

## MNIST checkpoint experiment

With the sibling mnist-wsp checkout, its virtual environment, wsp_mnist.pt
and local MNIST test set, run from this directory

```sh
../mnist-wsp/.venv/bin/python experiments/mnist.py
```

The adapter supplies the Hardtanh identity as two hinges and reads the
nine biases from the checkpoint. It maps each unbiased convolution response
from [-4,4] to [0,1], checking the kernel L1 bound for normalized pixels.
It also splits the pyramid classifier into its 20 nonzero scalar terms.
Wλ lifts, recompiles and verifies these pieces under target/mnist/.
The adapter substitutes the compiled hinges and reconstructs the dense
head, checking every coefficient. Other operations stay in PyTorch.

On Apple MPS, both passes scored 9,707/10,000 with zero maximum absolute
difference across 100,000 final scores. The script checks exact numerical
agreement on the local backend. This is a partial round trip with a known
architecture, not recovery of the full model from the checkpoint alone.

## Edited MNIST fusion

Run the frozen edit from the repository root with the original sibling checkpoint.

```sh
../mnist-wsp/.venv/bin/python experiments/predict.py
```

For each branch, subtract each standardized class score from its branch
maximum to get a deficit d. Standardization over ten digits bounds d by 6.
The Wλ programs take d/6 and implement the following digit score, with
offsets ordered from 0 through 9.

```
score = -1.6 * min(d_pyramid, 1) - min(d_whitened, 1) + offset
offset = [6, -3, 5, 0, -4, 0, -2, 0, 3, 0] / 32
```

The unwhitened PCA weight is zero. The wrapper omits that branch and
returns ranking scores, not calibrated probabilities. The scalar penalty
curves are compiled by Wλ. PyTorch computes the deficits and combines
the curves with the offsets. The original checkpoint stays unchanged.

To repeat selection, run experiments/edit.py (capture streams), search.py
(select rules), and report.py (compile and evaluate) in that order using
the same interpreter and experiments/ directory. Outputs go to target/mnist.
The live runner uses the archived experiments/frozen files. Selection used
7,000 labeled training examples for candidate search and the next 3,000
for choosing the strategy, then refit on all 10,000. No gradient steps.
The original model was data-free. This edit uses supervised calibration.

On the separate 10,000 test images, 24 fixes and 9 regressions raised
accuracy from 97.07% to 97.22%. The frozen CSV contains all original
errors plus newly introduced errors, with zero-based image indices.
