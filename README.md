# Julia Machine Learning Labs

Learn Julia and neural networks together. Start with arrays and broadcasting, build a perceptron, and write and verify a complete backward pass. The Knet track adapts machine-learning work from my postdoctoral research into teaching examples. The notebooks include executed cells, plots, and exercises, and all examples run on a CPU.

## Track 1 · Julia from Scratch

These lessons use Julia's standard library and local visualization code. They were run on Julia 1.12.4. Use a Julia Jupyter kernel to open them, or read the saved results on GitHub.

| Lesson | What you build |
| --- | --- |
| [1. Julia for machine learning](julia-from-scratch/01-julia-for-machine-learning.ipynb) | Compare indexing, broadcasting, and matrix multiplication with Python and NumPy. |
| [2. A perceptron](julia-from-scratch/02-perceptron.ipynb) | Train a single neuron to solve AND and OR. Plot its boundaries and see why XOR requires more. |
| [3. Gradients and gradient descent](julia-from-scratch/03-gradients-and-gradient-descent.ipynb) | Derive a squared-error gradient, verify it by finite differences, and fit a weight. |
| [4. Backpropagation and XOR](julia-from-scratch/04-backpropagation-xor.ipynb) | Derive and verify the gradients of a two-layer network, then train it to solve XOR. |
| [5. Nonlinear regression](julia-from-scratch/05-nonlinear-regression.ipynb) | Compare a straight line and a degree-five polynomial on noisy, curved data. |
| [6. Softmax classification](julia-from-scratch/06-softmax-classification.ipynb) | Write the gradients for a three-class classifier and plot its decision regions. |

## Bridge lab · AutoGrad.jl

[From hand-written backpropagation to AutoGrad.jl](autograd/01-autograd-xor.ipynb) reuses the XOR network from lesson four. It checks automatic derivatives against the manual gradients, then trains with a hand-written update loop. The standalone AutoGrad project was tested with AutoGrad 1.2.5 on Julia 1.12.4 and does not require Knet. The notebook activates its own project. To install the pinned dependencies ahead of time, run from the repository root:

```sh
julia --project=autograd -e "using Pkg; Pkg.instantiate()"
```

## Track 2 · Knet

| Lesson | What you build |
| --- | --- |
| [Linear regression](knet/notebooks/01-linear-regression.ipynb) | Fit a slope and intercept with Adam and inspect the held-out residuals. |
| [Reduced 7×7 MNIST](knet/notebooks/02-reduced-mnist.ipynb) | Compare a linear classifier with a one-hidden-layer network on the same research split. |
| [Standard 28×28 MNIST](knet/notebooks/03-standard-mnist.ipynb) | Train the fully connected network with 784 features per image. |
| [Nonlinear regression](knet/notebooks/04-nonlinear-regression.ipynb) | Revisit the Pure Julia data and features, then train with Knet's automatic differentiation and Adam. |

### What Knet saves you

In the Pure Julia classifier, you compute the weight and bias gradients explicitly. In the Knet track, you write the prediction and loss, and Knet computes the gradients and applies Adam updates. That makes it easier to change a loss or add a layer. In the paired regression lessons, Julia's direct least-squares solve is a natural fit for squared error, while Knet illustrates a training loop you can reuse with other differentiable losses. The notebooks compare implementation effort and predictive results. They do not benchmark runtime.

## Run locally

Clone the repository and open Jupyter from the repository root. Start a Julia REPL and install IJulia if your Julia version does not already have a Jupyter kernel.

```julia
import Pkg
Pkg.add("IJulia")
using IJulia
```

Select your Julia kernel for the Julia from Scratch track. No machine-learning packages are required for those lessons.

### Install Knet for this course

Use [Julia 1.8.5](https://julialang.org/downloads/oldreleases/) for the Knet track. The pinned project installs Knet 1.4.10, JLD2, MLDatasets, and their dependencies. Knet's legacy CUDA dependencies could not be resolved with Julia 1.12, even for these CPU exercises.

From the repository root, using the Julia 1.8.5 executable:

```sh
julia --project=knet -e "using Pkg; Pkg.instantiate()"
```

To register the matching Jupyter kernel, start the Julia 1.8.5 REPL without activating the course project and run:

```julia
import Pkg
Pkg.activate()
Pkg.add("IJulia")
using IJulia
IJulia.installkernel("Julia Knet", "--project=@."; specname="julia-knet-1.8")
```

For a standalone Knet project on Julia 1.8.5, run `Pkg.activate("my-knet-project")` and `Pkg.add(Pkg.PackageSpec(name="Knet", version="1.4.10"))` after importing Pkg. See the [official Knet installation guide](https://denizyuret.github.io/Knet.jl/latest/install/) and [Deniz Yuret and collaborators' Knet tutorial](https://denizyuret.github.io/Knet.jl/stable/tutorial/).

### Run the Knet scripts

```sh
julia --project=knet knet/regression/linear.jl
julia --project=knet knet/classification/reduced_mnist.jl "/path/to/mnist7x7.jld2" linear
julia --project=knet knet/classification/reduced_mnist.jl "/path/to/mnist7x7.jld2" mlp
julia --project=knet knet/classification/full_mnist.jl mlp
```

The reduced dataset file is local to the original project. To run that notebook, supply a JLD2 file with 49 features per image and arrays named `xtrn`, `ytrn`, `xtst`, and `ytst`. Standard MNIST is downloaded by MLDatasets on first use and may prompt for consent.

## Verified CPU results

| Lesson | Held-out result |
| --- | ---: |
| Knet linear regression | 0.112 RMSE |
| Knet reduced MNIST, linear classifier | 86.67% accuracy |
| Knet reduced MNIST, fully connected network | 91.31% accuracy |
| Knet standard MNIST, fully connected network | 95.99% accuracy |
| Pure Julia nonlinear regression, straight line | 1.610 RMSE |
| Pure Julia nonlinear regression, degree five | 0.396 RMSE |
| Knet nonlinear regression, degree five with Adam | 0.347 RMSE |
| Pure Julia softmax classification | 89.52% accuracy |
