# Machine Learning with Julia and Knet

A short introductory course based on machine-learning experiments from my postdoctoral research. The lessons use ordinary Julia arrays and run on a CPU.

## Install Julia and Knet

Use Julia 1.8.5 for this project. Knet 1.4 has legacy CUDA dependencies that could not be resolved on Julia 1.12, even for CPU examples. The checked-in manifest pins Knet 1.4.10, JLD2 0.4.55, MLDatasets 0.7.22, and their dependencies. Install [Julia 1.8.5](https://julialang.org/downloads/oldreleases/) and run from the repository root.

From a fresh checkout, this command installs Knet and the other course packages at the versions recorded in the manifest. Use this method for the notebooks.

```sh
julia --project=. -e "using Pkg; Pkg.instantiate()"
```

To install Knet 1.4.10 for a different project, start Julia 1.8.5 and enter these commands in the Julia REPL. Julia creates the project at the path you supply to activate.

```julia
import Pkg
Pkg.activate("my-knet-project")
Pkg.add(Pkg.PackageSpec(name="Knet", version="1.4.10"))
using Knet
```

See the [official Knet installation guide](https://denizyuret.github.io/Knet.jl/latest/install/) for more details.

## Jupyter notebooks

1. [Linear regression](notebooks/01-linear-regression.ipynb)
2. [Reduced 7×7 MNIST](notebooks/02-reduced-mnist.ipynb)
3. [Standard MNIST](notebooks/03-standard-mnist.ipynb)

The notebooks include saved outputs from real runs. You can browse the input images, fitted regression line, test accuracy charts, and examples of correct and incorrect digit predictions directly on GitHub.

To run the notebooks, start Julia 1.8.5 outside the course environment and register its Jupyter kernel once.

```julia
import Pkg
Pkg.activate()
Pkg.add("IJulia")
using IJulia
IJulia.installkernel("Julia Knet", "--project=@."; specname="julia-knet-1.8")
```

Open the notebooks from this checkout in Jupyter. Each notebook activates the course project in its first code cell.

## 1. Predict a number with linear regression

```sh
julia --project=. regression/linear.jl
```

The exercise generates data from **y = 3x − 2 + noise**. The weight controls the slope and the bias controls the intercept. We fit both with Adam by minimizing the mean squared error on 160 examples. The last 40 are held out. The script prints their root mean squared error, which is in the same units as the target.

**Try it:** Increase the noise and see what happens to the fitted slope and the test error.

## 2. Classify 7×7 handwritten digits

```sh
julia --project=. classification/reduced_mnist.jl "/path/to/mnist7x7.jld2" linear
julia --project=. classification/reduced_mnist.jl "/path/to/mnist7x7.jld2" mlp
```

The reduced dataset stores 60,000 training images and 10,000 test images with pixels scaled to [0, 1]. Each column holds 49 features. The JLD2 file contains four arrays named xtrn, ytrn, xtst, and ytst. Supply your own copy of this research data file.

The linear model assigns ten scores to each image. The MLP adds a 64-unit hidden layer and a ReLU activation, allowing nonlinear decision boundaries. Knet's negative log-likelihood uses the raw scores and a class index. Row 10 represents digit zero, following the original notebook's convention. Adam processes shuffled batches of up to 128 examples, and the script reports train and test accuracy separately.

**Try it:** Compare the linear model and the MLP on the same split. Explain why the two models can have different gaps between training and test accuracy.

## 3. Repeat with standard MNIST

```sh
julia --project=. classification/full_mnist.jl mlp
```

MLDatasets fetches standard MNIST on first use and may prompt for download consent. This version uses 784 input features per image and reuses the same model and training loop. Compare results with the 49-feature version to see how downsampling affects classification. Use the training set for experiments and reserve the test split for final evaluation.

## Results from the CPU runs

| Lesson | Held-out result |
| --- | ---: |
| Synthetic linear regression | 0.112 RMSE |
| 7×7 MNIST, linear classifier | 86.67% accuracy |
| 7×7 MNIST, fully connected network | 91.31% accuracy |
| 28×28 MNIST, fully connected network | 95.99% accuracy |

The classifiers trained for five epochs each. The 7×7 results use the original project data file.

## Further reading

- [Deniz Yuret and collaborators' Knet tutorial](https://denizyuret.github.io/Knet.jl/stable/tutorial/)
- [Knet.jl source and documentation](https://github.com/denizyuret/Knet.jl)
