using MLDatasets: MNIST
include("mnist.jl")

function full_split(split)
    data = MNIST(; split)
    # MLDatasets supplies normalized pixels and labels in 0:9.
    x = reshape(Float32.(data.features), 28 * 28, :)
    return x, replace(Int.(data.targets), 0 => 10)
end

xtrain, ytrain = full_split(:train)
xtest, ytest = full_split(:test)
architecture = isempty(ARGS) ? "mlp" : ARGS[1]
train_digits(xtrain, ytrain, xtest, ytest; architecture)
