using JLD2: load
include("mnist.jl")

function reduced_split(data, images, labels)
    x = Float32.(data[images])
    y = Int.(vec(data[labels]))
    size(x) == (49, length(y)) || error("Expected one 7x7 image per column")
    all(isfinite, x) || error("Pixels must be finite")
    all(v -> 0 <= v <= 10, y) || error("Unexpected digit label")
    # The source notebook uses row 10 for digit zero.
    return x, replace(y, 0 => 10)
end

isempty(ARGS) && error("Pass the path to mnist7x7.jld2")
data = load(ARGS[1])
xtrain, ytrain = reduced_split(data, "xtrn", "ytrn")
xtest, ytest = reduced_split(data, "xtst", "ytst")
architecture = length(ARGS) > 1 ? ARGS[2] : "linear"
train_digits(xtrain, ytrain, xtest, ytest; architecture)
