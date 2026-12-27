using Knet: Param, adam, nll, accuracy, relu
using Random, Printf

# Use Array parameters so the examples run on the CPU.
function classifier(rng, nfeatures, architecture)
    if architecture == "linear"
        w = Param(0.01f0 .* randn(rng, Float32, 10, nfeatures))
        b = Param(zeros(Float32, 10, 1))
        return x -> w * x .+ b
    elseif architecture == "mlp"
        w1 = Param(sqrt(2f0 / nfeatures) .* randn(rng, Float32, 64, nfeatures))
        b1 = Param(zeros(Float32, 64, 1))
        w2 = Param(0.01f0 .* randn(rng, Float32, 10, 64))
        b2 = Param(zeros(Float32, 10, 1))
        return x -> w2 * relu.(w1 * x .+ b1) .+ b2
    end
    error("Choose linear or mlp")
end

function train_digits(xtrain, ytrain, xtest, ytest; epochs=5, architecture="linear")
    rng = MersenneTwister(42)
    model = classifier(rng, size(xtrain, 1), architecture)
    objective(x, y) = nll(model(x), y)
    # Shuffle each epoch and preserve the final, possibly smaller batch.
    batches = ((xtrain[:, i], ytrain[i]) for _ in 1:epochs
               for i in Iterators.partition(randperm(rng, length(ytrain)), 128))
    for _ in adam(objective, batches)
    end
    @printf("Train accuracy: %.2f%%\n", 100 * accuracy(model(xtrain), ytrain))
    @printf("Test accuracy:  %.2f%%\n", 100 * accuracy(model(xtest), ytest))
    return model
end

predict_digits(model, images) = [argmax(scores) for scores in eachcol(model(images))]
