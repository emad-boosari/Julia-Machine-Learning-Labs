using Random, Statistics

function harder_regression_data(seed=2026)
    rng = MersenneTwister(seed)
    x = collect(range(-2.7, 2.7; length=320))
    signal = 2.1 .* sin.(1.7 .* x) .+ 0.28 .* x.^2 .- 0.55 .* x
    y = signal .+ (0.18 .+ 0.12 .* abs.(x)) .* randn(rng, length(x))
    indices = randperm(rng, length(x))
    return x, y, indices[1:240], indices[241:end]
end

function polynomial_features(x, degree)
    z = x ./ 2.7
    hcat((z.^power for power in 0:degree)...)
end

rmse(actual, predicted) = sqrt(mean(abs2, actual - predicted))
