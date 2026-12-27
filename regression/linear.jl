using Knet: Param, adam, value
using Random, Statistics

# Each column is one example. Predict a continuous target from one feature.
rng = MersenneTwister(42)
x = randn(rng, Float32, 1, 200)
y = 3f0 .* x .- 2f0 .+ 0.1f0 .* randn(rng, Float32, 1, 200)
train, test = 1:160, 161:200
w, b = Param(zeros(Float32, 1, 1)), Param(zeros(Float32, 1, 1))

predict(w, b, x) = w * x .+ b
mse(w, b, x, y) = mean(abs2, predict(w, b, x) - y)
batches = [(w, b, x[:, i:i+15], y[:, i:i+15]) for i in 1:16:160]
for _ in adam(mse, Iterators.flatten(Iterators.repeated(batches, 40)); lr=0.03)
end
println("Weight: ", only(value(w)), "  Bias: ", only(value(b)))
println("Held-out RMSE: ", sqrt(mse(value(w), value(b), x[:, test], y[:, test])))
