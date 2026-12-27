# Display small SVG charts in Jupyter without adding a plotting dependency.
struct CourseFigure
    svg::String
end
Base.show(io::IO, ::MIME"image/svg+xml", figure::CourseFigure) = print(io, figure.svg)

function figure(width, height, title, draw)
    io = IOBuffer()
    println(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$width" height="$height" viewBox="0 0 $width $height" role="img" aria-label="$title">""")
    println(io, """<rect width="100%" height="100%" rx="12" fill="#f3f6fb"/>""")
    label(io, 20, 32, title; size=18)
    draw(io)
    println(io, "</svg>")
    CourseFigure(String(take!(io)))
end
figure(draw::Function, width, height, title) = figure(width, height, title, draw)

function label(io, x, y, text; color="#17263d", size=13, anchor="start")
    println(io, """<text x="$x" y="$y" fill="$color" font-family="system-ui,sans-serif" font-size="$size" text-anchor="$anchor">$text</text>""")
end

function regression_plot(x, y, train; test=1:0, fitted=nothing, curve=nothing)
    sx(v) = 64 + (v - minimum(x)) / (maximum(x) - minimum(x)) * 550
    ymin, ymax = extrema(y)
    if fitted !== nothing
        ymin = min(ymin, minimum(fitted))
        ymax = max(ymax, maximum(fitted))
    end
    if curve !== nothing
        ymin = min(ymin, minimum(last(curve)))
        ymax = max(ymax, maximum(last(curve)))
    end
    sy(v) = 309 - (v - ymin) / (ymax - ymin) * 230
    title = curve !== nothing ? "Fitted curve and held-out observations" :
            fitted !== nothing ? "Fitted line and held-out observations" : "Training observations"
    figure(650, 380, title) do io
        for t in range(ymin, ymax; length=5)
            p = sy(t)
            println(io, """<path d="M64 $p H614" stroke="#d3dfed"/>""")
            label(io, 58, p + 4, round(t; digits=1); anchor="end")
        end
        for t in range(minimum(x), maximum(x); length=5)
            label(io, sx(t), 328, round(t; digits=1); anchor="middle")
        end
        label(io, 22, 65, "Target y")
        label(io, 338, 348, "Input x"; anchor="middle")
        for (indices, color) in ((train, "#2764a5"), (test, "#af4819"))
            for i in indices
                println(io, """<circle cx="$(sx(x[i]))" cy="$(sy(y[i]))" r="3" fill="$color" fill-opacity="0.7"/>""")
            end
        end
        if fitted !== nothing
            lo, hi = argmin(x), argmax(x)
            println(io, """<line x1="$(sx(x[lo]))" y1="$(sy(fitted[lo]))" x2="$(sx(x[hi]))" y2="$(sy(fitted[hi]))" stroke="#18283e" stroke-width="2"/>""")
        end
        if curve !== nothing
            grid, predictions = curve
            points = join(("$(sx(a)),$(sy(b))" for (a, b) in zip(grid, predictions)), " ")
            println(io, """<polyline points="$points" fill="none" stroke="#18283e" stroke-width="2"/>""")
        end
        isempty(test) || label(io, 270, 369, "Orange: held-out data"; color="#af4819")
        if fitted !== nothing || curve !== nothing
            label(io, 465, 369, "Dark line: prediction")
        end
        label(io, 64, 369, "Blue: training data"; color="#2764a5")
    end
end

digit(index) = index == 10 ? 0 : index

function digit_gallery(x, labels, indices; predictions=nothing, title="A look at the input images")
    side = isqrt(size(x, 1))
    @assert side * side == size(x, 1)
    panel = 103
    scale = 76 / side
    figure(20 + panel * length(indices), 166, title) do io
        for (slot, i) in enumerate(indices)
            left = 20 + panel * (slot - 1)
            pixels = reshape(view(x, :, i), side, side)
            for column in 1:side, row in 1:side
                gray = round(Int, 255 * clamp(pixels[column, row], 0, 1))
                x0 = left + scale * (column - 1)
                y0 = 49 + scale * (row - 1)
                println(io, """<rect x="$x0" y="$y0" width="$(scale+0.03)" height="$(scale+0.03)" fill="rgb($gray,$gray,$gray)"/>""")
            end
            actual = digit(labels[i])
            if predictions === nothing
                label(io, left, 147, "Digit $actual")
            else
                guess = digit(predictions[i])
                color = actual == guess ? "#0d694b" : "#a2381a"
                label(io, left, 147, "True $actual | Pred $guess"; color, size=11)
            end
        end
    end
end

function accuracy_bars(labels, rows)
    figure(620, 56 + 46 * length(rows), "Held-out accuracy (0 to 100%)") do io
        for (i, (name, predictions)) in enumerate(rows)
            score = count(==(true), predictions .== labels) / length(labels)
            y = 44 + 46 * (i - 1)
            label(io, 20, y + 22, name)
            println(io, """<rect x="177" y="$y" width="370" height="28" rx="4" fill="#dbe5f1"/>""")
            println(io, """<rect x="177" y="$y" width="$(370 * score)" height="28" rx="4" fill="#2764a5"/>""")
            label(io, 556, y + 20, string(round(100 * score; digits=2), "%"); size=12)
        end
    end
end

function class_regions(x, y; predict=nothing, bounds=x)
    colors = ("#2566a4", "#ab4c20", "#147657")
    xmin, xmax = extrema(bounds[1, :])
    ymin, ymax = extrema(bounds[2, :])
    sx(v) = 50 + 520 * (v - xmin) / (xmax - xmin)
    sy(v) = 340 - 280 * (v - ymin) / (ymax - ymin)
    title = predict === nothing ? "Training points by class" : "Predicted regions and held-out points"
    figure(610, 394, title) do io
        if predict !== nothing
            xs = range(xmin, xmax; length=41)
            ys = range(ymin, ymax; length=33)
            for i in 1:40, j in 1:32
                cx, cy = (xs[i]+xs[i+1])/2, (ys[j]+ys[j+1])/2
                color = colors[only(predict(reshape([cx, cy], 2, 1)))]
                println(io, """<rect x="$(sx(xs[i]))" y="$(sy(ys[j+1]))" width="13.04" height="8.79" fill="$color" opacity="0.13"/>""")
            end
        end
        guesses = predict === nothing ? y : predict(x)
        for i in eachindex(y)
            border = guesses[i] == y[i] ? "white" : "#101b29"
            println(io, """<circle cx="$(sx(x[1,i]))" cy="$(sy(x[2,i]))" r="4" fill="$(colors[y[i]])" stroke="$border" stroke-width="1.3"/>""")
        end
        label(io, 50, 53, "Feature 2")
        label(io, 310, 357, "Feature 1"; anchor="middle")
        for i in 1:3
            label(io, 50 + 110 * (i-1), 381, "Class $i"; color=colors[i])
        end
        predict === nothing || label(io, 380, 381, "Dark outlines: mistakes")
    end
end
