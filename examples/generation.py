import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

with app.setup(hide_code=True):
    import json
    from pprint import pp

    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    import scipy.stats as stats
    from plotly.subplots import make_subplots
    from sklearn.decomposition import PCA
    from umap import UMAP

    import scisynth as sy
    from scisynth.testing.invariants import check_observation, observations_equal
    from scisynth.viz import plot, plot_observations

    from scisynth.latent.primatives import ellipse_mask, rectangle_mask, polygon_mask, voronoi_mask, apply_mask, flatten_masks, uniform_field, ternarize, gaussian_blur, interpolate, in_domain
    from scisynth.latent.primatives import majority_filter as cull

    def jank(source: sy.FieldLatent, resolution=(200,200)):
        in_domain(source.domain, resolution)
        return gaussian_blur(cull(ternarize(interpolate(source, resolution))),(3,3))

    def perturb(source: sy.FieldLatent, resolution=(200,200)):
        in_domain(source.domain, resolution)
        return cull(ternarize(gaussian_blur(interpolate(source, resolution), (3,3))))


@app.cell
def _():
    domain = sy.Domain.from_extents([(0, 100), (0, 50)], units=["mm", "mm"])
    generator = sy.GaussianField(domain, length_scale=1.5, amplitude=stats.uniform(0.5, 1.0))
    longGen = sy.GaussianField(domain, length_scale=5, amplitude=stats.uniform(0.25,1.0))
    simpleLatent = generator.realize(seed=17)
    newLatent = generator.realize(seed=27)

    noises = [generator.realize(seed=s) for s in range(100)]
    sounds = [longGen.realize(seed=s) for s in range(100)]

    fields = noises[0:3]
    correlation = [[1.0,.8,.0],[.8,1.0,.0],[.0,.0,1.0]]
    convolutedLatent = sy.Multichannel(*fields, corr=correlation)

    rectangleLatent = rectangle_mask(domain, (200,100), (50,25), (30,15))
    ellipseLatent = ellipse_mask(domain, (200,100), (50,25), (30,15), order=1)

    complicatedLatent = apply_mask(ellipseLatent, simpleLatent, newLatent)
    return domain, noises, sounds


@app.cell
def _():
    xBound,yBound = 150,60

    grid = sy.GridSampler(shape=(xBound,yBound))
    pnts = sy.PointSampler(n=xBound*yBound)
    return grid, pnts


@app.cell
def _(domain, grid, noises, pnts, sounds):
    # How convoluted?
    mickeyLeftEar = ellipse_mask(domain, (100,100),(25,35), (15,15))
    mickeyRightEar = ellipse_mask(domain, (100,100), (75,35), (15,15))
    mickeyFace = ellipse_mask(domain, (200,200), (50,25), (30,20))
    mickeyLeftEye = ellipse_mask(domain, (50,50), (35,30), (7,7),order=2)
    mickeyRightEye = ellipse_mask(domain, (50,50), (65, 30), (7,7), order=2)
    mickeySmile = rectangle_mask(domain, (100,50), (50,15), (25, 5), order=5)

    mickeyHead = flatten_masks([mickeyLeftEar, mickeyRightEar, mickeyFace])
    mickeyFace = flatten_masks([mickeyLeftEye, mickeyRightEye, mickeySmile])
    mickeyMask = flatten_masks([mickeyHead, mickeyFace], add=False)

    mickeyLatent = apply_mask(mickeyMask, noises[0], sounds[1])

    mo.vstack([
        mo.ui.plotly(grid.plot(mickeyMask)),
        mo.ui.plotly(grid.plot(mickeyLatent)),
        mo.ui.plotly(pnts.plot(mickeyLatent))
    ])
    return


@app.cell
def _(domain, grid, noises, pnts, sounds):
    ufoBase = ellipse_mask(domain, (200,200),(50,20), (30,8))
    ufoTop = ellipse_mask(domain, (200,200), (50,30), (20,15))
    ufoDots = [ellipse_mask(domain, (200,200), (x,y), (1.5,1.5))
    for (x,y) in [(25,20),(30,18),(35,16),(40,15),(45,15),(50,15),(55,15),(60,15),(65,16),(70,18),(75,20)]]
    ufoWindshield = ellipse_mask(domain, (200,200),(50,30),(17,12))
    ufoWindframe = ellipse_mask(domain, (100,100),(50,28),(17,5))

    ufoBackground = flatten_masks([ufoBase, ufoTop])
    ufoDotMask = flatten_masks([ufoDot for ufoDot in ufoDots])
    ufoWindow = flatten_masks([flatten_masks([ufoWindshield,ufoBase], add=False),ufoWindframe])
    ufoIsh = flatten_masks([ufoBackground, ufoDotMask], add=False)
    ufoMask = flatten_masks([ufoIsh,ufoWindow], add=False)

    ufoLightsLatent = apply_mask(ufoDotMask, noises[3], sounds[1])
    ufoWindshieldLatent = apply_mask(ufoWindow, sounds[0], ufoLightsLatent)
    ufoLatent = apply_mask(ufoMask, sounds[3], ufoWindshieldLatent)

    mo.vstack([
        mo.ui.plotly(grid.plot(ufoMask)),
        mo.ui.plotly(grid.plot(ufoLatent)),
        mo.ui.plotly(pnts.plot(ufoLatent))
    ])
    return


@app.cell
def _(domain, grid, noises, sounds):
    starPoints = [(20,10),(50,40),(80,10),(10,30),(90,30)]
    voronoiFields = [uniform_field(domain, (1,1), 2.3), uniform_field(domain, (1,1), -3.14), noises[2], noises[3], sounds[2]]

    fivePointStar = polygon_mask(domain, (200,200), starPoints)
    starLatent = apply_mask(fivePointStar, noises[2], sounds[3])

    voronoiStar = voronoi_mask(domain, (200,200), starPoints, voronoiFields)

    mo.vstack([
        mo.ui.plotly(grid.plot(fivePointStar)),
        mo.ui.plotly(grid.plot(starLatent)),
        mo.ui.plotly(grid.plot(voronoiStar))
    ])
    return (fivePointStar,)


@app.cell
def _(grid, sounds):
    sampled = ternarize(sounds[0], 0)
    resampled = ternarize(sounds[0], 1)
    reresampled = ternarize(sounds[0], 2)

    mo.vstack([
        mo.ui.plotly(grid.plot(sampled)),
        mo.ui.plotly(grid.plot(resampled)),
        mo.ui.plotly(grid.plot(reresampled))
    ])
    return


@app.cell
def _(fivePointStar, grid):
    blurryStar = gaussian_blur(fivePointStar,(3,3))
    sampledStar = ternarize(blurryStar)
    cleanedStar = cull(sampledStar, 1, 5)

    plots = [
        grid.plot(fivePointStar).update_layout(title="Polygon Drawing"),
        grid.plot(blurryStar).update_layout(title="Gaussian Blur"),
        grid.plot(sampledStar).update_layout(title="Stochiastic Ternarization"),
        grid.plot(cleanedStar).update_layout(title="Majority Sampled")
    ]

    plots = [plot.update_layout(
                            showlegend=False,
                            xaxis_visible=False,
                            yaxis_visible=False,
                            margin=dict(l=2, r=2, t=30, b=2),
                            height=360)
                        .update_traces(
                            marker_showscale=False,
                            selector={"type": "scatter"}
                        ) for plot in plots]

    plots = [mo.ui.plotly(plot) for plot in plots]

    mo.vstack([
        mo.hstack(plots[:2], widths="equal"),
        mo.hstack(plots[2:], widths="equal"),
    ])
    return


@app.cell
def _(domain, grid, noises):
    diamond = rectangle_mask(domain, (1000,1000), (25,20), (10,10), 1.0)
    noisy = noises[0] + noises[1] + noises[2] + noises[3] + noises[5]
    hotspots = jank(jank(noisy))


    mo.vstack([
        mo.ui.plotly(grid.plot(diamond)),
        mo.ui.plotly(grid.plot(hotspots))
    ])
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
