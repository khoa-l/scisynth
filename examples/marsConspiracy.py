import marimo

__generated_with = "0.25.2"
app = marimo.App()

with app.setup(hide_code=True):
    import marimo as mo
    import numpy as np
    import scipy.stats as stats

    import scisynth as sy
    from scisynth.viz import plot, plot_observations
    from scisynth.core.rng import spawn_rngs

    from scisynth.latent.primatives import in_domain, gaussian_blur, majority_filter, ternarize, interpolate
    from scisynth.latent.primatives import apply_mask, apply_masks, flatten_masks, uniform_field, rectangle_mask
    from scisynth.latent.primatives import voronoi_mask, truncate

    xBound,yBound = 150,60
    grid = sy.GridSampler(shape=(xBound,yBound))
    pnts = sy.PointSampler(n=xBound*yBound)

    domain = sy.Domain.from_extents([(0, 100), (0, 50)], units=["mm", "mm"])
    resolution = (xBound, yBound)
    generator = sy.GaussianField(domain, length_scale=1.5, amplitude=stats.uniform(0.5, 1.0))
    longGen = sy.GaussianField(domain, length_scale=5, amplitude=stats.uniform(0.15,0.3))
    noises = [generator.realize(seed=s) for s in range(100)]
    sounds = [longGen.realize(seed=s) for s in range(100)]
    rng = spawn_rngs(17, 1)[0]

    def jank(source: sy.FieldLatent, resolution=resolution):
        in_domain(source.domain, resolution)
        return gaussian_blur(
            majority_filter(
                ternarize(
                    interpolate(source, resolution), rng
                )
            ),(2,2)
        )

    def perturb(source: sy.FieldLatent, resolution=resolution):
        in_domain(source.domain, resolution)
        return majority_filter(
            ternarize(
                gaussian_blur(
                    interpolate(source, resolution), 
                    (8,8)
                ), rng
            ), 1, 7
        )

    def simple_plot(latent, title=None):
        graph = grid.plot(latent)
        graph.update_layout(
            title=title,
            showlegend=False,
            xaxis_visible=False,
            yaxis_visible=False,
            margin=dict(l=2, r=2, t=30, b=2),
            height=360,
            width=450
        )
        graph.update_traces(
            marker_showscale=False,
            selector={"type": "scatter"}
        )
        return mo.ui.plotly(graph)


@app.cell
def _():
    ###################
      # Form the space: #
    ###################
    # 100x50 area
    # two rectangles:
    # - c:40,20, d:70,20
    # - c:80,30, d:30,25, r:1rad
    # insides: 'hotspot' noise
    # outside: variable sound
    # standard resolution: (200,200)
    res = (500,500)

    rect1 = rectangle_mask(
    domain,
    res,
    (40,20),
    (65,16)
      )
    rect2 = rectangle_mask(
    domain,
    res,
    (80,30),
    (20,25),
    0.8
      )
    # Mess them up
    rect1ish = rect1
    for i in range(8):
      rect1ish = perturb(rect1ish, res)
    rect1ish = majority_filter(rect1ish, 3, 40)
    rect1ish = majority_filter(rect1ish, 2, 20)
    rect1ish = majority_filter(rect1ish)

    rect2ish = rect2
    for i in range(8):
      rect2ish = perturb(rect2ish, res)
    rect2ish = majority_filter(rect2ish, 3, 40)
    rect2ish = majority_filter(rect2ish, 2, 20)
    rect2ish = majority_filter(rect2ish)

    rawSample = flatten_masks([rect1, rect2])
    sample = flatten_masks([rect1ish, rect2ish])

    ##################
    # Form the noise #
    ##################
    empty = uniform_field(domain, res, 0.0)
    Gnothing = sy.GaussianField(domain, length_scale=10.0, amplitude=stats.uniform(0.2, 0.2))
    Gcloud = sy.GaussianField(domain, length_scale=2.5, amplitude=stats.uniform(0.5, 1.0))
    Gcluster = sy.GaussianField(domain, length_scale=2.0, amplitude=stats.uniform(0.5, 3.0))
    Gpip = sy.GaussianField(domain, length_scale=0.1, amplitude=stats.uniform(2.0, 1.0))
    # Pick your favorite number
    seed = 17
    weather = Gcloud.realize(seed - 1)
    cloudBand = [0.5,1.7]
    underClouds = truncate(truncate(weather, cloudBand[1], False, False), cloudBand[0], True, True)
    aboveClouds = interpolate(flatten_masks([
    truncate(weather, cloudBand[1], True, True),
    truncate(weather, cloudBand[0], False, True)]), res)
    cosmicBackgroundRadiation = Gnothing.realize(seed)
    angryPips = apply_mask(
    underClouds,
    truncate(Gpip.realize(seed), 3.0),
    cosmicBackgroundRadiation
    )
    highSpots = apply_mask(
    aboveClouds,
    Gcluster.realize(seed),
    truncate(Gcloud.realize(seed), 0.6, False)
    )
    highSpots = interpolate(highSpots + uniform_field(domain, res, 3.0), res)

    combination = interpolate(flatten_masks([highSpots, angryPips]), res)
    hotspots = interpolate(gaussian_blur(combination, (3,3)) + uniform_field(domain, res, 2.0), res)

    radiation = sum(sounds[1:5], sounds[0])
    background = interpolate(jank(radiation) + uniform_field(domain, res, -1.0), res)

    # Apply the fields
    field = apply_mask(gaussian_blur(interpolate(sample, res), (3,3)), hotspots, background)
    raw = apply_mask(rawSample, hotspots, background)

    # Apply localized degredation with voronoization
    bounds = np.asarray(domain.extents)
    xy = rng.uniform(bounds[:, 0], bounds[:, 1], size=(50,2))
    voronoiFields = [raw, field] *25
    rng.shuffle(voronoiFields)
    vField = voronoi_mask(domain, res, xy.tolist(), voronoiFields)

    mo.vstack([
    mo.hstack([
      simple_plot(apply_mask(rawSample,highSpots, empty), "High Spots"),
      simple_plot(apply_mask(rawSample, angryPips, empty), "Angry Pips")
    ]),
    mo.hstack([
      simple_plot(apply_mask(rawSample, aboveClouds, empty), "Top Mask"),
      simple_plot(apply_mask(rawSample, underClouds, empty), "Bottom Mask")
    ]),
    mo.vstack([
      mo.ui.plotly(grid.plot(raw)),
      mo.ui.plotly(grid.plot(field)),
      mo.ui.plotly(grid.plot(vField))
    ])
    ])
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
