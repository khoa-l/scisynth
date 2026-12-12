from collections.abc import Callable, Sequence
from numpy.typing import NDArray
from scipy import ndimage

import numpy as np

from .fields import InterpolatedField
from .fields import AnalyticField
from .base import FieldLatent
from ..core.domain import Domain
from ..core._grid import as_shape
from ..core.rng import SeedLike, spawn_rngs



# Many checks need to be made to ensure data passed matches the domain specifications
def in_domain(
            domain: Domain,
            range: Sequence[float],
            name: str = "Points"
) -> NDArray[np.float64]:
      rs = np.asarray(range, dtype=np.float64)
      if (rs.shape != (domain.ndim,)):
            raise ValueError(f"{name} must contain exactly {domain.ndim} dimensions, found {rs.shape}.")
      return rs

# Suprisingly, there was not already a way to form a uniform field of a single value
def uniform_field(domain: Domain, value: float):
     return AnalyticField(
          lambda *vec: np.full_like(vec[0],
                                    value,
                                    dtype=np.float64),
          domain)

# Up- and Down-Sample source latent
def resample(
          source: FieldLatent,
          newResolution: Sequence[float]
) -> FieldLatent:
     #TODO: implement function
     # form shape with as_shape
     # define axes to use axis.ravel()
     # use np.meshgrid
     # form points with np.stack
     # pass points to source.evalute()
     # new InterpolatedField() preserves order, mode
     return source

# Note: current application method assumes single-channel data is being applied
# if a multi-channel latent is passed in, only the first channel will be used.
def apply_mask(
        mask: FieldLatent,
        inside: FieldLatent,
        background: FieldLatent
) -> AnalyticField:
    # Maybe naieve way of handling this, but it makes sense to me
    # Hopefully multiple applications of mask won't become too slow.
    def apply(*coords):
          points = np.column_stack(coords)
          m = np.asarray(mask.evaluate(points))[:,0]
          ins = np.asarray(inside.evaluate(points))[:,0]
          outs = np.asarray(background.evaluate(points))[:,0]
          return m * ins + (1 - m) * outs

    return AnalyticField(apply, mask.domain)

# Directly apply multiple masks, with first mask on top and last mask on bottom
def apply_masks(
          masks: Sequence[FieldLatent],
          insides: Sequence[FieldLatent],
          background: FieldLatent
) -> AnalyticField:
    if len(masks) == 0:
        raise ValueError("Must pass at least one mask.")
    if (len(insides) < len(masks)):
        raise ValueError(f"Passed {len(masks)} masks, but only {len(insides)} latents to apply.")
    composite = apply_mask(masks[-1], insides[-1], background)
    for mask,inside in zip(masks[-2::-1],insides[-2::-1]):
        composite = apply_mask(mask, inside, composite)
    return composite

# Make many masks one mask
def flatten_masks(
            masks: Sequence[FieldLatent],
            add: bool = True
) -> AnalyticField:
        if not masks or len(masks) < 2:
            raise ValueError("Cannot flatten mask[s]: Too few mask objects provided.")
        domain = masks[0].domain
        for mask in masks:
              if mask.domain != domain:
                    raise ValueError("Masks must share a common domain.")

        def combine(*coords):
                points = np.column_stack(coords)
                combined = []

                for mask in masks:
                    # If multichannel mask passed, use only first channel
                    combined.append(np.asarray(mask.evaluate(points))[:,0])

                result = combined[0]
                for vals in combined[1:]:
                      result = np.maximum(result, vals) if add else result * (1-vals)
                return result

        return AnalyticField(combine, domain)

# Note: currently hard-coded to 2D fields, will expand to 3- or 4D later.
# Error checking happens external to this function, assume passed parameters are well formed
def binary_shape_field(
       domain: Domain,
       resolution: Sequence[float],
       contains: Callable[[np.ndarray, np.ndarray], np.ndarray],
       order: int =0
) -> InterpolatedField:
    shape = as_shape(resolution, 2, "resolution")
    # This comprehension is confusing to me
    # startPoint + step * (range) / stepSize
    # for {number of requested samples (resolution)}
    # results in 1D array of coordinates
    axes = [
          low + np.arange(n) * (high - low) / n
          for (low, high), n in zip(domain.extents, shape, strict=True)]
    # transform 1D array into 2D array
    # Note: this is another hard-coded 2D process, can generalize later
    x,y = np.meshgrid(*axes, indexing="ij")
    # Finally produce the mask by checking sampled array against the passed comparison 'contains'
    values = contains(x,y).astype(np.float64)

    return InterpolatedField(values, domain, order)

# Draw an ellipse using 1-hots
def ellipse_mask(
        domain: Domain,                 # Domain must match dimensions passed
        resolution: Sequence[float],    # to the resolution, center, and radii
        center: Sequence[float],        # of the ellipse mask
        radii: Sequence[float],
        rotation: float =0,             # rotation not implemented yet
        order: int =0                   # assume masks are hard boundries unless specified
) -> InterpolatedField:
    res = in_domain(domain, resolution, "Resolution")
    cent = in_domain(domain, center, "Center")
    rad = in_domain(domain, radii, "Radii")
    # Temporary hard-coding to 2D
    if domain.ndim != 2:
        raise ValueError("Unimplemented feature: only working with 2D arrays at the moment.")
    # In future, res, cent, and rad will be used. For temporary hard-coding,
    # Sequences are easier to map
    cx, cy = center
    rx, ry = radii
    contains = lambda x, y: ((x-cx)/rx)**2 + ((y-cy)/ry)**2 <= 1

    return binary_shape_field(domain, resolution, contains, order=order)

# Simple rectangular shape
# Possibly add rotation in the future?
def rectangle_mask(
            domain: Domain,
            resolution: Sequence[float],
            center: Sequence[float],
            dimensions: Sequence[float],
            order: int =0
) -> InterpolatedField:
    res = in_domain(domain, resolution, "Resolution")
    cent = in_domain(domain, center, "Center")
    dims = in_domain(domain, dimensions, "Dimensions")
    # Temporary hard-coding to 2D
    if domain.ndim != 2:
        raise ValueError("Unimplemented feature: only working with 2D arrays at the moment.")
    # In future, res, cent, and dims will be used. For temporary hard-coding,
    # Sequences are easier to map
    cx, cy = center
    w, h = dimensions
    contains = lambda x,y: (np.abs(x-cx) <= w/2) & (np.abs(y-cy) <= h/2)

    return binary_shape_field(domain, resolution, contains, order=order)

# Take a passed path of points in domain, close the end to the start, and call it a polygon
def polygon_mask(
            domain: Domain,
            resolution: Sequence[float],
            unclosed_path: Sequence[Sequence[float]],
            silhouette: bool = False,
            order: int =0
) -> InterpolatedField:
    res = in_domain(domain, resolution, "Resolution")
    path = np.asarray([in_domain(domain, pathPoint, "Path Points")
             for pathPoint in unclosed_path])

    # Temporary hard-coding to 2D
    if domain.ndim != 2:
        raise ValueError("Unimplemented feature: only working with 2D arrays at the moment.")

    def contains(x,y):
         # After errors with "inside: bool = false", I copied this definition of inside
         # Still not sure I understand why it needs to be a mask to function...
         inside = np.zeros(np.broadcast(x,y).shape, dtype=bool)

         for i in range(len(path)):
              x1, y1 = path[i]
              x2, y2 = path[(i+1) % len(path)]
              if y1 == y2: # horizontal line cannot cross horizontal 'ray'
                   continue

              crosses = (y1 > y) != (y2 > y)
              x_at_y = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
              inside ^= crosses & (x < x_at_y)

         return inside

    return binary_shape_field(domain, resolution, contains, order)

# Turn a set of points into a voronoi diagram.
# If associated latents are passed, apply to each point's area
def voronoi_mask(
          domain: Domain,
          resolution: Sequence[float],
          voronoiPoints: Sequence[Sequence[float]],
          voronoiLatents: Sequence[FieldLatent] | None = None,
          order: int =0
) -> AnalyticField:
    res = in_domain(domain, resolution, "Resolution")
    points = np.asarray([in_domain(domain, voronoiPoint, "Voronoi Points")
             for voronoiPoint in voronoiPoints])
    if len(points) < 2:
         raise ValueError("Due to implementation constraints, voronoi diagrams must be constructed with at least 2 points.")
    if (voronoiLatents):
         values = voronoiLatents
         for latent in values:
              if latent.domain is not domain:
                   raise ValueError("Passed Latent fields must share a domain with resulting voronoi diagram.")
    else:
         values = np.linspace(0,1, len(points))
    if (len(values) != len(points)):
        raise ValueError(f"Voronoi Diagrams require a latent for every position. Passed {len(points)} positions but {len(values)} latents.")

    # Temporary hard-coding to 2D
    if domain.ndim != 2:
        raise ValueError("Unimplemented feature: only working with 2D arrays at the moment.")

    # Create AnalyticFields for each 'cell', apply their value, then flatten into diagram
    def in_cell(cellIndex):
        def value_of_point(x, y):
            distances = np.stack([((x-ix)**2 + (y-iy)**2) for (ix,iy) in points], axis=0)
            belongsTo = np.argmin(distances, axis=0)
            return np.where(belongsTo == cellIndex, 1 if voronoiLatents else values[cellIndex], 0.0)
        return value_of_point
    cells= [binary_shape_field(domain, resolution, in_cell(i), order) for i in range(len(points))]

    if (voronoiLatents):
         bg = uniform_field(domain, 0.0)
         return apply_masks(cells, voronoiLatents, bg)
    else:
         return flatten_masks(cells)

# shearDirection: true = positive section moves
#                 false = negative section moves
#                 None (default) = both sections move by half
def shear_and_shift(
          source: FieldLatent,
          shearLine: Sequence[Sequence[float]],
          shearVector: Sequence[float],
          shearDirection: bool | None = None,
          order: int =0
) -> AnalyticField:
     #TODO: implement the function
     # extend first 2 and last 2 points to domain boundry
     # choose upper left point and either lower left or upper right as second
     # form two separate fields with apply_mask
     # apply coordinate shift based on shearDirection to both masks and new fields
     # mesh result back together with apply_masks
     return uniform_field(source.domain, 1.0)

# Implimentation Limitation:
# without a refactor, can only apply gaussian blurs to InterpolatedFields
# this can be expanded later, but for now will be limited to IFs specifically
def gaussian_blur(
          source: InterpolatedField,
          sigma: Sequence[float],
          truncate: float = 4.0
) -> InterpolatedField:
     s = in_domain(source.domain, sigma, "Sigma")
     return InterpolatedField(
          ndimage.gaussian_filter(source.values, s, order=0, truncate=truncate),
          source.domain, 1, source.mode
     )

# Stocastic Ternarization:
# samples distrobution of normalized values into one of [min,0,max]
# takes either rng object, or seed value, defaulting to seed = 0
def ternarize(
          source: InterpolatedField,
          rng: np.random.Generator | SeedLike = 0
) -> InterpolatedField:
     max_value,min_value = np.max(source.values), np.min(source.values)
     extremes = np.where(source.values < 0, min_value, max_value)
     normalized = np.zeros_like(source.values, dtype=np.float64)
     neg, pos = (source.values < 0), (source.values > 0)
     normalized[neg] = - source.values[neg] / min_value
     normalized[pos] = source.values[pos] / max_value
     if not isinstance(rng, np.random.Generator):
        rng = spawn_rngs(rng, 1)[0]
     sample = rng.random(source.values.shape)
     ternarized = np.where(sample < np.abs(normalized), extremes, 0.0)
     return InterpolatedField(ternarized, source.domain, order=0, mode=source.mode)

# Smooths source field by matching to nearby neighbors
# threshold counts number of 3x3 neighbors required to change the point
def majority_filter(
          source: InterpolatedField,
          radius: int = 1,
          threshold: int = 6
) -> InterpolatedField:
     if not (1 <= radius <= 5):
          raise ValueError("Radii must be reasonable in size: [1-5]")
     diameter = 2*radius + 1
     center_index = diameter**2 // 2
     if not ((diameter**2)/2 < threshold <= (diameter**2-1)):
          raise ValueError("Threshold passed must be more than half, and less that all sampled values.")
     padded = np.pad(
          source.values,
          pad_width=radius,
          constant_values=np.nan
     )
     filters = np.lib.stride_tricks.sliding_window_view(
          padded,
          (2*radius+1, 2*radius+1)
     )
     flt = filters.reshape((*filters.shape[:-2], -1))
     centerless = np.concatenate((flt[..., :center_index], flt[..., center_index+1:]),-1)
     # Ahead lie dragons
     # Also known as AI-assisted syntax
     # Because I would never attempt to use array slicing in the following way
     # Black Magic: array[..., :, None] == array[..., None, :]
     #  -> apparently broadcasts each neighbor against eachother creating a full table
     matches = centerless[..., :, None] == centerless[..., None, :]
     totals = matches.sum(axis=-1)
     similarity = totals.max(axis=-1)
     candidate = np.take_along_axis(
          centerless,
          totals.argmax(axis=-1)[..., None],
          axis=-1
     )[..., 0]
     return InterpolatedField(
          np.where(similarity >= threshold, candidate, source.values),
          source.domain,
          source.order,
          source.mode
     )

#TODO: Post-Processing:
# Shear and Shift
#  - Polygon partitioning
# Resampling - Stochastic Ternarization
# Gaussian Blur - oops all scipy
# ?Localized Variances? - Majority Sampling!

#TODO: redefine 'flatten_masks' to allow combination options (max, min, avg, etc.)?

#TODO: Documentation and Gallery      