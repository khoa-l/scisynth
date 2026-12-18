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

def in_domain(
          domain: Domain,
          range: Sequence[float],
          name: str = "Points"
) -> NDArray[np.float64]:
     """Converts the provided sequence to an NDArray.

     Converts both Sequence -> NDArray and float -> np.float64 while checking
     that the array's dimension matches domain.ndim.

     Parameters
     ----------
     domain : Domain
          Domain to match the provided sequence against.
     range : Sequence[float]
          Any sequence of vectors of domain.ndim length
     name : str
          Descriptive name of passed array, used in error message creation.

     Returns
     -------
     NDArray[np.float64]
          A numpy array of vectors of ndim, ready to be processed in bulk.

     Raises
     ------
     ValueError
          Raises an error when the vectors' dimension doesn't match the domain's.
          Error provides both expected and found domains, as well as the passed
          'name' of the array.
     """
      
     rs = np.asarray(range, dtype=np.float64)
     if (rs.shape != (domain.ndim,)):
          raise ValueError(f"{name} must contain exactly {domain.ndim} dimensions, found {rs.shape}.")
     return rs

def uniform_field(
          domain: Domain,
          resolution: Sequence[float],
          value: float
     ) -> InterpolatedField:
     """Creates a simple uniform field of provided resolution.
               
     Uses provided Domain and resolution to create an array of values, and
     returns that array in the form of an InterpolatedField.
     
     Parameters
     ----------
     domain : Domain
          Domain to create the new field within.
     resolution : Sequence[float]
          Sampling grid resolution of new field.
     value : float
          Single float value to fill the new field with.
     
     Returns
     -------
     InterpolatedField
          Simple uniform field of 'value' within the provided domain.
     
     Raises
     ------
     ValueError
          Raises an error when the vectors' dimension doesn't match the domain's.
          Error provides both expected and found domains, as well as the passed
          'name' of the array.
     """

     res = in_domain(domain, resolution, "Resolution")
     return InterpolatedField(
        np.full(
               as_shape(
                    res,
                    domain.ndim,
                    "field"
               ),
               value,
               np.float64
          ),
          domain
    )

def resample(
          source: InterpolatedField,
          newResolution: Sequence[float]
) -> InterpolatedField:
     """Resamples provided field at the requested new resolution.
               
     Takes the provided InterpolatedField and transforms the array
     into the shape of the newResolution, returning the new field
     without modifying the source.
     
     Parameters
     ----------
     source : InterpolatedField
          Source field with established resolution.
     newResolution : Sequence[float]
          New resolution to resample into, matching the source.domain.ndim.
     
     Returns
     -------
     InterpolatedField
          Source data resampled into the newResolution size.
     
     Raises
     ------
     ValueError
          Raises an error when the vectors' dimension doesn't match the domain's.
          Error provides both expected and found domains, as well as the passed
          'name' of the array.
     """
     #TODO: implement function
     # form shape with as_shape
     # define axes to use axis.ravel()
     # use np.meshgrid
     # form points with np.stack
     # pass points to source.evalute()
     # new InterpolatedField() preserves order, mode
     return source

def interpolate(
          source: FieldLatent,
          resolution: Sequence[float]
) -> InterpolatedField:
     """Creates a sampled field using the provided source field.
               
     Samples the source field at requested resolution using source.evaluate()
     and stores the result in an InterpolatedField value array.
     
     Parameters
     ----------
     source : FieldLatent
          Any FieldLatent that implements the .evaluate() function.
     resolution : Sequence[float]
          Sampling grid resolution of new field.
     
     Returns
     -------
     InterpolatedField
          Sampled form of the source field at the requested resolution.
     
     Raises
     ------
     ValueError
          Raises an error when the vectors' dimension doesn't match the domain's.
          Error provides both expected and found domains, as well as the passed
          'name' of the array.
     """
     d = source.domain
     in_domain(d, resolution)
     if (isinstance(source, InterpolatedField)):
          # Resample to requested size
          return resample(source, resolution)
     # Produce values from the AnalyticField, pass that to InterpolatedField constructor
     shape = as_shape(resolution, d.ndim, "Resolution")
     axes = [
          lo + np.arange(n) * (hi - lo) / n
          for (lo, hi), n in zip(d.extents, shape, strict=True)
     ]
     points = np.stack(
          np.meshgrid(*axes, indexing="ij"), axis=-1
     ).reshape(-1, d.ndim)
     values = source.evaluate(points)[:, 0].reshape(shape)
     return InterpolatedField(values, d)

def truncate(
          source: InterpolatedField,
          pivot: float,
          keepHigh: bool =True,
          justMask: bool =False
) -> InterpolatedField:
     """Filters source field by provided pivot value.
               
     Filters source field by pivot value by either keeping the
     high values (keepHigh=True) or the low values. Can return
     1-hot mask of kept values if requested instead.
     
     Parameters
     ----------
     source : InterpolatedField
          Field array of descrete values to filter against.
     pivot : float
          Value to use as pivot for the filter.
     keepHigh : bool, default=True
          Toggle to determine which side of filter is kept.
     justMask : bool, default=False
          Toggle to return simple 1-hot mask instead of filtered field.
     
     Returns
     -------
     InterpolatedField
          Field containing either the filtered source, or a 1-hot mask.
     """
     maskVals = (
          source.values >= pivot
          if keepHigh else
          source.values <= pivot)
     mask = InterpolatedField(
          maskVals.astype(np.float64),
          source.domain,
          order=0,
          mode=source.mode
     )
     if justMask:
          return mask
     return interpolate(
          apply_mask(
               mask,
               source,
               uniform_field(
                    source.domain,
                    source.values.shape,
                    0.0
               )
          ),
          source.values.shape
     )

# Note: current application method assumes single-channel data is being applied
# if a multi-channel latent is passed in, only the first channel will be used.
def apply_mask(
          mask: FieldLatent,
          inside: FieldLatent,
          background: FieldLatent
) -> AnalyticField:
    """Maps the two privided fields based on the normalized mask's value.
              
    Applies values from inside where mask is 1, and background where mask is 0.
    Interpolates for values inbetween.
    
    Parameters
    ----------
    mask : FieldLatent
         Field used to map the combination process. Assumed to be normalized.
    inside : FieldLatent
         Field that provides values for mask values of 1.
    background : FieldLatent
         Field that provides values for mask values of 0.
    
    Returns
    -------
    AnalyticField
         Field containing an evalute() function that combines the source
         fields' evaluate() functions.
    """
    def apply(*coords):
          points = np.column_stack(coords)
          m = np.asarray(mask.evaluate(points))[:,0]
          ins = np.asarray(inside.evaluate(points))[:,0]
          outs = np.asarray(background.evaluate(points))[:,0]
          return m * ins + (1 - m) * outs
    return AnalyticField(apply, mask.domain)

def apply_masks(
          masks: Sequence[FieldLatent],
          insides: Sequence[FieldLatent],
          background: FieldLatent
) -> AnalyticField:
     """Wrapper for apply_mask, combining fields top to bottom.
               
     Masks and inside fields are ordered from top to bottom, and
     are applied over the background field first, with each layer
     being used as the background of the next layer's mask.
     
     Parameters
     ----------
     masks : Sequence[FieldLatent]
          List of normalized masks to be applied last to first.
     insides : Sequence[FieldLatent]
          List of fields to be used on their associated mask.
     background : FieldLatent
          Field used on first application, for values outside the last mask.
     
     Returns
     -------
     AnalyticField
          Chained resultant field after all masks applied.
     
     Raises
     -------
     ValueError
          If length of masks is either < 1 or not equal to number of fields to apply.
     """
     if len(masks) == 0:
          raise ValueError("Must pass at least one mask.")
     if (len(insides) < len(masks)):
          raise ValueError(f"Passed {len(masks)} masks, but only {len(insides)} latents to apply.")
     composite = apply_mask(masks[-1], insides[-1], background)
     for mask,inside in zip(masks[-2::-1],insides[-2::-1]):
          composite = apply_mask(mask, inside, composite)
     return composite

def flatten_masks(
          masks: Sequence[FieldLatent],
          add: bool = True
) -> AnalyticField:
     """Creates a single normalized mask out of a sequence of masks.
               
     Combines masks together maximally (add=True) or minimally without
     increasing the extents of the passed masks.
     
     Parameters
     ----------
     masks : Sequence[FieldLatent]
          List of masks to combine. masks[0] is considered the base.
     add : bool, default=True
          Method of combining masks. add combines by taking maximum, otherwise takes minimum
     
     Returns
     -------
     AnalyticField
          Resulting flattened mask.
     
     Raises
     ------
     ValueError
          Raises an error when the masks do not share a domain.
     """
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
               if add:
                    result = np.maximum(result, vals)
               else:
                    result = np.minimum(result, vals)
          return result

     return AnalyticField(combine, domain)

def binary_shape_field(
          domain: Domain,
          resolution: Sequence[float],
          contains: Callable[[np.ndarray, np.ndarray], np.ndarray],
          order: int =0
) -> InterpolatedField:
     """Creates a simple mask by sampling provided function over a specified resolution.
               
     Samples the passed 'contains' function over the requested resolution, and returns
     the resultant array as an InterpolatedField. Implemented in semi-roundabout manner:
     1) form AnalyticField from 'contains'
     2) interpolate() the resulting field
     3) preserve order by copy-constructing the interpolation
     As this is a helper function, no sanitation is performed here.
     Parameters assumed to be well-formed.
     
     Parameters
     ----------
     domain : Domain
          Domain to create the new field within.
     resolution : Sequence[float]
          Sampling grid resolution of new field.
     contains : Callable[[np.ndarray, nd.array], np.ndarray]
          Function definition used to define the shape of the mask.
     order: int, default=0
          Spline ordering value
     
     Returns
     -------
     InterpolatedField
          Sampled grid of specified resolution representing requested shape.
     """
     shape = AnalyticField(lambda x,y: np.asarray(contains(x,y), dtype=np.float64), domain)
     values = interpolate(shape, resolution).values
     return InterpolatedField(values, domain, order)

def ellipse_mask(
          domain: Domain,                 # Domain must match dimensions passed
          resolution: Sequence[float],    # to the resolution, center, and radii
          center: Sequence[float],        # of the ellipse mask
          radii: Sequence[float],
          order: int =0                   # assume masks are hard boundries unless specified
) -> InterpolatedField:
     """Creates an elliptical 1-hot mask.
               
     Forms the equation to calculate an ellipse and passes it to the helper
     function 'binary_shape_field' to form the requested InterpolatedField.
     
     Parameters
     ----------
     domain : Domain
          Domain to create the new field within.
     resolution : Sequence[float]
          Sampling grid resolution of new field.
     center : Sequence[float]
          Center of resulting shape.
     radii : Sequence[float]
          One radius passed per dimension of resulting elliptoid.
     order : int, default=0
          Spline ordering value.
     
     Returns
     -------
     InterpolatedField
          Sampled masking field with value of 1 inside the ellipsoid.
     
     Raises
     ------
     ValueError
          Raises an error when the resolution's, center's, or radii's dimension
          doesn't match the domain's. Error provides both expected and found domains,
          as well as the passed 'name' of the array.
          Also raises hard-coded error if more than 2 dimensions passed.
     """
     in_domain(domain, resolution, "Resolution")
     in_domain(domain, center, "Center")
     in_domain(domain, radii, "Radii")
     # Temporary hard-coding to 2D
     if domain.ndim != 2:
          raise ValueError("Unimplemented feature: only working with 2D arrays at the moment.")
     # In future, res, cent, and rad will be used. For temporary hard-coding,
     # Sequences are easier to map
     cx, cy = center
     rx, ry = radii
     contains = lambda x, y: ((x-cx)/rx)**2 + ((y-cy)/ry)**2 <= 1
     return binary_shape_field(domain, resolution, contains, order=order)

def rectangle_mask(
          domain: Domain,
          resolution: Sequence[float],
          center: Sequence[float],
          dimensions: Sequence[float],
          rotation: float =0.0,            # Hard-coded 2D, work on later
          order: int =0
) -> InterpolatedField:
     """Creates a rectangular 1-hot mask.
               
     Forms the equation to calculate a rectangular area and passes it
     to the helper function 'binary_shape_field' to create the requested
     InterpolatedField.
     
     Parameters
     ----------
     domain : Domain
          Domain to create the new field within.
     resolution : Sequence[float]
          Sampling grid resolution of new field.
     center : Sequence[float]
          Center of the resulting shape.
     dimensions : Sequence[float]
          One edge length passed per dimension of resulting prism.
     rotation : float, default=0.0
          Amount of radians counter-clockwise to rotate resulting shape.
     order : int, default=0
          Spline ordering value.
     
     Returns
     -------
     InterpolatedField
          Sampled masking field with value of 1 inside the prism.
     
     Raises
     ------
     ValueError
          Raises an error when the resolution's, center's, or dimensions's dimension
          doesn't match the domain's. Error provides both expected and found domains,
          as well as the passed 'name' of the array.
          Also raises hard-coded error if more than 2 dimensions passed.
     """
     in_domain(domain, resolution, "Resolution")
     in_domain(domain, center, "Center")
     in_domain(domain, dimensions, "Dimensions")
     # Temporary hard-coding to 2D
     if domain.ndim != 2:
          raise ValueError("Unimplemented feature: only working with 2D arrays at the moment.")
     # In future, res, cent, and dims will be used. For temporary hard-coding,
     # Sequences are easier to map
     cx, cy = center
     w, h = dimensions
     cosOff, sinOff = np.cos(rotation), np.sin(rotation)
     def contains(x, y):
          dx, dy = x-cx, y-cy
          xOff = cosOff * dx + sinOff * dy
          yOff = -sinOff * dx + cosOff * dy
          return (np.abs(xOff) <= w/2) & (np.abs(yOff) <= h/2)
     return binary_shape_field(domain, resolution, contains, order=order)

def polygon_mask(
          domain: Domain,
          resolution: Sequence[float],
          unclosed_path: Sequence[Sequence[float]],
          order: int =0
) -> InterpolatedField:
     """Creates a polygonal 1-hot mask.
               
     Forms a simple ray-trace calculation for the 'inside' of the
     unclosed_path after "closing" it by duplicating the first point.
     Due to simplicity of the ray-trace calculation, path segments that
     cross each other create external regions on the interior of the path.

     
     Parameters
     ----------
     domain : Domain
          Domain to create the new field within.
     resolution : Sequence[float]
          Sampling grid resolution of new field.
     unclosed_path : Sequence[Sequence[float]]
          List of points interpreted as a series of line segments.
     order : int, default=0
          Spline ordering value.
     
     Returns
     -------
     InterpolatedField
          Sampled masking field with values of 1 inside an odd number of boundries.
     
     Raises
     ------
     ValueError
          Raises an error when the vectors' dimension doesn't match the domain's.
          Error provides both expected and found domains, as well as the passed
          'name' of the array.
     """
     in_domain(domain, resolution, "Resolution")
     path = np.asarray([in_domain(domain, pathPoint, "Path Points")
               for pathPoint in unclosed_path])
     # Temporary hard-coding to 2D
     if domain.ndim != 2:
          raise ValueError("Unimplemented feature: only working with 2D arrays at the moment.")
     def contains(x,y):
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

def voronoi_mask(
          domain: Domain,
          resolution: Sequence[float],
          voronoiPoints: Sequence[Sequence[float]],
          voronoiLatents: Sequence[FieldLatent] | None = None,
          order: int =0
) -> AnalyticField:
     """Creates a patchwork of fields based on proximity to voronoiPoints.
               
     Establishes areas of the domain based on proximity to the nearest point,
     and applies the associated latents to those areas using apply_mask().
     
     Parameters
     ----------
     domain : Domain
          Domain to create the new field within.
     resolution : Sequence[float]
          Sampling grid resolution of new field.
     voronoiPoints : Sequence[Sequence[float]]
          List of points used to determine the cells.
     voronoiLatents : Sequence[FieldLatent] or None, default=None
          List of latents to be used with their associated points' fields.
          If None is passed, masks with values distributed from 0.0->1.0 flattened.
     order : int, default=0
          Spline ordering value.
     
     Returns
     -------
     AnalyticField
          Composite field of voronoi cells.
     
     Raises
     ------
     ValueError
          Raises an error when the vectors' dimension doesn't match the domain's.
          Error provides both expected and found domains, as well as the passed
          'name' of the array.
          Additionally raises an error if less than 2 points are passed.
          Additionally raises an error if latents are passed of length unequal to points.
          Additionally raises a hard-coded error if dimension of higher than 2 is passed.
     """
     in_domain(domain, resolution, "Resolution")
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
     def in_cell(cellIndex):
          def value_of_point(x, y):
               distances = np.stack([((x-ix)**2 + (y-iy)**2) for (ix,iy) in points], axis=0)
               belongsTo = np.argmin(distances, axis=0)
               return np.where(belongsTo == cellIndex, 1 if voronoiLatents else values[cellIndex], 0.0)
          return value_of_point
     cells= [binary_shape_field(domain, resolution, in_cell(i), order) for i in range(len(points))]
     if (voronoiLatents):
          bg = uniform_field(domain, resolution, 0.0)
          return apply_masks(cells, voronoiLatents, bg)
     else:
          return flatten_masks(cells)

def shear_and_shift(
          source: InterpolatedField,
          shearLine: Sequence[Sequence[float]],
          shearVector: Sequence[float],
          shearDirection: bool | None =None,
          background: FieldLatent | None =None,
          order: int =0
) -> InterpolatedField:
     """Forms a distorted field, split by shearLine and shifted by shearVector.
               
     Forms a mask using the shearLine as a polygonal_mask, creates an analytic
     point-shift of one or more copies of the source, and meshes the result,
     filling any empty space with provided background.
     shearDirection:
          True  - Mask containing top-left corner is shifted
          False - Complimenting mask is shifted instead
          None  - Both masks shifted half the requested distance
     
     Parameters
     ----------
     source : InterpolatedField
          Field to split and shear.
     shearLine : Sequence[Sequence[float]]
          List of points interpreted as a path that defines the separation.
     shearVector : Sequence[float]
          Vector that determines both the directino and magnitude of shift.
     shearDirection : bool or None, default=None
          Ternary value used to set shearing mode.
     background : FieldLatent or None, default=None
          Field to use to fill voids created by the shift.
          None value means uniform_field() of zeros will be used.
     order : int, default=0
          Spline ordering value.
     
     Returns
     -------
     InterpolatedField
          Simple uniform field of 'value' within the provided domain.
     """
     #TODO: implement the function
     # extend first 2 and last 2 points to domain boundry
     # choose upper left point and either lower left or upper right as second
     # form two separate fields with apply_mask
     # apply coordinate shift based on shearDirection to both masks and new fields
     # mesh result back together with apply_masks
     return source

# Implimentation Limitation:
# without a refactor, can only apply gaussian blurs to InterpolatedFields
# this can be expanded later, but for now will be limited to IFs specifically
def gaussian_blur(
          source: InterpolatedField,
          sigma: Sequence[float],
          truncate: float = 4.0
) -> InterpolatedField:
     """Applies a rectangular gaussian blur to source field.
               
     Applies a gaussian filter with specified sigma extents and truncation.
     
     !! Source is limited to InterpolatedFields !!
     A refactor is needed to generalize it to FieldLatents
     
     Parameters
     ----------
     source : InterpolatedField
          Field to be blurred.
     sigma : Sequence[float]
          Distance in source's resolution along each axis to use in blur.
     truncate : float, default=4.0
          Number of standard deviations used in the gaussian kernel.
     
     Returns
     -------
     InterpolatedField
          Blurred source field.
     
     Raises
     ------
     ValueError
          Raises an error when the sigmas' dimension doesn't match the domain's.
          Error provides both expected and found domains, as well as the passed
          'name' of the array.
     """
     s = in_domain(source.domain, sigma, "Sigma")
     return InterpolatedField(
          ndimage.gaussian_filter(source.values, s, order=0, truncate=truncate),
          source.domain, 1, source.mode
     )

def ternarize(
          source: InterpolatedField,
          rng: np.random.Generator | SeedLike = 0
) -> InterpolatedField:
     """Stochastic sampling of source field to one of [min, 0, max].
               
     Performs probablistic sampling on the source field while preserving extents.
     Negative values are scaled separately from positive values when forming the
     probabilities, preventing extremes from over-influencing the result.
     
     Parameters
     ----------
     source : InterpolatedField
          Field to be sampled.
     rng : np.random.Generator or SeedLike, default=0
          Either an existing random number generator, a seed to create one, or default seed value (0).
     
     Returns
     -------
     InterpolatedField
          Sampled source field, containing only a distribution of [min, 0, max] values.
     """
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

def majority_filter(
          source: InterpolatedField,
          radius: int = 1,
          threshold: int = 6
) -> InterpolatedField:
     """Filters a descretely distributed field, removing outliers.
               
     Compares neighboring values in the source field, replacing the value
     if at least [threshold] neighbors in the radius are the same value.
     
     Parameters
     ----------
     source : InterpolatedField
          Gridded field with a descrete distribution.
     radius : int, default=1
          Distance away from point to check (radius 2 => 5x5 grid).
     threshold : int, default=6
          Number of matching values required to replace a point.
     
     Returns
     -------
     InterpolatedField
          Smoothed copy of source field.
     
     Raises
     ------
     ValueError
          Raises an error if radius passed is too large or small [1-5].
          Raises an error if threshold is not majority of sampled space.
          Raises an error if threshold is higher than total samples.
     """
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

#TODO: Finish implementing:
#       - resample
#       - shear_and_shift
#      Refactor to InterpolatedFields:
#       - flatten_masks
#       - voronoi_mask (unioned return)

#TODO: ? redefine 'flatten_masks' to allow combination options (max, min, avg, etc.)?

#TODO: Documentation and Gallery      