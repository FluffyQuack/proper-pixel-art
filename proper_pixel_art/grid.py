"""Finds a uniform pixel grid: one whose pixels are all the same size, which
needn't be a whole number of the image's own pixels.

Some models (Nano Banana among them) don't draw pixel art on a grid of their
own, as GPT-4o does, but scale a whole picture evenly: 576x247 pixels come back
as 3061x1312, each of them 5.314 wide. :mod:`proper_pixel_art.mesh` works with
whole pixel widths between the lines it finds, so it takes that for 5 and adds
a row or column wherever the difference has added up to one, and the result is
a few percent too big, with pixels doubled.

Here the spacing is read off the spectrum of the image's edges instead. Edges
on an even grid all have the same phase at the grid's frequency, so it stands
out as a peak, whose place gives the pixel size to a few thousandths and whose
height (0 to 1) says how even the grid is.
"""

import logging
from dataclasses import dataclass

import numpy as np
from PIL import Image

from proper_pixel_art.config import GridConfig
from proper_pixel_art.utils import Mesh

logger = logging.getLogger(__name__)

_MIN_STEP = 2.5  # px; an edge every 2 px or less can't be told from noise
_MIN_CELLS = 8  # fewer pixels across than this are no evidence of a grid
_PARTS = 8  # parts of an axis, with the same share of its edges, checked for drift
_PADDING = 4  # zero-padding of the spectrum, so no peak falls between two bins
# An axis without a clear grid of its own is searched for one within this
# factor of the other axis's pixel size (pixels are about square).
_MAX_ASPECT = 1.4


@dataclass
class Axis:
    """A uniform grid along one axis, in the image's own pixels."""

    step: float  # size of a pixel
    offset: float  # where the first line is
    cells: int  # number of pixels
    strength: float  # 0 to 1, the share of the edges that's on the grid
    drift: float  # how far parts of the picture are off it, in pixels of the art

    def edges(self) -> np.ndarray:
        """Positions of the ``cells + 1`` grid lines."""
        return self.offset + np.arange(self.cells + 1) * self.step


Grid = tuple[Axis, Axis]


def edge_profiles(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """How much the color changes across each column and row boundary.

    ``profile[i]`` belongs to the boundary between pixels ``i - 1`` and ``i``,
    so a grid line's position is its index.
    """
    rgba = np.asarray(image.convert("RGBA")).astype(np.float32)
    # The color of see-through pixels means nothing
    rgba[..., :3] *= rgba[..., 3:] / 255
    profiles = []
    for axis in (1, 0):
        change = np.abs(np.diff(rgba, axis=axis)).sum(axis=(1 - axis, 2))
        profiles.append(np.concatenate(([0.0], change)))
    return profiles[0], profiles[1]


def _edge_weights(profile: np.ndarray) -> np.ndarray:
    """The profile without its background (noise and smooth shading), scaled to
    a sum of 1, with its highest peaks cut: a few long edges, like those of a
    frame around the picture, fit many grids and would drown the others."""
    used = profile[profile > 0]  # nothing changes outside a sprite
    if not used.size:
        return profile
    weights = np.clip(profile - np.median(used), 0, None)
    if not weights.any():
        return weights
    weights = np.minimum(weights, 4 * weights.mean())
    return weights / weights.sum()


def _response(weights: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
    """The edges' complex amplitude at each frequency (cycles per pixel)."""
    used = np.flatnonzero(weights)
    return np.exp(-2j * np.pi * np.outer(frequencies, used)) @ weights[used]


def _drift(weights: np.ndarray, step: float, offset: float) -> float:
    """How far the grid is off in parts of the axis, root mean square, in
    pixels of the art. A picture scaled evenly has next to none, however noisy
    it is; on a grid drawn by eye it's a tenth of a pixel or more."""
    phases = weights * np.exp(-2j * np.pi * (np.arange(weights.size) - offset) / step)
    part = np.minimum(np.cumsum(weights) * _PARTS, _PARTS - 1).astype(np.int64)
    sums = np.bincount(part, phases.real, _PARTS) + 1j * np.bincount(
        part, phases.imag, _PARTS
    )
    off = np.angle(sums) / (2 * np.pi)
    return float(np.sqrt(np.average(off**2, weights=np.abs(sums))))


def find_axis(
    profile: np.ndarray, min_step: float = _MIN_STEP, max_step: float | None = None
) -> Axis | None:
    """The uniform grid that fits an edge profile best, however badly it does
    (see ``strength``), or None if there are no edges at all."""
    length = profile.size
    weights = _edge_weights(profile)
    max_step = min(max_step or np.inf, length / _MIN_CELLS)
    if not weights.any() or max_step <= min_step:
        return None

    size = length * _PADDING
    spectrum = np.abs(np.fft.rfft(weights, size))
    low, high = int(np.ceil(size / max_step)), int(size / min_step)
    if low >= high:
        return None
    frequency = (low + int(spectrum[low : high + 1].argmax())) / size
    reach = 1 / size
    for _ in range(3):
        near = frequency + np.linspace(-reach, reach, 21)
        frequency = float(near[np.abs(_response(weights, near)).argmax()])
        reach /= 10
    peak = _response(weights, np.array([frequency]))[0]
    step = 1 / frequency
    offset = float(-np.angle(peak) / (2 * np.pi)) * step  # within half a step of 0

    # A picture scaled as a whole has whole pixels from edge to edge. Taking it
    # as that is more exact than the fit, and the fit can't tell them apart.
    cells = round(length / step)
    first = offset / step
    last = (length - offset) / step - cells
    if abs(first) < 0.2 and abs(last) < 0.2:
        step, offset = length / cells, 0.0
        drift = _drift(weights, step, offset)
        return Axis(step, offset, cells, float(abs(peak)), drift)

    # Otherwise it's been cropped, and a pixel cut off at a side counts if at
    # least half of it is there, which is so for the first line as it is.
    cells = max(round((length - offset) / step), 1)
    drift = _drift(weights, step, offset)
    return Axis(step, offset, cells, float(abs(peak)), drift)


def find_grid(image: Image.Image, pixel_width: float | None = None) -> Grid | None:
    """The uniform grid that fits the image best, or None if it has no edges
    along one of its axes. ``strength`` and ``drift`` say how well it fits.
    ``pixel_width`` is about what the size of a pixel is, if that's known."""
    profiles = edge_profiles(image)
    reach = (
        (pixel_width / _MAX_ASPECT, pixel_width * _MAX_ASPECT)
        if pixel_width is not None
        else (_MIN_STEP, None)
    )
    axes = [find_axis(profile, *reach) for profile in profiles]
    if axes[0] is None or axes[1] is None:
        return None
    strong = 0 if axes[0].strength >= axes[1].strength else 1
    step = axes[strong].step
    if not step / _MAX_ASPECT <= axes[1 - strong].step <= step * _MAX_ASPECT:
        axes[1 - strong] = find_axis(
            profiles[1 - strong], step / _MAX_ASPECT, step * _MAX_ASPECT
        )
        if axes[1 - strong] is None:
            return None
    return axes[0], axes[1]


def grid_of_size(image: Image.Image, size: tuple[int, int]) -> Grid:
    """The grid of an image that's known to be ``size`` pixels scaled evenly."""
    axes = [
        Axis(length / cells, 0.0, cells, 1.0, 0.0)
        for length, cells in zip(image.size, size, strict=True)
    ]
    return axes[0], axes[1]


def is_uniform(axis: Axis, config: GridConfig) -> bool:
    """Whether an axis fits its grid well enough for ``auto`` to use it."""
    if axis.strength >= config.min_strength:
        return True
    return (
        axis.strength >= config.steady_min_strength
        and axis.drift <= config.steady_max_drift
    )


def choose_grid(
    image: Image.Image, config: GridConfig, pixel_width: int | None = None
) -> Grid | None:
    """The uniform grid to use for an image, or None to detect lines instead.

    A given ``pixel_width`` is a whole number, which the lines are for, so
    ``auto`` leaves it to them."""
    if config.size is not None:
        return grid_of_size(image, config.size)
    if config.method == "lines" or (config.method == "auto" and pixel_width):
        return None
    grid = find_grid(image, pixel_width)
    if grid is None:
        if config.method == "uniform":
            raise ValueError("No uniform pixel grid found: the image has no edges.")
        return None
    if config.method == "auto" and not all(is_uniform(axis, config) for axis in grid):
        return None
    logger.info(
        "uniform grid: %sx%s pixels of %.3fx%.3f (strength %.2f, drift %.2f)",
        grid[0].cells,
        grid[1].cells,
        grid[0].step,
        grid[1].step,
        min(axis.strength for axis in grid),
        max(axis.drift for axis in grid),
    )
    return grid


def mesh_from_grid(grid: Grid, image_size: tuple[int, int]) -> Mesh:
    """The grid's lines, rounded to whole coordinates inside the image."""
    lines = [
        [int(line) for line in np.clip(np.round(axis.edges()), 0, length)]
        for axis, length in zip(grid, image_size, strict=True)
    ]
    return lines[0], lines[1]


def cell_indices(axis: Axis, length: int, margin: float) -> np.ndarray:
    """The grid cell each of ``length`` coordinates is in, or -1 for those in
    the outer ``margin`` (a fraction of the cell) at either side of one, where
    scaling has blurred it with its neighbor. Each cell keeps at least the
    coordinate nearest its middle."""
    position = (np.arange(length) + 0.5 - axis.offset) / axis.step
    cell = np.floor(position).astype(np.int64)
    inside = np.abs(position - cell - 0.5) <= 0.5 - margin
    inside &= (cell >= 0) & (cell < axis.cells)
    index = np.where(inside, cell, -1)
    middles = axis.offset + (np.arange(axis.cells) + 0.5) * axis.step
    middles = np.clip(middles.astype(np.int64), 0, length - 1)
    index[middles] = np.arange(axis.cells)
    return index
