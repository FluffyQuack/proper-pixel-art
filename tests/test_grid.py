"""Tests for the uniform pixel grid: art scaled evenly by a fractional factor,
as Nano Banana returns it, has to come back at its own size."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

from proper_pixel_art import PixelateConfig, cli, pixelate
from proper_pixel_art.config import GridConfig
from proper_pixel_art.grid import cell_indices, find_grid, grid_of_size


def make_art(width: int = 96, height: int = 41, seed: int = 0) -> Image.Image:
    """Flat blocks with single pixels on them, in a few well-separated colors."""
    rng = np.random.default_rng(seed)
    palette = np.array([(20, 20, 40), (200, 60, 40), (60, 160, 90), (240, 230, 180)])
    blocks = np.kron(
        rng.integers(0, 4, (height // 5 + 1, width // 7 + 1)), np.ones((5, 7), int)
    )[:height, :width]
    dots = rng.random((height, width)) < 0.2
    index = np.where(dots, rng.integers(0, 4, (height, width)), blocks)
    return Image.fromarray(palette[index].astype(np.uint8))


def scaled(art: Image.Image, size: tuple[int, int], noise: float = 4) -> Image.Image:
    """The art as a model returns it: scaled evenly, a little blurred and noisy."""
    big = art.resize((art.width * 16, art.height * 16), Image.Resampling.NEAREST)
    big = big.resize(size, Image.Resampling.BOX).filter(ImageFilter.GaussianBlur(0.7))
    rng = np.random.default_rng(1)
    pixels = np.asarray(big) + rng.normal(0, noise, (size[1], size[0], 3))
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def same_pixels(result: Image.Image, art: Image.Image) -> float:
    """The share of pixels with the art's color, but for the noise."""
    difference = np.asarray(result.convert("RGB")).astype(int) - np.asarray(art)
    return float((np.abs(difference).max(axis=2) < 24).mean())


@pytest.mark.parametrize("factor", [3.7, 5.314, 6.833, 8.0, 13.45])
def test_fractional_scale_gives_back_the_art(factor: float) -> None:
    art = make_art()
    size = round(art.width * factor), round(art.height * factor)
    result = pixelate(scaled(art, size))
    assert result.image.size == art.size
    assert result.upscale_factor == 1
    assert result.pixel_width == pytest.approx(size[0] / art.width)
    assert (len(result.mesh[0]), len(result.mesh[1])) == (97, 42)
    assert same_pixels(result.image, art) > 0.98


def test_cropped_image_keeps_the_grid() -> None:
    """A crop starts inside a pixel: the grid is the same, with an offset."""
    art = make_art()
    image = scaled(art, (510, 218)).crop((7, 9, 500, 215))
    grid = find_grid(image)
    assert grid is not None
    assert grid[0].step == pytest.approx(510 / 96, abs=0.02)
    # Pixel 1 starts 5.31 in, so less than 0.7 of it is left at the side
    assert grid[0].offset == pytest.approx(2 * 510 / 96 - 7 - 510 / 96, abs=0.4)


def test_palette_method_on_uniform_grid() -> None:
    art = make_art()
    config = PixelateConfig.from_dict(
        {"colors": {"method": "palette", "palette": {"num_colors": 4}}}
    )
    result = pixelate(scaled(art, (510, 218)), config).image
    assert result.size == art.size
    assert len(result.convert("RGB").getcolors()) == 4
    assert same_pixels(result, art) > 0.99


def test_transparency_on_uniform_grid() -> None:
    art = make_art()
    image = scaled(art, (510, 218)).convert("RGBA")
    alpha = np.zeros((41, 96), np.uint8)
    alpha[10:30, 20:70] = 255
    image.putalpha(Image.fromarray(alpha).resize(image.size, Image.Resampling.NEAREST))
    result = pixelate(image).image
    assert result.size == art.size
    np.testing.assert_array_equal(np.asarray(result)[..., 3], alpha)


def test_auto_leaves_uneven_grids_to_the_lines(assets: Path) -> None:
    """GPT-4o's grid drifts; a uniform one would cut across its pixels."""
    for name in ("bat", "blob", "demon", "mountain"):
        image = Image.open(assets / name / f"{name}.png")
        lines = pixelate(image, PixelateConfig(grid=GridConfig(method="lines")))
        auto = pixelate(image)
        assert auto.upscale_factor == 2, name
        assert auto.image.tobytes() == lines.image.tobytes(), name


def test_auto_ignores_images_without_a_grid() -> None:
    noise = np.random.default_rng(0).integers(0, 256, (200, 300, 3), np.uint8)
    for image in (Image.fromarray(noise), Image.new("RGB", (200, 100), "red")):
        assert pixelate(image).upscale_factor in (1, 2)
        assert (
            find_grid(image) is None
            or min(axis.strength for axis in find_grid(image)) < 0.45
        )
    with pytest.raises(ValueError, match="no edges"):
        pixelate(
            Image.new("RGB", (200, 100)),
            PixelateConfig(grid=GridConfig(method="uniform")),
        )


def test_known_size_and_pixel_width() -> None:
    art = make_art()
    image = scaled(art, (510, 218))
    sized = pixelate(image, PixelateConfig(grid=GridConfig(size=(96, 41))))
    assert sized.image.size == (96, 41)
    # A whole pixel width goes with lines, unless uniform is asked for
    assert pixelate(image, PixelateConfig(pixel_width=5)).upscale_factor == 2
    about = PixelateConfig(pixel_width=5, grid=GridConfig(method="uniform"))
    assert pixelate(image, about).image.size == (96, 41)


def test_every_cell_is_sampled() -> None:
    """Even cells of about a pixel, where the margins leave nothing."""
    axis = grid_of_size(Image.new("RGB", (100, 10)), (80, 10))[0]
    index = cell_indices(axis, 100, 0.45)
    assert set(index[index >= 0]) == set(range(80))


def test_grid_config_errors() -> None:
    for bad in (
        {"method": "even"},
        {"size": [0, 5]},
        {"size": [5]},
        {"size": [5, 5], "method": "lines"},
        {"cell_margin": 0.5},
    ):
        with pytest.raises(ValueError):
            PixelateConfig.from_dict({"grid": bad})
    assert PixelateConfig.from_dict({"grid": {"size": [5, 6]}}).grid.size == (5, 6)


def test_cli_grid_flags() -> None:
    def config(*argv: str, base: PixelateConfig | None = None) -> GridConfig:
        return cli.config_from_args(cli.parse_args(["in.png", *argv]), base).grid

    assert config() == GridConfig()
    assert config("--size", "576x247").size == (576, 247)
    assert config("--size", "576x247").method == "uniform"
    assert config("-g", "lines").method == "lines"
    base = PixelateConfig(grid=GridConfig(size=(5, 5)))
    assert config("-g", "lines", base=base).size is None
    for bad in ("576", "0x5", "axb"):
        with pytest.raises(SystemExit):
            cli.parse_args(["in.png", "--size", bad])
    with pytest.raises(ValueError, match="lines"):
        config("-g", "lines", "--size", "5x5")


def test_folder_input(tmp_path: Path) -> None:
    """Every image is converted; a broken one doesn't stop the rest."""
    folder = tmp_path / "in"
    (folder / "sub").mkdir(parents=True)
    image = scaled(make_art(), (510, 218))
    image.save(folder / "a.png")
    image.save(folder / "b.png")
    image.save(folder / "b.jpg", quality=95)
    image.save(folder / "sub" / "c.png")
    (folder / "notes.txt").write_text("not an image")

    cli.main([str(folder)])
    results = folder / "pixelated"
    assert sorted(p.relative_to(results).as_posix() for p in results.rglob("*.*")) == [
        "a_96x41.png",
        "jpg/b_96x41.png",
        "png/b_96x41.png",
    ]

    (folder / "a0.png").write_text("broken")
    out = tmp_path / "out.v2"
    with pytest.raises(SystemExit) as failure:
        cli.main([str(folder), "-o", str(out)])
    assert failure.value.code == 1
    assert (out / "a_96x41.png").is_file()


def test_folder_output_errors(tmp_path: Path) -> None:
    for out in (tmp_path, tmp_path / "out.png"):
        with pytest.raises(SystemExit) as failure:
            cli.main([str(tmp_path), "-o", str(out)])
        assert failure.value.code == 2
