"""Command line interface"""

import argparse
import logging
import sys
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

from PIL import Image

from proper_pixel_art import pixelate, utils
from proper_pixel_art.config import PixelateConfig

# Inputs with these suffixes are dispatched to the video pipeline; everything
# else is treated as a still image. GIFs always take the video path, which
# preserves animation (and handles single-frame GIFs fine).
VIDEO_SUFFIXES = frozenset({".mp4", ".gif", ".webm", ".mov", ".avi", ".mkv", ".m4v"})

# Files picked up from an input folder. Videos have to be given one at a time.
FOLDER_SUFFIXES = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
)

logger = logging.getLogger(__name__)


def parse_size(text: str) -> tuple[int, int]:
    """Parse a ``WIDTHxHEIGHT`` argument."""
    width, _, height = text.lower().partition("x")
    try:
        size = int(width), int(height)
    except ValueError:
        size = (0, 0)
    if min(size) < 1:
        raise argparse.ArgumentTypeError(f"{text!r} isn't WIDTHxHEIGHT, e.g. 576x247")
    return size


def add_pixelation_args(
    parser: argparse.ArgumentParser,
    group_name: str = "Pixelation options",
) -> argparse.ArgumentParser:
    """Add common pixelation arguments to an argument parser.

    Every flag defaults to ``None`` (meaning "not provided"), so unset flags fall
    back to the ``--config`` file / built-in defaults in ``config_from_args``.

    Args:
        parser: The argument parser to add arguments to
        group_name: Name of the argument group (default: "Pixelation options")

    Returns:
        The parser with pixelation arguments added
    """
    pixel_group = parser.add_argument_group(group_name)
    pixel_group.add_argument(
        "--color-method",
        dest="color_method",
        choices=["dominant", "palette"],
        default=None,
        help=(
            "Color selection method: dominant preserves the original colors, "
            "palette quantizes to a fixed palette (colors.method in the YAML "
            "config; default: dominant)."
        ),
    )
    pixel_group.add_argument(
        "-c",
        "--colors",
        dest="colors",
        type=int,
        default=None,
        help=(
            "Palette size (1-256) for the palette method; implies "
            "--color-method palette (colors.palette.num_colors in the YAML "
            "config)."
        ),
    )
    pixel_group.add_argument(
        "-s",
        "--scale-result",
        dest="scale_result",
        type=int,
        default=None,
        help=(
            "Upscale the result by this factor (each output pixel becomes an "
            "NxN block; omit for no scaling)."
        ),
    )
    pixel_group.add_argument(
        "-t",
        "--transparent",
        dest="transparent_background",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Produce a transparent background in the output.",
    )
    pixel_group.add_argument(
        "-w",
        "--pixel-width",
        dest="pixel_width",
        type=int,
        default=None,
        help="Width of the pixels in the input image. Omit to detect it automatically.",
    )
    pixel_group.add_argument(
        "-g",
        "--grid",
        dest="grid_method",
        choices=["auto", "uniform", "lines"],
        default=None,
        help=(
            "Pixel grid of still images: uniform has pixels of one size, which "
            "may be fractional (Nano Banana, or anything scaled evenly), lines "
            "follows an uneven grid (GPT-4o). auto uses uniform if the image "
            "fits one (grid.method in the YAML config; default: auto)."
        ),
    )
    pixel_group.add_argument(
        "--size",
        dest="size",
        type=parse_size,
        metavar="WxH",
        default=None,
        help=(
            "The result's size, if known (e.g. 576x247): the whole image is "
            "divided evenly into that many pixels. Still images only."
        ),
    )
    pixel_group.add_argument(
        "-u",
        "--initial-upscale",
        dest="initial_upscale_factor",
        type=int,
        default=None,
        help=(
            "Initial image upscale factor in mesh detection algorithm. "
            "If the detected spacing is too large, "
            "it may be useful to increase this value."
        ),
    )
    return parser


# Dests added by add_pixelation_args that map straight onto PixelateConfig
# fields; color_method/colors are handled separately in config_from_args.
PIXELATION_FIELDS = (
    "scale_result",
    "transparent_background",
    "pixel_width",
    "initial_upscale_factor",
)


def add_video_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the video/GIF-only arguments (ignored for image inputs)."""
    video_group = parser.add_argument_group("Video/GIF options")
    video_group.add_argument(
        "-f",
        "--format",
        dest="output_format",
        choices=["mp4", "gif"],
        default=None,
        help=(
            "Output format (default: gif; a .mp4/.gif output path wins). "
            "Applies to video/GIF inputs only; ignored for images."
        ),
    )
    video_group.add_argument(
        "-n",
        "--sample-frames",
        dest="sample_frames",
        type=int,
        default=None,
        help=(
            "Number of frames to sample for mesh detection (default: 8). "
            "Applies to video/GIF inputs only; ignored for images."
        ),
    )
    return parser


def add_config_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the ``--config`` / ``--intermediate-dir`` arguments."""
    parser.add_argument(
        "--config",
        dest="config",
        type=Path,
        default=None,
        help="Path to a YAML config file of pixelation parameters. Any flags passed explicitly override values in the file.",
    )
    parser.add_argument(
        "--intermediate-dir",
        dest="intermediate_dir",
        type=Path,
        default=None,
        help="Directory to save images visualizing intermediate algorithm steps (created if needed).",
    )
    return parser


def config_from_args(
    args: argparse.Namespace, base: PixelateConfig | None = None
) -> PixelateConfig:
    """Apply the explicitly-given CLI flags over ``base``.

    Flags default to ``None`` when not provided, so unset ones keep the value
    from ``base`` (a ``--config`` file, or the built-in defaults). This is the
    one place where two configuration sources merge.

    Raises ValueError when ``--colors`` is combined with
    ``--color-method dominant`` (a palette size only applies to the palette
    method).
    """
    cfg = base if base is not None else PixelateConfig()

    explicit = {
        field: value
        for field in PIXELATION_FIELDS
        if (value := getattr(args, field, None)) is not None
    }
    if explicit:
        cfg = replace(cfg, **explicit)

    grid_method = getattr(args, "grid_method", None)
    size = getattr(args, "size", None)
    if grid_method is not None or size is not None:
        grid = {}
        if grid_method is not None:
            grid["method"] = grid_method
            if grid_method == "lines" and size is None:
                grid["size"] = None  # a config file's size would overrule it
        if size is not None:
            grid["size"] = size
            if grid_method is None:
                grid["method"] = "uniform"
        cfg = replace(cfg, grid=replace(cfg.grid, **grid))

    color_method = getattr(args, "color_method", None)
    num_colors = getattr(args, "colors", None)
    if num_colors is not None:
        if color_method == "dominant":
            raise ValueError(
                "--colors only applies to the palette method; drop it or use "
                "--color-method palette."
            )
        cfg = replace(
            cfg,
            colors=replace(
                cfg.colors,
                method="palette",
                palette=replace(cfg.colors.palette, num_colors=num_colors),
            ),
        )
    elif color_method is not None:
        cfg = replace(cfg, colors=replace(cfg.colors, method=color_method))

    video_overrides = {}
    if getattr(args, "output_format", None) is not None:
        video_overrides["output_format"] = args.output_format
    if getattr(args, "sample_frames", None) is not None:
        video_overrides["num_sample_frames"] = args.sample_frames
    if video_overrides:
        cfg = replace(cfg, video=replace(cfg.video, **video_overrides))

    return cfg


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    return parser.parse_args(argv)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ppa",
        description=(
            "Generate true-resolution pixel art from a source image, video, or GIF. "
            "Video and GIF inputs are auto-detected and dispatched to the video "
            "pipeline. A folder converts every image in it. Run 'ppa web' to launch the browser UI."
        ),
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {version('proper-pixel-art')}",
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to the source image, video, or GIF, or to a folder of images.",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="out_path",
        type=Path,
        default=None,
        help=(
            "Path where the pixelated image will be saved. Can be either a directory "
            "or a file path (default: the current directory). For an input folder "
            "it's a directory (default: 'pixelated' inside the input folder)."
        ),
    )
    add_config_args(parser)

    # Flags default to None so unset ones fall back to --config.
    add_pixelation_args(parser)
    add_video_args(parser)
    return parser


def resolve_output_path(
    out_path: Path, input_path: Path, suffix: str = "_pixelated"
) -> Path:
    """
    If out_path is a directory, make it a file path with filename
    ``(input stem){suffix}.png`` (main passes the output size as the suffix,
    e.g. ``sprite_128x128.png``). An out_path that already names a file is
    returned unchanged.
    """
    return utils.build_output_path(out_path, input_path, suffix, ext="png")


def _web_main(argv: list[str]) -> None:
    """Parse ``ppa web`` arguments and launch the Gradio UI."""
    parser = argparse.ArgumentParser(
        prog="ppa web", description="Web interface for Proper Pixel Art"
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Host address to bind the server to (e.g., 127.0.0.1 or 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Port to run the server on (e.g., 7860)",
    )
    args = parser.parse_args(argv)

    # Deferred import: gradio is an optional dependency (the "web" extra).
    from proper_pixel_art.web import create_demo

    create_demo().launch(server_name=args.host, server_port=args.port)


def convert_file(
    input_path: Path,
    out_path: Path,
    config: PixelateConfig,
    intermediate_dir: Path | None = None,
) -> Path:
    """Pixelate one image, video or GIF; returns the path of the result."""
    # Debug images go in a per-input subdirectory named after the input stem
    # (e.g. --intermediate-dir foo + wisp.mp4 -> foo/wisp/), mirroring the
    # stem-based output-path convention and keeping multiple runs from
    # clobbering each other in a shared directory.
    if intermediate_dir is not None:
        intermediate_dir = intermediate_dir / input_path.stem
        intermediate_dir.mkdir(parents=True, exist_ok=True)

    if input_path.suffix.lower() in VIDEO_SUFFIXES:
        # Deferred import so image runs don't pay the cv2 import cost.
        from proper_pixel_art import video

        return video.pixelate_video(
            input_path=input_path,
            output_path=out_path,
            config=config,
            intermediate_dir=intermediate_dir,
        )

    with Image.open(input_path) as img:
        pixelated = pixelate(
            img, config=config, intermediate_dir=intermediate_dir
        ).image

    width, height = pixelated.size

    out_path = resolve_output_path(out_path, input_path, f"_{width}x{height}")
    out_path.parent.mkdir(exist_ok=True, parents=True)

    pixelated.save(out_path)
    return out_path


def convert_folder(
    folder: Path,
    out_dir: Path,
    config: PixelateConfig,
    intermediate_dir: Path | None = None,
) -> int:
    """Pixelate every image in a folder (not its subfolders) into ``out_dir``.

    An image that fails is reported and the rest are still done. Returns how
    many failed.
    """
    paths = sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in FOLDER_SUFFIXES
    )
    if not paths:
        logger.warning("No images in %s", folder)
    stems = [path.stem.lower() for path in paths]
    out_dir.mkdir(exist_ok=True, parents=True)
    failed = 0
    for number, path in enumerate(paths, 1):
        logger.info("[%s/%s] %s", number, len(paths), path.name)
        # cat.png and cat.jpg each get a folder, as their results may have the
        # same name
        unique = stems.count(path.stem.lower()) == 1
        target = out_dir if unique else out_dir / path.suffix[1:].lower()
        debug_dir = intermediate_dir
        if debug_dir is not None and not unique:
            debug_dir = debug_dir / path.suffix[1:].lower()
        try:
            target.mkdir(exist_ok=True)
            result = convert_file(path, target, config, debug_dir)
        except Exception as exc:  # one bad file shouldn't end the batch
            logger.error("  failed: %s: %s", type(exc).__name__, exc)
            failed += 1
        else:
            logger.info("  -> %s", result)
    if failed:
        logger.error("%s of %s images failed", failed, len(paths))
    return failed


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv

    # 'ppa web' launches the browser UI; everything else pixelates the
    # positional input path. A file literally named "web" needs './web'.
    if argv[:1] == ["web"]:
        _web_main(argv[1:])
        return

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = build_parser()
    args = parser.parse_args(argv)
    input_path = Path(args.input_path).expanduser()

    base = PixelateConfig.from_yaml(args.config) if args.config else None
    try:
        config = config_from_args(args, base)
    except ValueError as exc:
        parser.error(str(exc))

    if input_path.is_dir():
        out_dir = args.out_path or input_path / "pixelated"
        if out_dir.is_file() or out_dir.suffix.lower() in FOLDER_SUFFIXES:
            parser.error(f"-o has to be a folder for a folder of images, not {out_dir}")
        if out_dir.resolve() == input_path.resolve():
            # The results would be converted again by the next run
            parser.error("-o can't be the input folder itself")
        if convert_folder(input_path, out_dir, config, args.intermediate_dir):
            sys.exit(1)
        return

    convert_file(input_path, args.out_path or Path("."), config, args.intermediate_dir)


if __name__ == "__main__":
    main()
