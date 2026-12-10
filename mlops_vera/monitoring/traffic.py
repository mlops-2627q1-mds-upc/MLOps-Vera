"""Send held-out images to the API, as users would, to try the monitoring (Milestone 6).

    python -m mlops_vera.monitoring.traffic --n 400                 # like the training images
    python -m mlops_vera.monitoring.traffic --n 400 --shift blur    # blurred: drift

The images come from the validation and test splits (`dvc pull`), one per caption, as the
siblings of a caption show the same scene and real users do not send near-copies. `--shift`
changes them before sending, to see how the dashboard and the alerts react to images unlike the
training images:

- `none`: unchanged, so the drift service should find no drift;
- `blur`, `dark`, `grayscale`, `noise`: edits that real users could make;
- `small`: thumbnails, upscaled again, as images shared on social networks.

The drift service checks the last 200 images every 50, so at least 200 are needed.
"""

from collections import Counter
from enum import Enum
import io
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

from loguru import logger
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import typer

from mlops_vera.config import RAW_DEFACTIFY_DIR, SPLITS_DIR

app = typer.Typer()


class Shift(str, Enum):
    """How the images are changed before they are sent."""

    NONE = "none"
    BLUR = "blur"
    DARK = "dark"
    GRAYSCALE = "grayscale"
    NOISE = "noise"
    SMALL = "small"


def apply(shift: Shift, image: Image.Image, rng: np.random.Generator) -> Image.Image:
    """The image as a user could change it."""
    image = image.convert("RGB")
    if shift is Shift.BLUR:
        return image.filter(ImageFilter.GaussianBlur(3))
    if shift is Shift.DARK:
        return ImageEnhance.Brightness(image).enhance(0.35)
    if shift is Shift.GRAYSCALE:
        return ImageOps.grayscale(image).convert("RGB")
    if shift is Shift.NOISE:
        pixels = np.asarray(image, dtype=np.float32) + rng.normal(0, 25, (*image.size[::-1], 3))
        return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    if shift is Shift.SMALL:
        return image.resize((64, 64)).resize(image.size)
    return image


def held_out_images(splits_dir: Path, images_dir: Path, rng: np.random.Generator) -> list[Path]:
    """One random image per caption of the validation and test splits, in random order.

    Only the images on disk: after a partial `dvc pull`, the missing ones are skipped."""
    rows = pd.concat([pd.read_csv(splits_dir / f"{split}.csv") for split in ("val", "test")])
    rows = rows[[(images_dir / file).exists() for file in rows["file"]]]
    one = rows.sample(frac=1, random_state=int(rng.integers(2**31))).drop_duplicates("caption")
    if one.empty:
        raise FileNotFoundError(f"No held-out image in {images_dir}: run `dvc pull`")
    return [images_dir / file for file in one["file"]]


def send(url: str, data: bytes, timeout: float = 30) -> tuple[int, dict]:
    """POST an image to the API: its status code and its answer."""
    request = urllib.request.Request(url, data=data, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as err:  # 4xx and 5xx answers
        return err.code, json.load(err)


@app.command()
def main(  # pylint: disable=too-many-arguments,too-many-positional-arguments  # CLI options
    url: str = "http://localhost:8080",
    n: int = 400,
    shift: Shift = Shift.NONE,
    rate: float = 0.0,
    seed: int = 0,
    splits_dir: Path = SPLITS_DIR,
    images_dir: Path = RAW_DEFACTIFY_DIR,
):
    """Send `n` held-out images (repeating them if needed), `rate` per second (0: at once)."""
    rng = np.random.default_rng(seed)
    paths = held_out_images(splits_dir, images_dir, rng)
    statuses, labels = Counter(), Counter()
    for i in range(n):
        with Image.open(paths[i % len(paths)]) as image:
            buf = io.BytesIO()
            apply(shift, image, rng).save(buf, format="JPEG", quality=95)
        status, answer = send(f"{url}/predict", buf.getvalue())
        statuses[status] += 1
        if status == 200:
            labels[answer["label"]] += 1
        if (i + 1) % 50 == 0:
            logger.info(f"{i + 1}/{n} sent: {dict(statuses)}, {dict(labels)}")
        if rate:
            time.sleep(1 / rate)
    logger.success(f"Sent {n} images ({shift.value}): {dict(statuses)}, {dict(labels)}")


if __name__ == "__main__":
    app()
