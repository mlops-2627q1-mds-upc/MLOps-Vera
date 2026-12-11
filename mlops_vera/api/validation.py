"""Input validation: an upload becomes a decoded image or a clear HTTP error (FR-4, NFR-6).

The checks go from the cheapest to the most expensive, so a file is only decoded once it has passed
all the others (NFR-7):

1. size, counted while the upload arrives: at most 10 MB, or 413;
2. type, read from the first bytes of the file: JPEG, PNG or WEBP, or 415. The name and the content
   type of an upload are not used: the client can write anything there;
3. resolution, read from the header of the file: at most 52 megapixels, or 413. A file of a few KB
   can hold an image that fills the memory of the server once decoded;
4. decoding: 400 if the file is damaged or incomplete.

Uploads stay in memory: they are never written to disk or to the logs (NFR-7).
"""

import io
import re

from fastapi import HTTPException, Request
from PIL import Image
from starlette.requests import ClientDisconnect

MAX_MEGABYTES = 10
# Photos of 50 MP phone cameras have up to 50.3 million pixels (8192 x 6144). An image of this size
# takes about 0.6 GB of memory while it is processed, and a transparent WEBP up to 1.5 GB
MAX_MEGAPIXELS = 52
FORMATS = ("JPEG", "PNG", "WEBP")
# How the files of these formats start (in a WEBP file, 4 bytes with its length come after RIFF)
SIGNATURES = re.compile(rb"\xff\xd8\xff|\x89PNG\r\n\x1a\n|RIFF.{4}WEBP", re.DOTALL)


async def read_upload(request: Request) -> bytes:
    """Read the request body into memory, refusing it as soon as it is too large."""
    data = bytearray()
    try:
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_MEGABYTES * 1024**2:
                raise HTTPException(413, f"The file is larger than {MAX_MEGABYTES} MB")
    except ClientDisconnect as err:  # otherwise logged as a crash of the server
        raise HTTPException(400, "The upload was interrupted") from err
    return bytes(data)


def decode_image(data: bytes) -> Image.Image:
    """Check the type and the resolution of an uploaded file, then decode it."""
    if not SIGNATURES.match(data):
        raise HTTPException(415, "The request body must be a JPEG, PNG or WEBP file (not a form)")
    try:
        image = Image.open(io.BytesIO(data), formats=FORMATS)  # only reads the header
        if image.width * image.height > MAX_MEGAPIXELS * 10**6:
            raise Image.DecompressionBombError  # Pillow itself only raises it above 179 MP
        image.load()
    except Image.DecompressionBombError as err:
        raise HTTPException(413, f"The image has more than {MAX_MEGAPIXELS} megapixels") from err
    except Exception as err:  # each decoder fails in its own ways, all of them due to the file
        raise HTTPException(400, "The image is damaged or incomplete") from err
    return image
