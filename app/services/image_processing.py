from dataclasses import dataclass
from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 50_000_000
MAX_IMAGE_DIMENSION = 3_000
SUPPORTED_TYPES = {
    ".jpg": ("image/jpeg", "JPEG"),
    ".jpeg": ("image/jpeg", "JPEG"),
    ".png": ("image/png", "PNG"),
    ".webp": ("image/webp", "WEBP"),
}


class ImageUploadError(Exception):
    status_code = 400


class UnsupportedImageError(ImageUploadError):
    status_code = 415


class ImageTooLargeError(ImageUploadError):
    status_code = 413


class InvalidImageError(ImageUploadError):
    status_code = 400


@dataclass(frozen=True)
class PreparedImage:
    data: bytes
    mime_type: str


def process_uploaded_image(data: bytes, filename: str | None, content_type: str | None) -> PreparedImage:
    if not data:
        raise InvalidImageError("The uploaded image is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ImageTooLargeError("The image must be 10 MB or smaller.")
    if not filename:
        raise UnsupportedImageError("The uploaded image must have a JPG, PNG, or WEBP filename.")

    extension = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    expected = SUPPORTED_TYPES.get(extension)
    mime_type = (content_type or "").split(";", 1)[0].strip().lower()
    if expected is None or mime_type != expected[0]:
        raise UnsupportedImageError("Supported image types are JPG, PNG, and WEBP.")

    try:
        with Image.open(BytesIO(data)) as source:
            if source.format != expected[1]:
                raise UnsupportedImageError(
                    "The image contents do not match the file extension and MIME type."
                )
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise ImageTooLargeError("The image dimensions are too large to process safely.")
            source.verify()

        with Image.open(BytesIO(data)) as source:
            image = ImageOps.exif_transpose(source)
            image.thumbnail(
                (MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION),
                Image.Resampling.LANCZOS,
            )
            if image.mode not in ("RGB", "RGBA"):
                has_alpha = "A" in image.getbands() or "transparency" in image.info
                image = image.convert("RGBA" if has_alpha else "RGB")

            output = BytesIO()
            image.save(output, format="PNG", optimize=True)
            return PreparedImage(data=output.getvalue(), mime_type="image/png")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError) as error:
        raise InvalidImageError("The uploaded file is not a readable image.") from error
