"""JPEG codec for image arrays.

Pure functions for encoding/decoding uint8 RGB image arrays to/from
JPEG bytes.  Used by controllers to reduce network transfer size —
the transport layer only sees ``bytes``, it does not know or care
that they are JPEG-encoded images.

Typical usage (controller side)::

    from robot_bridge.utils.image import process_images

    # images: dict[str, list[np.ndarray]] from buffer lookups
    images = process_images(images, image_format)

Typical usage (scheduler side)::

    from robot_bridge.utils.image import decode_jpeg

    # jpeg_list: list[bytes] from robot server
    images = decode_jpeg(jpeg_list)
    # images: (N, H, W, 3) uint8 RGB
"""

from typing import Any, Dict, List, Optional

import cv2
import numpy as np

_VALID_ENCODINGS = {"raw", "jpeg"}


def encode_jpeg(images: np.ndarray, quality: int = 90) -> List[bytes]:
    """Encode a batch of RGB images as JPEG.

    Args:
        images: (N, H, W, 3) uint8 RGB.
        quality: JPEG quality (1-100).  Higher = better quality, larger size.

    Returns:
        List of JPEG-encoded byte strings, length N.
    """
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"Expected (N, H, W, 3) uint8, got {images.shape}")
    if images.dtype != np.uint8:
        raise ValueError(f"Expected uint8, got {images.dtype}")

    encode_params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    result: List[bytes] = []
    for i in range(images.shape[0]):
        bgr = cv2.cvtColor(images[i], cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, encode_params)
        if not ok:
            raise RuntimeError(f"JPEG encode failed for frame {i}")
        result.append(buf.tobytes())
    return result


def decode_jpeg(jpeg_list: List[bytes]) -> np.ndarray:
    """Decode a list of JPEG byte strings into a batch of RGB images.

    Args:
        jpeg_list: list of JPEG-encoded byte strings.

    Returns:
        (N, H, W, 3) uint8 RGB.
    """
    images: List[np.ndarray] = []
    for i, data in enumerate(jpeg_list):
        np_arr = np.frombuffer(data, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"JPEG decode failed for frame {i}")
        images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return np.stack(images)


def process_images(
    images: Dict[str, List[np.ndarray]],
    image_format: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Apply resize + optional JPEG encoding to a dict of image batches.

    Args:
        images: ``{name: [img, img, ...]}`` where each img is
            ``(H, W, 3)`` uint8 RGB.
        image_format: controls output format.  If None, returns
            ``{name: np.ndarray (N, H, W, 3)}`` (stacked, raw).
            Otherwise:

            - ``size``: ``[H, W]`` — resize all images before
              encoding — or ``{name: [H, W]}`` for per-camera sizes
              (names not in the dict are left unresized).
            - ``encoding``: ``"jpeg"`` or ``"raw"`` (default).  If
              ``"jpeg"``, returns ``{name: list[bytes]}``.
            - ``quality``: JPEG quality 1-100 (default 90).

    Returns:
        Dict mapping image name to either ``np.ndarray`` (raw) or
        ``list[bytes]`` (jpeg).
    """
    if image_format is None:
        return {k: np.stack(v) for k, v in images.items()}

    encoding = image_format.get("encoding", "raw")
    if encoding not in _VALID_ENCODINGS:
        raise ValueError(
            f"Unknown encoding: {encoding!r}, must be one of {_VALID_ENCODINGS}"
        )

    size = image_format.get("size")

    if size is not None:
        def _resize(imgs, hw):
            if hw is None:
                return imgs
            h, w = int(hw[0]), int(hw[1])
            return [cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA) for img in imgs]

        per_camera = isinstance(size, dict)
        images = {
            name: _resize(imgs, size.get(name) if per_camera else size)
            for name, imgs in images.items()
        }

    if encoding == "jpeg":
        quality = image_format.get("quality", 90)
        return {
            name: encode_jpeg(np.stack(imgs), quality=quality)
            for name, imgs in images.items()
        }

    return {k: np.stack(v) for k, v in images.items()}
