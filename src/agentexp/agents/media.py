"""Frozen image inputs shared by file-based Agent adapters."""
from __future__ import annotations

import base64
import copy
import hashlib
import re

from agentexp.config import ConfigurationError

IMAGE_TYPES = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp", "image/gif": ".gif"}


def decode_image(uri):
    match = re.fullmatch(r"data:(image/[^;,]+);base64,(.+)", uri, flags=re.DOTALL)
    if not match or match[1] not in IMAGE_TYPES:
        raise ConfigurationError("File-based image tools require frozen PNG/JPEG/WebP/GIF data URIs")
    try:
        data = base64.b64decode(match[2], validate=True)
    except ValueError as exc:
        raise ConfigurationError("Invalid frozen image base64") from exc
    if not data:
        raise ConfigurationError("Empty frozen image")
    return data, IMAGE_TYPES[match[1]]


def materialize_images(context):
    """Replace image parts with file references, without interpreting their content.

    The original messages stay in Inspect for scoring/reporting; only the Agent's
    file-oriented view is changed. Repeated images share the same immutable file.
    """
    messages = copy.deepcopy(context.messages)
    images = {}
    root = context.workspace / "input_images"
    for message in messages:
        if isinstance(message.content, str):
            continue
        parts = []
        for part in message.content:
            if part.type == "text":
                parts.append(part.text)
            elif part.type == "image":
                data, extension = decode_image(part.image)
                key = hashlib.sha256(data).hexdigest()
                if key not in images:
                    if not images:
                        # Do not follow an initial snapshot's pre-existing link.
                        root.mkdir(exist_ok=False)
                    path = root / f"image_{len(images) + 1}{extension}"
                    path.write_bytes(data)
                    images[key] = path.relative_to(context.workspace).as_posix()
                    context.artifact(path)
                parts.append(f"[Image file: {images[key]} — use analyze_image to inspect it]")
            else:
                raise ConfigurationError(f"File-based image adapter does not support {part.type}")
        message.content = "\n".join(parts)
    return messages
