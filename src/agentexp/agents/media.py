"""Frozen image inputs shared by file-based Agent adapters."""
from __future__ import annotations

import base64
import copy
import hashlib
import re
import mimetypes
from pathlib import Path

from agentexp.config import ConfigurationError

IMAGE_TYPES = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp", "image/gif": ".gif"}


def freeze_images(sample, base_path=None):
    """Embed upstream-prepared images in a serialized sample before freezing it."""
    if isinstance(sample["input"], str):
        return
    for message in sample["input"]:
        if isinstance(message["content"], str):
            continue
        for part in message["content"]:
            if part["type"] == "text":
                continue
            if part["type"] != "image":
                raise ConfigurationError("Only text/image inputs have an immutable resource bridge")
            uri = part["image"]
            if uri[:5].lower() == "data:":
                # MIME types are case-insensitive; upstream also uses jpg.
                uri = re.sub(r"^data:image/([^;]+);", lambda m: "data:image/" +
                             ("jpeg" if m[1].lower() == "jpg" else m[1].lower()) + ";", uri, flags=re.IGNORECASE)
                decode_image(uri)
                part["image"] = uri
                continue
            if uri.startswith(("https://", "http://")):
                import requests
                response = requests.get(uri, timeout=60)
                response.raise_for_status()
                data, mime = response.content, response.headers.get("Content-Type", "").split(";")[0]
            else:
                path = Path(base_path or ".") / uri
                data, mime = path.read_bytes(), mimetypes.guess_type(path.name, strict=False)[0]
            mime = mime.strip().lower() if mime else mime
            if mime == "image/jpg":
                mime = "image/jpeg"
            if mime not in IMAGE_TYPES or not data:
                raise ConfigurationError(f"Unsupported or empty image: {uri}")
            part["image"] = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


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


def llama_images(messages):
    """Encode static WebP as lossless PNG for llama.cpp, preserving frozen inputs."""
    if isinstance(messages, str):
        return messages
    from io import BytesIO
    from PIL import Image

    messages = copy.deepcopy(messages)
    for message in messages:
        if isinstance(message.content, str):
            continue
        for part in message.content:
            if part.type != "image" or not part.image.startswith("data:image/webp;base64,"):
                continue
            data, _ = decode_image(part.image)
            with Image.open(BytesIO(data)) as picture:
                if picture.n_frames != 1:
                    raise ConfigurationError("Animated WebP requires a multi-frame model input bridge")
                output = BytesIO()
                picture.save(output, format="PNG")
            part.image = "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")
    return messages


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
