"""Tool 1: Marketing Banner & Collateral Generator (HF FLUX, Gemini Image, & Pillow)."""
import hashlib
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Protocol

import requests
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pydantic import Field

from cf_agent.config import Settings
from cf_agent.memory.long_term import BrandMemoryStore
from cf_agent.schemas import IMAGEN_ASPECT_RATIOS, PLATFORM_SPECS, Platform
from cf_agent.tools.registry import Tool, ToolArgs, ToolError

HF_ROUTER_URL = "https://router.huggingface.co/hf-inference/models"

_HF_DIMENSIONS: dict[str, tuple[int, int]] = {
    "1:1": (1024, 1024),
    "16:9": (1280, 720),
}


class ImageGenerator(Protocol):
    def generate(self, prompt: str, aspect_ratio: str) -> bytes:
        ...


class GeminiImagenGenerator:
    """Calls Gemini native image generation (`generate_content`) or Imagen (`generate_images`)."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.1-flash-image",
        client: Any | None = None,
    ) -> None:
        self._model = model
        self._client = client or genai.Client(api_key=api_key)

    def generate(self, prompt: str, aspect_ratio: str) -> bytes:
        if self._model.startswith("imagen-"):
            return self._generate_with_imagen(prompt, aspect_ratio)
        return self._generate_with_gemini_content(prompt, aspect_ratio)

    def _generate_with_gemini_content(self, prompt: str, aspect_ratio: str) -> bytes:
        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_modalities=["IMAGE"],
                    image_config=types.ImageConfig(aspect_ratio=aspect_ratio),
                ),
            )
        except Exception as exc:
            raise ToolError(f"Image generation API error: {exc}") from exc

        parts = getattr(response, "parts", None)
        if not parts:
            candidates = getattr(response, "candidates", None) or []
            if candidates and getattr(candidates[0], "content", None) is not None:
                parts = getattr(candidates[0].content, "parts", None) or []
        for part in parts or []:
            inline = getattr(part, "inline_data", None)
            data = getattr(inline, "data", None) if inline is not None else None
            if data:
                return bytes(data)
        raise ToolError("Image generation returned no image data.")

    def _generate_with_imagen(self, prompt: str, aspect_ratio: str) -> bytes:
        try:
            response = self._client.models.generate_images(
                model=self._model,
                prompt=prompt,
                config=types.GenerateImagesConfig(
                    number_of_images=1,
                    aspect_ratio=aspect_ratio,
                    output_mime_type="image/png",
                ),
            )
        except Exception as exc:
            raise ToolError(f"Image generation API error: {exc}") from exc

        images = getattr(response, "generated_images", None) or []
        if not images:
            raise ToolError("Image generation returned no image.")
        rai_reason = getattr(images[0], "rai_filtered_reason", None)
        if getattr(images[0], "image", None) is None:
            detail = f" (filtered: {rai_reason})" if rai_reason else ""
            raise ToolError(f"Image generation returned no image{detail}.")
        raw_bytes = getattr(images[0].image, "image_bytes", None)
        if not raw_bytes:
            raise ToolError("Image generation returned empty image bytes.")
        return raw_bytes


class HuggingFaceImageGenerator:
    """Free-tier serverless FLUX / Stable Diffusion via Hugging Face Router API."""

    def __init__(
        self,
        token: str,
        model: str = "black-forest-labs/FLUX.1-schnell",
        timeout_s: float = 60.0,
        session: Any | None = None,
    ) -> None:
        self._token = token
        self._model = model
        self._timeout_s = timeout_s
        self._session = session or requests

    def generate(self, prompt: str, aspect_ratio: str) -> bytes:
        width, height = _HF_DIMENSIONS.get(aspect_ratio, (1024, 1024))
        url = f"{HF_ROUTER_URL}/{self._model}"
        headers = {"Authorization": f"Bearer {self._token}"}
        payload = {
            "inputs": prompt,
            "parameters": {"width": width, "height": height},
        }
        try:
            resp = self._session.post(
                url, headers=headers, json=payload, timeout=self._timeout_s
            )
        except Exception as exc:
            raise ToolError(f"Hugging Face image request failed: {exc}") from exc

        if resp.status_code != 200:
            detail = ""
            try:
                detail = str(resp.json())
            except Exception:
                detail = (resp.text or "")[:200]
            raise ToolError(
                f"Hugging Face image API error {resp.status_code}: {detail}"
            )
        if not resp.content:
            raise ToolError("Hugging Face image API returned empty content.")
        return bytes(resp.content)


class ProceduralImageGenerator:
    """Offline Pillow procedural background generator ($0, deterministic)."""

    def generate(self, prompt: str, aspect_ratio: str) -> bytes:
        w, h = _HF_DIMENSIONS.get(aspect_ratio, (1280, 1280))
        return render_procedural_background(prompt, width=w, height=h)


def build_image_generator(settings: Settings) -> ImageGenerator:
    """Select image generator backend from settings (`auto`, `huggingface`, `gemini`, `procedural`)."""
    hf_token = settings.secret_value("hf_token")
    gemini_key = settings.secret_value("gemini_api_key")

    if settings.image_provider == "huggingface":
        if not hf_token:
            raise ToolError("IMAGE_PROVIDER=huggingface requires HF_TOKEN in .env.")
        return HuggingFaceImageGenerator(
            token=hf_token,
            model=settings.hf_image_model,
            timeout_s=settings.request_timeout_s,
        )
    if settings.image_provider == "gemini":
        if not gemini_key:
            raise ToolError("IMAGE_PROVIDER=gemini requires GEMINI_API_KEY in .env.")
        return GeminiImagenGenerator(api_key=gemini_key, model=settings.imagen_model)
    if settings.image_provider == "procedural":
        return ProceduralImageGenerator()

    # auto: prefer Hugging Face FLUX when HF_TOKEN is configured, else Gemini, else procedural
    if hf_token:
        return HuggingFaceImageGenerator(
            token=hf_token,
            model=settings.hf_image_model,
            timeout_s=settings.request_timeout_s,
        )
    if gemini_key:
        return GeminiImagenGenerator(api_key=gemini_key, model=settings.imagen_model)
    return ProceduralImageGenerator()


class BannerArgs(ToolArgs):
    platform: Platform = Field(
        description="Target social platform: 'linkedin' (1200x628), 'instagram' (1080x1080), or 'youtube' (1280x720)."
    )
    visual_prompt: str = Field(
        min_length=5,
        max_length=600,
        description="Background scene description without text or logos.",
    )
    headline: str = Field(
        min_length=3,
        max_length=80,
        description="Short headline to overlay on the banner.",
    )
    cta: str = Field(
        min_length=2,
        max_length=30,
        description="Call-to-action badge label, e.g. 'Book a demo'.",
    )
    brand_name: str = Field(default="CampaignForge", min_length=1, max_length=40)
    filename_prefix: str = Field(
        default="banner", min_length=1, max_length=40, pattern=r"^[A-Za-z0-9_-]+$"
    )
    primary_hex: str = Field(default="#0F172A", pattern=r"^#[0-9A-Fa-f]{6}$")
    accent_hex: str = Field(default="#3B82F6", pattern=r"^#[0-9A-Fa-f]{6}$")


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.lstrip("#")
    return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["arialbd.ttf", "DejaVuSans-Bold.ttf", "segoeuib.ttf"]
        if bold
        else ["arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if bbox[2] - bbox[0] <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def compose_banner(
    raw_image_bytes: bytes,
    *,
    platform: Platform,
    headline: str,
    cta: str,
    brand_name: str = "CampaignForge",
    primary_hex: str = "#0F172A",
    accent_hex: str = "#3B82F6",
) -> Image.Image:
    """Resize/crop to platform specs and overlay gradient scrim, logo pill, headline, and CTA."""
    if not raw_image_bytes:
        raise ToolError("Image bytes cannot be empty.")
    _, width_px, height_px = PLATFORM_SPECS[platform]
    try:
        with Image.open(BytesIO(raw_image_bytes)) as src:
            base = ImageOps.fit(
                src.convert("RGBA"),
                (width_px, height_px),
                method=Image.Resampling.LANCZOS,
            )
    except Exception as exc:
        raise ToolError(f"Image bytes could not be decoded: {exc}") from exc

    primary_rgb = _hex_to_rgb(primary_hex)
    accent_rgb = _hex_to_rgb(accent_hex)

    scrim = Image.new("RGBA", (width_px, height_px), (0, 0, 0, 0))
    scrim_draw = ImageDraw.Draw(scrim)
    scrim_start = int(height_px * 0.35)
    for y in range(scrim_start, height_px):
        ratio = (y - scrim_start) / max(1, height_px - scrim_start)
        alpha = int(220 * (ratio**1.25))
        scrim_draw.line([(0, y), (width_px, y)], fill=(*primary_rgb, alpha))
    composite = Image.alpha_composite(base, scrim)

    draw = ImageDraw.Draw(composite)
    pad = max(28, int(min(width_px, height_px) * 0.055))

    brand_font = _load_font(max(16, int(height_px * 0.032)), bold=True)
    b_box = draw.textbbox((0, 0), brand_name, font=brand_font)
    b_w = b_box[2] - b_box[0]
    b_h = b_box[3] - b_box[1]
    pill_h = b_h + 18
    dot_r = max(5, pill_h // 5)
    pill_w = b_w + 34 + dot_r * 2
    draw.rounded_rectangle(
        [pad, pad, pad + pill_w, pad + pill_h],
        radius=pill_h // 2,
        fill=(*primary_rgb, 210),
        outline=(*accent_rgb, 255),
        width=2,
    )
    dot_cx = pad + 14 + dot_r
    dot_cy = pad + pill_h // 2
    draw.ellipse(
        [dot_cx - dot_r, dot_cy - dot_r, dot_cx + dot_r, dot_cy + dot_r],
        fill=(*accent_rgb, 255),
    )
    draw.text(
        (dot_cx + dot_r + 10, pad + (pill_h - b_h) // 2 - b_box[1]),
        brand_name,
        font=brand_font,
        fill=(255, 255, 255, 245),
    )

    cta_font = _load_font(max(18, int(height_px * 0.038)), bold=True)
    cta_box = draw.textbbox((0, 0), cta, font=cta_font)
    cta_w = (cta_box[2] - cta_box[0]) + 44
    cta_h = (cta_box[3] - cta_box[1]) + 24
    cta_x0 = pad
    cta_y1 = height_px - pad
    cta_y0 = cta_y1 - cta_h
    draw.rounded_rectangle(
        [cta_x0, cta_y0, cta_x0 + cta_w, cta_y1],
        radius=10,
        fill=(*accent_rgb, 255),
    )
    draw.text(
        (cta_x0 + 22, cta_y0 + 12 - cta_box[1]),
        cta,
        font=cta_font,
        fill=(255, 255, 255, 255),
    )

    max_text_w = width_px - (2 * pad)
    min_top_y = pad + pill_h + 18
    max_head_h = max(40, cta_y0 - 20 - min_top_y)
    font_size = max(24, int(height_px * 0.062))
    line_gap = max(8, int(height_px * 0.014))

    while True:
        head_font = _load_font(font_size, bold=True)
        lines = _wrap_text(draw, headline, head_font, max_text_w)
        line_heights = []
        max_line_w = 0
        for ln in lines:
            lb = draw.textbbox((0, 0), ln, font=head_font)
            max_line_w = max(max_line_w, lb[2] - lb[0])
            line_heights.append((lb[3] - lb[1], lb[1]))
        total_head_h = sum(h for h, _ in line_heights) + line_gap * max(0, len(lines) - 1)
        if (total_head_h <= max_head_h and max_line_w <= max_text_w) or font_size <= 18:
            break
        font_size -= 2

    y_cursor = max(min_top_y, cta_y0 - 20 - total_head_h)
    for ln, (lh, top_offset) in zip(lines, line_heights):
        draw.text(
            (pad, y_cursor - top_offset),
            ln,
            font=head_font,
            fill=(255, 255, 255, 255),
        )
        y_cursor += lh + line_gap

    return composite.convert("RGB")


def render_procedural_background(
    prompt: str,
    *,
    width: int = 1280,
    height: int = 1280,
    primary_hex: str = "#0F172A",
    accent_hex: str = "#3B82F6",
) -> bytes:
    """Create a sleek geometric gradient background when image API quota is unavailable."""
    p_rgb = _hex_to_rgb(primary_hex)
    a_rgb = _hex_to_rgb(accent_hex)
    digest = hashlib.sha256(prompt.encode("utf-8")).digest()

    img = Image.new("RGB", (width, height), p_rgb)
    draw = ImageDraw.Draw(img, "RGBA")
    for y in range(height):
        t = y / max(1, height - 1)
        r = int(p_rgb[0] * (1 - 0.35 * t) + a_rgb[0] * (0.35 * t))
        g = int(p_rgb[1] * (1 - 0.35 * t) + a_rgb[1] * (0.35 * t))
        b = int(p_rgb[2] * (1 - 0.35 * t) + a_rgb[2] * (0.35 * t))
        draw.line([(0, y), (width, y)], fill=(r, g, b, 255))

    for idx in range(3):
        cx = int((digest[idx] / 255.0) * width)
        cy = int((digest[idx + 3] / 255.0) * (height * 0.65))
        radius = int(min(width, height) * (0.22 + (digest[idx + 6] / 255.0) * 0.25))
        draw.ellipse(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            fill=(*a_rgb, 42),
            outline=(255, 255, 255, 35),
            width=2,
        )

    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def build_banner_tool(
    image_generator: ImageGenerator,
    output_dir: Path = Path("outputs"),
    *,
    allow_fallback: bool = False,
    memory_store: BrandMemoryStore | None = None,
    default_brand_name: str | None = None,
) -> Tool[BannerArgs]:
    banners_dir = output_dir / "banners"

    def handler(args: BannerArgs) -> dict[str, Any]:
        aspect_label, width_px, height_px = PLATFORM_SPECS[args.platform]
        imagen_ratio = IMAGEN_ASPECT_RATIOS[args.platform]
        image_source = type(image_generator).__name__
        fallback_reason: str | None = None

        brand_name = args.brand_name
        primary_hex = args.primary_hex
        accent_hex = args.accent_hex
        if memory_store is not None:
            defaults = memory_store.get_banner_defaults(brand_name=default_brand_name)
            if "brand_name" not in args.model_fields_set:
                brand_name = defaults["brand_name"]
            if "primary_hex" not in args.model_fields_set:
                primary_hex = defaults["primary_hex"]
            if "accent_hex" not in args.model_fields_set:
                accent_hex = defaults["accent_hex"]

        try:
            raw_bytes = image_generator.generate(args.visual_prompt, aspect_ratio=imagen_ratio)
        except ToolError as exc:
            if not allow_fallback:
                raise
            image_source = "pillow_procedural_fallback"
            fallback_reason = str(exc)[:200]
            raw_bytes = render_procedural_background(
                args.visual_prompt,
                width=max(width_px, 1080),
                height=max(height_px, 1080),
                primary_hex=primary_hex,
                accent_hex=accent_hex,
            )

        final_img = compose_banner(
            raw_bytes,
            platform=args.platform,
            headline=args.headline,
            cta=args.cta,
            brand_name=brand_name,
            primary_hex=primary_hex,
            accent_hex=accent_hex,
        )
        banners_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        out_path = banners_dir / f"{args.filename_prefix}_{args.platform.value}_{stamp}.png"
        final_img.save(out_path, format="PNG")
        result: dict[str, Any] = {
            "platform": args.platform.value,
            "aspect_ratio": aspect_label,
            "width_px": width_px,
            "height_px": height_px,
            "output_path": str(out_path),
            "image_source": image_source,
            "brand_name": brand_name,
            "primary_hex": primary_hex,
            "accent_hex": accent_hex,
        }
        if fallback_reason is not None:
            result["fallback_reason"] = fallback_reason
        return result

    return Tool(
        name="generate_marketing_banner",
        description=(
            "Generate a platform-sized marketing banner PNG using the configured image API "
            "(Hugging Face FLUX / Gemini) and Pillow brand/headline/CTA overlay, saving to outputs/banners/."
        ),
        args_model=BannerArgs,
        handler=handler,
    )
