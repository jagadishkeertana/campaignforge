from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image

from cf_agent.config import Settings
from cf_agent.schemas import PLATFORM_SPECS, Platform, ToolCall
from cf_agent.tools.banner import (
    GeminiImagenGenerator,
    HuggingFaceImageGenerator,
    ProceduralImageGenerator,
    build_banner_tool,
    build_image_generator,
)
from cf_agent.tools.registry import ToolError, ToolRegistry


class FakeImageGenerator:
    def __init__(self, width: int = 1024, height: int = 1024, empty: bool = False):
        self.calls: list[tuple[str, str]] = []
        self._width = width
        self._height = height
        self._empty = empty

    def generate(self, prompt: str, aspect_ratio: str) -> bytes:
        self.calls.append((prompt, aspect_ratio))
        if self._empty:
            return b""
        buf = BytesIO()
        Image.new("RGB", (self._width, self._height), color=(25, 65, 130)).save(buf, format="PNG")
        return buf.getvalue()


@pytest.mark.parametrize("platform", [Platform.LINKEDIN, Platform.INSTAGRAM, Platform.YOUTUBE])
def test_banner_tool_outputs_exact_platform_dimensions(tmp_path, platform):
    gen = FakeImageGenerator()
    reg = ToolRegistry()
    reg.register(build_banner_tool(gen, output_dir=tmp_path))

    res = reg.execute(
        ToolCall(
            name="generate_marketing_banner",
            args={
                "platform": platform.value,
                "visual_prompt": "Abstract dark navy gradient with glowing geometric shapes",
                "headline": "Close pipeline faster with AI clarity",
                "cta": "Book a demo",
                "brand_name": "RevPulse",
                "filename_prefix": "launch",
            },
        )
    )
    assert res.ok, res.error
    expected_ratio, expected_w, expected_h = PLATFORM_SPECS[platform]
    assert res.data["aspect_ratio"] == expected_ratio
    assert res.data["width_px"] == expected_w
    assert res.data["height_px"] == expected_h

    out_path = tmp_path / "banners"
    assert str(out_path) in res.data["output_path"]
    with Image.open(res.data["output_path"]) as img:
        assert img.size == (expected_w, expected_h)
        assert img.format == "PNG"


def test_banner_tool_handles_invalid_image_bytes_as_tool_error(tmp_path):
    reg = ToolRegistry()
    reg.register(build_banner_tool(FakeImageGenerator(empty=True), output_dir=tmp_path))
    res = reg.execute(
        ToolCall(
            name="generate_marketing_banner",
            args={
                "platform": "instagram",
                "visual_prompt": "Minimalist geometric blue gradient background",
                "headline": "Automate your workflow",
                "cta": "Try free",
            },
        )
    )
    assert not res.ok
    assert "empty" in (res.error or "").lower()


def test_banner_tool_handles_max_length_headline_on_linkedin(tmp_path):
    reg = ToolRegistry()
    reg.register(build_banner_tool(FakeImageGenerator(), output_dir=tmp_path))
    max_headline = "Accelerate B2B revenue operations with reliable pipeline intelligence today!"
    assert len(max_headline) <= 80

    res = reg.execute(
        ToolCall(
            name="generate_marketing_banner",
            args={
                "platform": "linkedin",
                "visual_prompt": "Dark enterprise geometric background with subtle light beams",
                "headline": max_headline,
                "cta": "Book a live demo",
            },
        )
    )
    assert res.ok, res.error
    with Image.open(res.data["output_path"]) as img:
        assert img.size == (1200, 628)


def test_gemini_imagen_surfaces_rai_filtered_reason():
    fake_client = SimpleNamespace(
        models=SimpleNamespace(
            generate_images=lambda **kwargs: SimpleNamespace(
                generated_images=[SimpleNamespace(image=None, rai_filtered_reason="SAFETY")]
            )
        )
    )
    gen = GeminiImagenGenerator(
        api_key="fake", model="imagen-3.0-generate-002", client=fake_client
    )
    with pytest.raises(ToolError, match="SAFETY"):
        gen.generate("prompt", "1:1")


def test_gemini_native_image_model_uses_generate_content():
    fake_client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **kwargs: SimpleNamespace(
                parts=[SimpleNamespace(inline_data=SimpleNamespace(data=b"png-bytes"))]
            )
        )
    )
    gen = GeminiImagenGenerator(
        api_key="fake", model="gemini-3.1-flash-image-preview", client=fake_client
    )
    assert gen.generate("prompt", "16:9") == b"png-bytes"


def test_banner_tool_uses_procedural_fallback_when_enabled(tmp_path):
    class FailingGen:
        def generate(self, prompt: str, aspect_ratio: str) -> bytes:
            raise ToolError("429 RESOURCE_EXHAUSTED: Free Tier limit 0")

    reg = ToolRegistry()
    reg.register(build_banner_tool(FailingGen(), output_dir=tmp_path, allow_fallback=True))
    res = reg.execute(
        ToolCall(
            name="generate_marketing_banner",
            args={
                "platform": "youtube",
                "visual_prompt": "Dark modern analytics backdrop",
                "headline": "Pipeline clarity in 30 seconds",
                "cta": "Watch now",
            },
        )
    )
    assert res.ok, res.error
    assert res.data["image_source"] == "pillow_procedural_fallback"
    assert "429" in res.data["fallback_reason"]
    with Image.open(res.data["output_path"]) as img:
        assert img.size == (1280, 720)


def test_huggingface_image_generator_success_and_error():
    class FakeSession:
        def __init__(self, status_code: int, content: bytes):
            self.calls = []
            self._status = status_code
            self._content = content

        def post(self, url, headers=None, json=None, timeout=None):
            self.calls.append((url, headers, json))
            return SimpleNamespace(
                status_code=self._status,
                content=self._content,
                text="rate limited",
                json=lambda: {"error": "rate limited"},
            )

    ok_session = FakeSession(200, b"hf-png-bytes")
    gen = HuggingFaceImageGenerator(token="hf_test", session=ok_session)
    assert gen.generate("dark abstract gradient", "16:9") == b"hf-png-bytes"
    assert "FLUX.1-schnell" in ok_session.calls[0][0]
    assert ok_session.calls[0][2]["parameters"] == {"width": 1280, "height": 720}

    err_gen = HuggingFaceImageGenerator(token="hf_test", session=FakeSession(429, b""))
    with pytest.raises(ToolError, match="429"):
        err_gen.generate("prompt", "1:1")


def test_build_image_generator_auto_priority():
    s_hf = Settings(hf_token="hf_123", gemini_api_key="gem_123")
    assert isinstance(build_image_generator(s_hf), HuggingFaceImageGenerator)

    s_proc = Settings(image_provider="procedural")
    assert isinstance(build_image_generator(s_proc), ProceduralImageGenerator)


def test_banner_tool_edge_cases_invalid_hex_no_fallback_and_missing_key(tmp_path):
    class FailingGen:
        def generate(self, prompt: str, aspect_ratio: str) -> bytes:
            raise ToolError("402 payment required")

    reg = ToolRegistry()
    reg.register(build_banner_tool(FailingGen(), output_dir=tmp_path, allow_fallback=False))
    no_fb = reg.execute(
        ToolCall(
            name="generate_marketing_banner",
            args={
                "platform": "linkedin",
                "visual_prompt": "Clean dark slate architectural lines",
                "headline": "Enterprise workflow speed",
                "cta": "Book demo",
            },
        )
    )
    assert not no_fb.ok
    assert "402" in (no_fb.error or "")

    bad_hex = reg.execute(
        ToolCall(
            name="generate_marketing_banner",
            args={
                "platform": "linkedin",
                "visual_prompt": "Clean dark slate architectural lines",
                "headline": "Enterprise workflow speed",
                "cta": "Book demo",
                "primary_hex": "blue",
            },
        )
    )
    assert not bad_hex.ok
    assert "primary_hex" in (bad_hex.error or "")

    with pytest.raises(ToolError, match="HF_TOKEN"):
        build_image_generator(Settings(image_provider="huggingface", hf_token=None))
