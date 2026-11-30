"""Tests for app.preprocessing.image_processor."""

from __future__ import annotations

import struct
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from app.core.config import Settings
from app.preprocessing.image_processor import (
    ImageValidationError,
    build_ocr_variants,
    preprocess_image,
    resize_aspect_ratio,
    sanitize_filename,
    validate_image_bytes,
)

# ───────────────────────── Helpers ────────────────────────────


def _make_jpeg(width: int = 100, height: int = 80, color: tuple = (255, 0, 0)) -> bytes:
    """Create a minimal JPEG image in memory."""
    img = Image.new("RGB", (width, height), color)
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _make_png(
    width: int = 100,
    height: int = 80,
    mode: str = "RGB",
    color: tuple | int = (0, 128, 255),
) -> bytes:
    """Create a minimal PNG image in memory."""
    img = Image.new(mode, (width, height), color)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_rgba_png(width: int = 60, height: int = 40) -> bytes:
    """Create a PNG with an alpha channel (semi-transparent red)."""
    img = Image.new("RGBA", (width, height), (255, 0, 0, 128))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_animated_gif(width: int = 10, height: int = 10) -> bytes:
    """Create a minimal animated GIF with 2 frames."""
    frames = [
        Image.new("RGB", (width, height), "red"),
        Image.new("RGB", (width, height), "blue"),
    ]
    buf = BytesIO()
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:], duration=100, loop=0)
    return buf.getvalue()


def _make_webp(width: int = 50, height: int = 50) -> bytes:
    """Create a minimal WebP image in memory."""
    img = Image.new("RGB", (width, height), (0, 255, 0))
    buf = BytesIO()
    img.save(buf, format="WEBP")
    return buf.getvalue()


def _test_settings(**overrides) -> Settings:
    """Create a Settings instance with sensible test defaults + overrides."""
    defaults = dict(
        max_upload_mb=10,
        max_image_pixels=25_000_000,
        allowed_extensions={".jpg", ".jpeg", ".png", ".webp"},
        allowed_formats={"JPEG", "PNG", "WEBP"},
        target_size=640,
    )
    defaults.update(overrides)
    return Settings(**defaults)


# ═══════════════════════ sanitize_filename ═════════════════════


class TestSanitizeFilename:
    def test_none_returns_upload(self):
        assert sanitize_filename(None) == "upload"

    def test_empty_string_returns_upload(self):
        assert sanitize_filename("") == "upload"

    def test_simple_name(self):
        assert sanitize_filename("photo.jpg") == "photo.jpg"

    def test_strips_directory(self):
        assert sanitize_filename("/var/tmp/photo.jpg") == "photo.jpg"

    def test_strips_windows_path(self):
        assert sanitize_filename("C:\\Users\\user\\photo.jpg") == "photo.jpg"

    def test_replaces_unsafe_chars(self):
        result = sanitize_filename("hello world (1).jpg")
        assert " " not in result
        assert "(" not in result
        assert result.endswith(".jpg")

    def test_strips_leading_dots(self):
        result = sanitize_filename("...hidden.jpg")
        assert not result.startswith(".")


# ═══════════════════ validate_image_bytes ══════════════════════


class TestValidateImageBytes:
    """Core validation tests."""

    def test_valid_jpeg(self):
        data = _make_jpeg(200, 150)
        result = validate_image_bytes(data, "test.jpg", _test_settings())
        assert result.image_format == "JPEG"
        assert result.width == 200
        assert result.height == 150
        assert result.size_bytes == len(data)
        assert result.bgr_image.shape == (150, 200, 3)

    def test_valid_png(self):
        data = _make_png(120, 90)
        result = validate_image_bytes(data, "test.png", _test_settings())
        assert result.image_format == "PNG"
        assert result.width == 120
        assert result.height == 90

    def test_valid_webp(self):
        data = _make_webp(50, 50)
        result = validate_image_bytes(data, "pic.webp", _test_settings())
        assert result.image_format == "WEBP"
        assert result.width == 50

    def test_empty_data_raises(self):
        with pytest.raises(ImageValidationError, match="empty") as exc_info:
            validate_image_bytes(b"", "empty.jpg", _test_settings())
        assert exc_info.value.code == "INVALID_IMAGE"

    def test_file_too_large(self):
        cfg = _test_settings(max_upload_mb=0)  # 0 MB limit
        data = _make_jpeg()
        with pytest.raises(ImageValidationError) as exc_info:
            validate_image_bytes(data, "big.jpg", cfg)
        assert exc_info.value.code == "FILE_TOO_LARGE"

    def test_unsupported_extension(self):
        data = _make_jpeg()
        with pytest.raises(ImageValidationError) as exc_info:
            validate_image_bytes(data, "photo.bmp", _test_settings())
        assert exc_info.value.code == "INVALID_FILE_TYPE"

    def test_corrupted_data(self):
        with pytest.raises(ImageValidationError) as exc_info:
            validate_image_bytes(b"not an image", "corrupt.jpg", _test_settings())
        assert exc_info.value.code == "INVALID_IMAGE"

    def test_no_filename_uses_default(self):
        data = _make_jpeg()
        result = validate_image_bytes(data, None, _test_settings())
        assert result.filename == "upload"

    def test_pixel_count_exceeded(self):
        cfg = _test_settings(max_image_pixels=100)  # very low
        data = _make_jpeg(50, 50)  # 2500 pixels
        with pytest.raises(ImageValidationError) as exc_info:
            validate_image_bytes(data, "big_pixels.jpg", cfg)
        assert exc_info.value.code == "IMAGE_TOO_LARGE"

    def test_unsupported_format(self):
        """A BMP file with no extension should fail the format check."""
        img = Image.new("RGB", (10, 10), "red")
        buf = BytesIO()
        img.save(buf, format="BMP")
        cfg = _test_settings()
        with pytest.raises(ImageValidationError) as exc_info:
            validate_image_bytes(buf.getvalue(), "pic", cfg)
        assert exc_info.value.code == "INVALID_FILE_TYPE"


class TestAlphaCompositing:
    """RGBA / transparency images are composited onto white."""

    def test_rgba_png_composited_onto_white(self):
        data = _make_rgba_png(60, 40)
        result = validate_image_bytes(data, "alpha.png", _test_settings())
        # Result must be 3-channel BGR
        assert result.bgr_image.shape == (40, 60, 3)
        assert result.bgr_image.dtype == np.uint8
        # Semi-transparent red on white → pinkish; definitely not pure black
        avg_b, avg_g, avg_r = result.bgr_image.mean(axis=(0, 1))
        assert avg_r > 100  # has red
        assert avg_g > 50   # blended with white

    def test_palette_with_transparency(self):
        """P-mode PNG with transparency info → composited onto white."""
        rgba = Image.new("RGBA", (20, 20), (0, 255, 0, 100))
        p_img = rgba.convert("P")
        p_img.info["transparency"] = 0
        buf = BytesIO()
        p_img.save(buf, format="PNG")
        result = validate_image_bytes(buf.getvalue(), "palette.png", _test_settings())
        assert result.bgr_image.shape == (20, 20, 3)


class TestAnimatedImageRejection:
    """Animated images must be rejected."""

    def test_animated_gif_rejected(self):
        data = _make_animated_gif()
        cfg = _test_settings(
            allowed_extensions={".gif", ".jpg", ".png", ".webp"},
            allowed_formats={"GIF", "JPEG", "PNG", "WEBP"},
        )
        with pytest.raises(ImageValidationError, match="Animated") as exc_info:
            validate_image_bytes(data, "animation.gif", cfg)
        assert exc_info.value.code == "INVALID_IMAGE"


class TestExtensionFormatMismatch:
    """Extension must match the actual image format."""

    def test_jpeg_data_with_png_extension(self):
        """A JPEG file named .png must be rejected."""
        data = _make_jpeg()
        with pytest.raises(ImageValidationError) as exc_info:
            validate_image_bytes(data, "spoofed.png", _test_settings())
        assert exc_info.value.code == "INVALID_FILE_TYPE"
        assert "does not match" in exc_info.value.message

    def test_png_data_with_jpg_extension(self):
        """A PNG file named .jpg must be rejected."""
        data = _make_png()
        with pytest.raises(ImageValidationError) as exc_info:
            validate_image_bytes(data, "spoofed.jpg", _test_settings())
        assert exc_info.value.code == "INVALID_FILE_TYPE"

    def test_no_extension_still_accepted(self):
        """No extension → skip the mismatch check; format-only validation."""
        data = _make_jpeg()
        result = validate_image_bytes(data, "noext", _test_settings())
        assert result.image_format == "JPEG"


# ═══════════════════ resize_aspect_ratio ══════════════════════


class TestResizeAspectRatio:
    def test_landscape_resize(self):
        img = np.zeros((300, 600, 3), dtype=np.uint8)
        resized = resize_aspect_ratio(img, target_size=300)
        assert resized.shape[1] == 300  # width = longest edge
        assert resized.shape[0] == 150  # aspect preserved

    def test_portrait_resize(self):
        img = np.zeros((800, 400, 3), dtype=np.uint8)
        resized = resize_aspect_ratio(img, target_size=400)
        assert resized.shape[0] == 400
        assert resized.shape[1] == 200

    def test_square_resize(self):
        img = np.zeros((500, 500, 3), dtype=np.uint8)
        resized = resize_aspect_ratio(img, target_size=250)
        assert resized.shape == (250, 250, 3)

    def test_no_resize_when_already_target(self):
        img = np.ones((640, 400, 3), dtype=np.uint8) * 128
        resized = resize_aspect_ratio(img, target_size=640)
        assert resized.shape == img.shape

    def test_upscale(self):
        img = np.zeros((50, 100, 3), dtype=np.uint8)
        resized = resize_aspect_ratio(img, target_size=200)
        assert resized.shape[1] == 200
        assert resized.shape[0] == 100


# ═══════════════════ build_ocr_variants ═══════════════════════


class TestBuildOcrVariants:
    def test_returns_three_variants(self):
        gray = np.random.randint(0, 256, (100, 200), dtype=np.uint8)
        variants = build_ocr_variants(gray)
        assert len(variants) == 3

    def test_all_variants_same_shape(self):
        gray = np.random.randint(0, 256, (80, 120), dtype=np.uint8)
        variants = build_ocr_variants(gray)
        for v in variants:
            assert v.shape == gray.shape
            assert v.dtype == np.uint8


# ═══════════════════ preprocess_image ═════════════════════════


class TestPreprocessImage:
    def test_full_pipeline(self):
        data = _make_jpeg(800, 600)
        cfg = _test_settings(target_size=640)
        validated = validate_image_bytes(data, "photo.jpg", cfg)
        result = preprocess_image(validated, cfg)

        assert result.original_width == 800
        assert result.original_height == 600
        # Longest edge resized to 640
        assert max(result.resized_width, result.resized_height) == 640
        assert result.bgr_resized.shape[:2] == (result.resized_height, result.resized_width)
        assert result.gray.shape == (result.resized_height, result.resized_width)
        assert len(result.ocr_variants) == 3

    def test_scale_factors(self):
        data = _make_jpeg(400, 200)
        cfg = _test_settings(target_size=200)
        validated = validate_image_bytes(data, "pic.jpg", cfg)
        result = preprocess_image(validated, cfg)

        assert result.scale_x == pytest.approx(400 / result.resized_width, abs=0.01)
        assert result.scale_y == pytest.approx(200 / result.resized_height, abs=0.01)

    def test_small_image_upscaled(self):
        data = _make_jpeg(50, 30)
        cfg = _test_settings(target_size=640)
        validated = validate_image_bytes(data, "tiny.jpg", cfg)
        result = preprocess_image(validated, cfg)
        assert max(result.resized_width, result.resized_height) == 640
