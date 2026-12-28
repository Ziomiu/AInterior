from typing import Literal
from pydantic import BaseModel, Field, model_validator

GEMINI_IMAGE_MODELS: dict[str, dict] = {
    "gemini-3.1-flash-image-preview": {
        "id": "gemini-3.1-flash-image-preview",
        "label": "Gemini 3.1 Flash Image",
        "subtitle": "Nano Banana 2 · Fast & recommended",
        "supports_image_size": True,
        "recommended": True,
        "deprecated": False,
    },
    "gemini-3-pro-image-preview": {
        "id": "gemini-3-pro-image-preview",
        "label": "Gemini 3 Pro Image",
        "subtitle": "Nano Banana Pro · Higher reasoning & detail",
        "supports_image_size": True,
        "recommended": False,
        "deprecated": False,
    },
    "gemini-2.5-flash-image": {
        "id": "gemini-2.5-flash-image",
        "label": "Gemini 2.5 Flash Image",
        "subtitle": "Legacy · Scheduled retirement Mar 2027",
        "supports_image_size": False,
        "recommended": False,
        "deprecated": True,
    },
}

GEMINI_ASPECT_RATIOS = (
    "1:1",
    "3:2",
    "2:3",
    "3:4",
    "4:3",
    "4:5",
    "5:4",
    "9:16",
    "16:9",
    "21:9",
)

GEMINI_IMAGE_SIZES = ("1K", "2K", "4K")

GeminiMode = Literal["text-to-image", "image-to-image", "inpainting", "furniture-replace"]
GeminiAspectRatio = Literal["1:1", "3:2", "2:3", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9"]
GeminiImageSize = Literal["1K", "2K", "4K"]


class GeminiGenerateRequest(BaseModel):
    model: str = Field(default="gemini-3.1-flash-image-preview", max_length=100)
    mode: GeminiMode = "text-to-image"
    prompt: str = Field(default="", max_length=2000)
    negative_prompt: str = Field(default="", max_length=1000)
    aspect_ratio: GeminiAspectRatio = "1:1"
    image_size: GeminiImageSize = "1K"
    image_base64: str | None = Field(default=None, max_length=7_000_000)
    mask_base64: str | None = Field(default=None, max_length=7_000_000)
    reference_image_base64: str | None = Field(default=None, max_length=7_000_000)
    reference_name: str | None = Field(default=None, max_length=150)
    use_admin_key: bool = False
    save_to_gallery: bool = True

    @model_validator(mode="after")
    def validate_request(self):
        if self.model not in GEMINI_IMAGE_MODELS:
            raise ValueError(f"Unsupported Gemini image model: {self.model}")
        has_prompt = bool((self.prompt or "").strip())
        if self.mode == "furniture-replace":
            if not self.image_base64:
                raise ValueError("Source room image is required for furniture replacement")
            if not self.mask_base64:
                raise ValueError("Mask image is required for furniture replacement")
            if not has_prompt and not self.reference_image_base64:
                raise ValueError("Provide a replacement description or a reference product image")
        elif self.mode == "inpainting":
            if not self.image_base64 or not self.mask_base64:
                raise ValueError("Both image and mask are required for inpainting")
            if not has_prompt:
                raise ValueError("Prompt is required")
        elif self.mode == "image-to-image":
            if not self.image_base64:
                raise ValueError("Source image is required for image-to-image")
            if not has_prompt:
                raise ValueError("Prompt is required")
        else:
            if not has_prompt:
                raise ValueError("Prompt is required")
        return self
