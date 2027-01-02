from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator


class FurniturePoint(BaseModel):
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    label: Literal[0, 1] = 1


class FurnitureSegmentRequest(BaseModel):
    image: str = Field(min_length=1, max_length=7_000_000)
    points: list[FurniturePoint] = Field(min_length=1, max_length=64)


class FurnitureDetectRequest(BaseModel):
    image: str = Field(min_length=1, max_length=7_000_000)
    max_objects: int = Field(8, ge=1, le=12)
    box_threshold: float = Field(0.26, ge=0.1, le=0.9)


class FurnitureFitCheckRequest(BaseModel):
    geometry: dict[str, Any]
    product_id: UUID | None = None
    product_name: str | None = Field(None, max_length=200)
    product_category: str | None = Field(None, max_length=100)
    product_description: str | None = Field(None, max_length=2000)
    target_category: str | None = Field(None, max_length=100)


class FurnitureMaskRequest(BaseModel):
    image: str = Field(min_length=1, max_length=7_000_000)
    mask_job_id: UUID
    mask: str | None = Field(None, min_length=1, max_length=7_000_000)


class FurnitureMatchRequest(FurnitureMaskRequest):
    top_k: int = Field(6, ge=1, le=20)
    category_filter: str | None = Field(None, max_length=100)


class FurnitureReplaceRequest(FurnitureMaskRequest):
    mode: Literal["prompt", "reference"] = "prompt"
    prompt: str | None = Field(None, max_length=2000)
    negative_prompt: str | None = Field(None, max_length=2000)
    product_id: UUID | None = None
    quality: Literal["balanced", "quality"] = "balanced"
    seed: int = Field(0, ge=0, le=2**32 - 1)
    steps: int = Field(30, ge=1, le=80)
    guidance_scale: float = Field(7.5, ge=0, le=20)
    ip_scale: float = Field(0.85, ge=0, le=1.5)
    mask_growth: int = Field(6, ge=0, le=32)
    edge_blend: int = Field(2, ge=0, le=8)
    clean_first: bool | None = None

    @model_validator(mode="after")
    def validate_mode(self):
        if self.mode == "prompt" and not (self.prompt or "").strip():
            raise ValueError("Prompt is required")
        if self.mode == "reference" and self.product_id is None:
            raise ValueError("Select a reference product")
        if self.mode == "reference" and self.quality == "quality":
            raise ValueError("Quality profile is only available for prompt mode")
        return self


class FurnitureFlux2ReplaceRequest(FurnitureMaskRequest):
    engine: Literal["flux2", "flux2_iclight", "lama_flux2", "ace_plus", "brushnet_sdxl"] | None = None
    mode: Literal["prompt", "reference"] = "prompt"
    prompt: str | None = Field(None, max_length=2000)
    negative_prompt: str | None = Field(None, max_length=2000)
    product_id: UUID | None = None
    reference_image: str | None = Field(None, min_length=1, max_length=7_000_000)
    reference_name: str | None = Field(None, max_length=150)
    target_category: str | None = Field(None, max_length=100)
    scale_guidance: str | None = Field(None, max_length=600)
    seed: int = Field(0, ge=0, le=2**32 - 1)
    steps: int | None = Field(None, ge=1, le=60)
    guidance_scale: float | None = Field(None, ge=0, le=40)
    ip_scale: float = Field(0.80, ge=0, le=1.5)
    mask_growth: int = Field(10, ge=0, le=32)
    edge_blend: int = Field(10, ge=0, le=24)
    harmonize_lighting: bool = True
    erase_first: bool = False
    relight_iclight: bool | None = None
    save_to_gallery: bool = True

    def resolved_engine(self) -> str:
        if self.engine is not None:
            return self.engine
        if self.erase_first:
            return "lama_flux2"
        return "flux2_iclight" if self.relight_iclight else "flux2"

    @model_validator(mode="after")
    def validate_mode(self):
        if self.mode == "prompt" and not (self.prompt or "").strip():
            raise ValueError("Prompt is required")
        if self.mode == "reference" and self.product_id is None and not self.reference_image:
            raise ValueError("Select a reference product")
        return self


class FurnitureProductRequest(BaseModel):
    image: str = Field(min_length=1, max_length=7_000_000)
    name: str = Field(min_length=1, max_length=150)
    category: str = Field(min_length=1, max_length=100)