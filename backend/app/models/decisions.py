"""Decision client request and response models."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field


class DecisionImage(BaseModel):
    """Validated PNG/JPEG image passed to a decision client."""

    name: str
    data: bytes = Field(repr=False)
    content_type: Literal["image/png", "image/jpeg"] = "image/png"
    width: int = Field(ge=1)
    height: int = Field(ge=1)


class ChoiceQuestion(BaseModel):
    """Select exactly one option from `criteria`."""

    type: Literal["choice"] = "choice"
    instructions: str
    criteria: dict[str, str | None] = Field(min_length=1)


class NoulQuestion(BaseModel):
    """Evaluate a yes/no proposition, returning probability 0..1."""

    type: Literal["noul"] = "noul"
    instructions: str
    true_description: str | None = None
    false_description: str | None = None


class BoxQuestion(BaseModel):
    """Locate a visual target in an image (always paired with a Noul presence check)."""

    type: Literal["box"] = "box"
    instructions: str
    image_name: str | None = None


class ScoreQuestion(BaseModel):
    """Rate input along ordered rubric levels."""

    type: Literal["score"] = "score"
    instructions: str
    criteria: list[str] = Field(min_length=1)


DecisionQuestion = Annotated[
    ChoiceQuestion | NoulQuestion | BoxQuestion | ScoreQuestion,
    Field(discriminator="type"),
]


class BoxCoords(BaseModel):
    """Normalized bounding box edges (0.0 to 1.0 from top-left)."""

    top: float = Field(ge=0.0, le=1.0)
    bottom: float = Field(ge=0.0, le=1.0)
    left: float = Field(ge=0.0, le=1.0)
    right: float = Field(ge=0.0, le=1.0)


class ChoiceResult(BaseModel):
    """Result of a Choice question."""

    type: Literal["choice"] = "choice"
    choice: str
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float] = Field(default_factory=dict)


class NoulResult(BaseModel):
    """Result of a Noul / predicate question."""

    type: Literal["noul"] = "noul"
    noul: float = Field(ge=0.0, le=1.0)


class BoxResult(BaseModel):
    """Result of a Box question."""

    type: Literal["box"] = "box"
    box: BoxCoords
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class ScoreResult(BaseModel):
    """Result of a Score question."""

    type: Literal["score"] = "score"
    score: float
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float] = Field(default_factory=dict)


class RefusalResult(BaseModel):
    """Represents a refused or unsupported decision question."""

    type: Literal["refusal"] = "refusal"
    reason: str = "unsupported"


DecisionResult = Annotated[
    ChoiceResult | NoulResult | BoxResult | ScoreResult | RefusalResult,
    Field(discriminator="type"),
]


class BatchDecisionResponse(BaseModel):
    """Typed output of evaluating a batch of questions against browser state."""

    provider: str
    model: str
    answers: dict[str, DecisionResult]
    latency_ms: float = 0.0
    input_tokens: int | None = None
    output_tokens: int | None = None
    raw_metadata: dict[str, Any] = Field(default_factory=dict)
