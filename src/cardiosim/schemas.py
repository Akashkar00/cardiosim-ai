"""Typed contracts shared by the planner, simulator, sweep engine and dashboard (Pydantic v2).

* `PARAMETERS` is the single registry of what a scenario may change.
* `CompareRequest` / `SweepRequest` are the arguments of the planner's two tools; their JSON
  schemas are sent to Claude as strict tool definitions.
* `ScenarioPlan` is the validated plan every downstream node consumes. Build it with
  `ScenarioPlan.from_request(...)`, which drops unknown parameters and clamps every value to its
  supported range, recording each adjustment in `notes`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


@dataclass(frozen=True)
class ParamSpec:
    path: tuple[str, ...]     # location in the engine's default parameters
    label: str                # human label
    symbol: str               # model symbol
    lo: float                 # smallest allowed factor
    hi: float                 # largest allowed factor
    group: Literal["resistance", "compliance", "contractility"]


PARAMETERS: dict[str, ParamSpec] = {
    "systemic_arterial_resistance": ParamSpec(("circulation", "SYS", "R_AR"),
                                              "Systemic arterial resistance", "R_AR,SYS", 0.2, 4.0,
                                              "resistance"),
    "systemic_venous_resistance": ParamSpec(("circulation", "SYS", "R_VEN"),
                                            "Systemic venous resistance", "R_VEN,SYS", 0.2, 4.0,
                                            "resistance"),
    "pulmonary_arterial_resistance": ParamSpec(("circulation", "PUL", "R_AR"),
                                               "Pulmonary arterial resistance", "R_AR,PUL", 0.2,
                                               4.0, "resistance"),
    "pulmonary_venous_resistance": ParamSpec(("circulation", "PUL", "R_VEN"),
                                             "Pulmonary venous resistance", "R_VEN,PUL", 0.2, 4.0,
                                             "resistance"),
    "systemic_arterial_compliance": ParamSpec(("circulation", "SYS", "C_AR"),
                                              "Systemic arterial compliance", "C_AR,SYS", 0.25, 4.0,
                                              "compliance"),
    "pulmonary_arterial_compliance": ParamSpec(("circulation", "PUL", "C_AR"),
                                               "Pulmonary arterial compliance", "C_AR,PUL", 0.25,
                                               4.0, "compliance"),
    "lv_contractility": ParamSpec(("chambers", "LV", "EA"), "LV contractility (active elastance)",
                                  "EA,LV", 0.3, 2.0, "contractility"),
    "rv_contractility": ParamSpec(("chambers", "RV", "EA"), "RV contractility (active elastance)",
                                  "EA,RV", 0.3, 2.0, "contractility"),
}
ParamName = Literal[
    "systemic_arterial_resistance", "systemic_venous_resistance",
    "pulmonary_arterial_resistance", "pulmonary_venous_resistance",
    "systemic_arterial_compliance", "pulmonary_arterial_compliance",
    "lv_contractility", "rv_contractility",
]
HR_LIMITS_BPM = (48.0, 180.0)
SWEEP_STEPS = (3, 9)


# ------------------------------------------------------------------------------- tool inputs
class Change(BaseModel):
    model_config = ConfigDict(extra="forbid")
    parameter: ParamName = Field(description="Which model parameter to change.")
    factor: float = Field(
        description="Multiplier relative to baseline: +50% -> 1.5, halve -> 0.5.")


class CompareRequest(BaseModel):
    """Run baseline and one modified circulation and compare them."""
    model_config = ConfigDict(extra="forbid")
    changes: list[Change] = Field(
        description="Parameter changes; empty if only heart rate changes.")
    heart_rate_bpm: float | None = Field(
        description="New heart rate in bpm, or null to keep 75 bpm.")
    rationale: str = Field(description="One short sentence on how the request was interpreted.")


class SweepRequest(BaseModel):
    """Run one parameter over a range of factors to measure haemodynamic sensitivity."""
    model_config = ConfigDict(extra="forbid")
    parameter: ParamName = Field(description="Which parameter to sweep.")
    start: float = Field(description="First factor relative to baseline, e.g. 0.5.")
    stop: float = Field(description="Last factor relative to baseline, e.g. 2.0.")
    steps: int = Field(description="Number of factors including both ends (3 to 9).")
    heart_rate_bpm: float | None = Field(description="Fixed heart rate in bpm, or null for 75 bpm.")
    rationale: str = Field(description="One short sentence on how the request was interpreted.")


# ------------------------------------------------------------------------------- the plan
class Sweep(BaseModel):
    parameter: ParamName
    factors: list[float]


class ScenarioPlan(BaseModel):
    kind: Literal["compare", "sweep"]
    changes: dict[str, float] = Field(default_factory=dict)   # parameter -> factor (compare)
    heart_rate_hz: float | None = None
    sweep: Sweep | None = None
    rationale: str = ""
    source: Literal["claude", "regex"] = "regex"
    notes: list[str] = Field(default_factory=list)            # clamps and dropped items

    @staticmethod
    def _clamp(name: str, x: float, notes: list[str]) -> float:
        spec = PARAMETERS[name]
        y = min(max(x, spec.lo), spec.hi)
        if y != x:
            notes.append(f"{name} factor {x:g} clamped to {y:g}")
        return y

    @staticmethod
    def _hr(bpm: float | None, notes: list[str]) -> float | None:
        if bpm is None or not math.isfinite(bpm) or bpm <= 0:
            return None
        lo, hi = HR_LIMITS_BPM
        y = min(max(bpm, lo), hi)
        if y != bpm:
            notes.append(f"heart rate {bpm:g} bpm clamped to {y:g}")
        return y / 60.0

    @classmethod
    def from_request(cls, req: CompareRequest | SweepRequest, source: Literal["claude", "regex"],
                     ) -> "ScenarioPlan":
        notes: list[str] = []
        hr = cls._hr(req.heart_rate_bpm, notes)
        if isinstance(req, CompareRequest):
            changes: dict[str, float] = {}
            for c in req.changes:
                if not math.isfinite(c.factor) or c.factor <= 0:
                    notes.append(f"{c.parameter} factor {c.factor:g} ignored (must be > 0)")
                    continue
                changes[c.parameter] = cls._clamp(c.parameter, c.factor, notes)
            return cls(kind="compare", changes=changes, heart_rate_hz=hr,
                       rationale=req.rationale[:300], source=source, notes=notes)
        lo, hi = sorted((req.start, req.stop))
        lo = cls._clamp(req.parameter, lo if lo > 0 else PARAMETERS[req.parameter].lo, notes)
        hi = cls._clamp(req.parameter, hi, notes)
        steps = min(max(int(req.steps), SWEEP_STEPS[0]), SWEEP_STEPS[1])
        if steps != req.steps:
            notes.append(f"sweep steps {req.steps} clamped to {steps}")
        factors = [lo] if hi == lo else [lo + (hi - lo) * i / (steps - 1) for i in range(steps)]
        return cls(kind="sweep", sweep=Sweep(parameter=req.parameter, factors=factors),
                   heart_rate_hz=hr, rationale=req.rationale[:300], source=source, notes=notes)


def tool_schema(model: type[BaseModel]) -> dict:
    """Strict-compatible JSON schema: inline $defs, every property required, no extras."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def resolve(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return resolve(defs[node["$ref"].split("/")[-1]])
            out = {k: resolve(v) for k, v in node.items() if k != "title"}
            if out.get("type") == "object" and "properties" in out:
                out["required"] = list(out["properties"])
                out["additionalProperties"] = False
            return out
        if isinstance(node, list):
            return [resolve(v) for v in node]
        return node

    return resolve(schema)
