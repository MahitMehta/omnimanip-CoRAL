"""Provider-agnostic VLM call via litellm. Swap providers with VLM_MODEL in .env."""

import base64
import json

import cv2
import litellm

from .config import ROOT, VLM_MODEL, VLM_REASONING

PROMPTS = ROOT / "omnimanip" / "prompts"
SETTINGS = {
    "model": VLM_MODEL,
    "reasoning_effort": VLM_REASONING,
}  # every call's; saved as <run>/vlm.json


def query(name, images=(), model=VLM_MODEL, **fields):
    """Fill prompts/<name>.txt with fields, send with RGB uint8 images, and enforce
    prompts/<name>.schema.json as structured output (paper supp. A.2); Claude gets only the prompt's own JSON
    instruction, as it refuses (no output) a strict schema like rrc's, which opens with free-form reasoning.
    Returns the parsed JSON."""
    content: list[dict] = [
        {"type": "text", "text": (PROMPTS / f"{name}.txt").read_text().format(**fields)}
    ]
    for im in images:
        png = cv2.imencode(".png", cv2.cvtColor(im, cv2.COLOR_RGB2BGR))[1].tobytes()
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64," + base64.b64encode(png).decode()
                },
            }
        )
    schema = json.loads((PROMPTS / f"{name}.schema.json").read_text())
    strict = {
        "type": "json_schema",
        "json_schema": {"name": name, "schema": schema, "strict": True},
    }
    r = litellm.completion(
        model=model,
        messages=[{"role": "user", "content": content}],
        reasoning_effort=VLM_REASONING,
        **({} if model.startswith("anthropic/") else {"response_format": strict}),
    )
    assert isinstance(r, litellm.ModelResponse)
    text = r.choices[0].message.content
    if not text:
        raise RuntimeError(
            f"{name}: no reply (finish_reason={r.choices[0].finish_reason})"
        )
    # without the strict schema (Claude) the JSON may come fenced or with prose around it: the first value in
    # its ```json fence, else in the reply
    fence = text.find("```json") + 1
    starts = [i for i in (text.find("{", fence), text.find("[", fence)) if i >= 0]
    try:
        return json.JSONDecoder().raw_decode(text, min(starts, default=0))[0]
    except json.JSONDecodeError as e:
        raise RuntimeError(
            f"{name}: no JSON in the reply ({e}): {text[:500]!r}"
        ) from None
