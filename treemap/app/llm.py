"""Claude API helpers (plain `requests`, no SDK): scene prompts and capture checks.

Nothing here logs or returns the API key. Errors are raised as LLMError with a message
that is safe to show in the UI.
"""

import base64
import json
import os
import re
from pathlib import Path

import requests

import scene

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
DEFAULT_MODEL = "claude-sonnet-5-5"
TIMEOUT_S = 180            # current models think before they answer
MAX_TOKENS = 16000         # thinking counts against this too, so keep it well above the reply size


class LLMError(Exception):
    """Message is user-presentable. `status` is the HTTP status when there was one."""

    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


# --------------------------------------------------------------------------
# API key storage (secrets.json, separate from config.json)
# --------------------------------------------------------------------------
def load_key(secrets_path):
    """Key from secrets.json, else env ANTHROPIC_API_KEY, else None."""
    try:
        with open(secrets_path) as f:
            k = json.load(f).get("anthropic_api_key")
        if isinstance(k, str) and k.strip():
            return k.strip()
    except (OSError, ValueError, AttributeError):
        pass
    k = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    return k or None


def save_key(secrets_path, key):
    """Validate and write the key (file mode 0600). Raises ValueError if it does not look like a key."""
    key = (key or "").strip() if isinstance(key, str) else ""
    if not key or not key.startswith("sk-ant-") or len(key) < 20 or re.search(r"\s", key):
        raise ValueError("That does not look like an Anthropic API key (it should start with 'sk-ant-').")
    p = Path(secrets_path)
    tmp = p.with_name(p.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({"anthropic_api_key": key}, f)
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, p)


def delete_key(secrets_path):
    try:
        os.remove(secrets_path)
    except FileNotFoundError:
        pass


def key_hint(key):
    return ("..." + key[-4:]) if key else ""


# --------------------------------------------------------------------------
# HTTP + JSON plumbing
# --------------------------------------------------------------------------
def _error_message(resp):
    detail = ""
    try:
        err = resp.json().get("error", {})
        detail = err.get("message", "") if isinstance(err, dict) else str(err)
    except ValueError:
        pass
    s = resp.status_code
    if s == 401:
        return "Claude API key was rejected (HTTP 401). Check or re-enter the key in Setup."
    if s == 403:
        return "Claude API refused the request (HTTP 403): the key may lack access to this model."
    if s == 404:
        return f"Claude API model not found (HTTP 404). Check the model name in Setup. {detail}".strip()
    if s == 429:
        return "Claude API rate limit or quota reached (HTTP 429). Wait a bit and try again."
    if s == 400:
        return f"Claude API rejected the request (HTTP 400): {detail or 'bad request'}"
    if s in (500, 502, 503, 504, 529):
        return f"Claude API is temporarily unavailable (HTTP {s}). Try again shortly."
    return f"Claude API error (HTTP {s}). {detail}".strip()


def call_claude(api_key, model, system, messages, max_tokens=MAX_TOKENS, effort=None):
    """POST one Messages API request; return the concatenated text of the reply.
    effort ("low"|"medium"|"high") is dropped automatically for models that do not support it."""
    if not api_key:
        raise LLMError("No Claude API key set. Add one in Setup > Claude.")
    payload = {"model": model or DEFAULT_MODEL, "max_tokens": max_tokens,
               "system": system, "messages": messages}
    if effort:
        payload["output_config"] = {"effort": effort}
    headers = {"x-api-key": api_key, "anthropic-version": API_VERSION,
               "content-type": "application/json"}
    try:
        resp = requests.post(API_URL, headers=headers, json=payload, timeout=TIMEOUT_S)
        if resp.status_code == 400 and effort and "effort" in _error_message(resp):
            payload.pop("output_config")
            resp = requests.post(API_URL, headers=headers, json=payload, timeout=TIMEOUT_S)
    except requests.Timeout:
        raise LLMError(f"Claude API timed out after {TIMEOUT_S} s. Try again.")
    except requests.RequestException as e:
        raise LLMError(f"Could not reach the Claude API ({type(e).__name__}). Is this computer online?")
    if resp.status_code != 200:
        raise LLMError(_error_message(resp), status=resp.status_code)
    try:
        reply = resp.json()
        blocks, stop = reply.get("content", []), reply.get("stop_reason")
        text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
    except (ValueError, AttributeError):
        raise LLMError("Claude API returned a response that could not be read.")
    if stop == "refusal":
        raise LLMError("Claude declined this request. Try describing it differently.")
    if stop == "max_tokens":
        raise LLMError("Claude's answer was cut off (too long). Try again or simplify the request.")
    if not text.strip():
        raise LLMError("Claude API returned an empty reply.")
    return text


def extract_json(text):
    """Parse the first balanced {...} object found in `text` (tolerates prose and code fences)."""
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except ValueError:
                        break
        start = text.find("{", start + 1)
    raise ValueError("no JSON object found in the reply")


# --------------------------------------------------------------------------
# Feature 1: scene prompts
# --------------------------------------------------------------------------
SCENE_SYSTEM = """You design light shows for a Christmas tree covered in addressable LEDs (usually a few hundred or more, on any number of strings; often RGBW, so a real warm-white LED is available). You answer with ONLY one JSON object: a "scene recipe". No prose, no markdown fences.

Tree geometry: the tree is roughly a cone. z is height, 0 = bottom, 1 = top. theta is the angle around the trunk in degrees: 270 = front (facing the room), 0 = right side seen from the front, 90 = back, 180 = left side. x/y are horizontal, r is distance from the trunk.

Every request comes with this tree's real data:
- strands: each strand's name, its number of lights, and how many of them are mapped. Lights are numbered from 0 along the wire. Lights that are not mapped stay dark, so do not build a scene on a strand with mapped 0.
- positions: for each strand, one [height, angle, radius] per light in wire order, starting at light 0: height in percent of the tree (57 means z 0.57), angle in degrees as above, radius in percent of the widest point. null = not mapped. list_every = 2 means only every 2nd light is listed (0, 2, 4, ...).
- ornaments (only when they have been located): name, height in percent, angle and glow colour of each ornament on this tree. The app knows which lights are around each one.
Use it: see where each strand runs, where lights are dense or missing, and how the tree is really shaped, and choose heights, widths, turns and targets that suit it.

Recipe format:
{"name": "short title", "description": "one sentence", "layers": [ ... up to 6 layers ... ]}
Layers are composited in order onto black. Every layer has: "type", optional "blend" ("add" default, "max", "over", "multiply"), optional "opacity" (0..1, default 1) and optional "where". "over" paints on top of what is below, "add" adds light, "multiply" tints what is below.

"where" limits a layer to some lights. Leave it out to use the whole tree. All parts are optional and a light must match every part you give:
{"strands": ["A"], "lights": [{"strand": "A", "from": 0, "to": 49}, ...], "height": [0.8, 1], "side": {"angle": 270, "width": 120}}
Use "strands" to treat strands differently, "lights" for hand-picked runs of lights (from and to are included; up to 60 runs), "height" for a slice of the tree and "side" for one side of it. Use only strand names from the data.
"where" can also be {"ornaments": {"names": ["football"], "lights": 8}}: only the lights around those ornaments ("lights" 1-30 = how many around each, 8 is a snug glow; names can be "all"). It works with every layer type, for example fire around one ornament. Prefer effects that work on the whole tree unless the request or the layout calls for a target.

Layer types and parameters (all optional; defaults are used when missing):
- solid {color}
- height_gradient {stops: [[pos 0..1, color], ...] (2-6 stops, pos 0 = bottom), scroll_speed -1..1 cycles/s (0 = static)}
- band {axis: "z"|"x"|"y"|"r", motion: "sweep"|"bounce"|"static", position 0..1 (static only), speed 0..2 cycles/s, width 0.02..0.5, softness 0..1, color}
- spiral {colors: [2-4 colors], turns 0.5..8 (twists up the tree), speed -2..2 rev/s, sharpness 0..1 (1 = hard stripes), arms 1..6 (stripes around)}
- rotating_plane {color, speed -2..2 rev/s, width 5..180 degrees, softness 0..1}
- twinkle {color, density 0..1, speed 0.1..5, min 0..1 (base glow level)}
- snow {color, density 0..1, fall_speed 0.05..1 (tree heights per second), flake_size 0.02..0.2}
- fire {intensity 0..1, speed 0.1..4, base_color (low, hot), tip_color (high, cooler)}
- pulse {color, period_s 0.5..20, min 0..1}
- rainbow {axis: "z"|"theta", speed -2..2, cycles 0.5..4}
- ornaments {names: ["football", ...] or "all", lights 1..30 (around each), color: "own" (each ornament's own colour) or a color, motion: "steady"|"pulse"|"twinkle"|"tour" (one ornament after another around the tree), period_s 0.5..30 (for tour: seconds per ornament)}. Use blend "over" and a dim base below it so the ornaments stand out. When someone names an ornament, pick the closest name from the data; use this layer only when ornaments are in the data.

Colors: "#rrggbb", [r,g,b] (0-255), or a name: warm, white, red, green, blue, gold, silver, orange, purple, pink, cyan, ice, candy red, forest green. Use "warm" for a classic warm-white look.

Guidance: keep it tasteful and not too bright (use opacity below 1 for backgrounds, e.g. 0.2-0.5 for a base glow). Usually 2-4 layers: a dim base (solid / height_gradient) plus one or two moving or sparkling layers. Slow motion looks better on a tree than fast motion. Put a base layer first with blend "add" or "over", and accents after it.

Example 1 (prompt: "classic warm twinkle"):
{"name": "Classic warm twinkle", "description": "Soft warm glow with gentle sparkles.", "layers": [{"type": "solid", "color": "warm", "opacity": 0.35}, {"type": "twinkle", "color": "warm", "density": 0.35, "speed": 0.8, "min": 0.0, "opacity": 0.9}]}

Example 2 (prompt: "slow snowfall over a deep blue tree with gold at the top"):
{"name": "Blue snowfall", "description": "Flakes drift down a midnight-blue tree with a gold crown.", "layers": [{"type": "height_gradient", "stops": [[0, "#0a1a4a"], [0.8, "#102a70"], [1, "gold"]], "opacity": 0.5}, {"type": "snow", "color": "white", "density": 0.6, "fall_speed": 0.12, "flake_size": 0.05}, {"type": "twinkle", "color": "gold", "density": 0.15, "min": 0.0, "opacity": 0.6}]}

Example 3 (prompt: "strand B red, the rest warm, and a gold star at the top"):
{"name": "Red ribbon", "description": "A red strand on a warm tree with a gold crown.", "layers": [{"type": "solid", "color": "warm", "opacity": 0.4}, {"type": "solid", "color": "red", "blend": "over", "where": {"strands": ["B"]}}, {"type": "twinkle", "color": "gold", "density": 0.8, "min": 0.5, "blend": "over", "where": {"height": [0.93, 1]}}]}

Example 4 (prompt: "make the lights around the football glow red", with a football in the ornaments):
{"name": "Football glow", "description": "A dim warm tree with a red glow around the football.", "layers": [{"type": "solid", "color": "warm", "opacity": 0.2}, {"type": "ornaments", "names": ["football"], "lights": 10, "color": "red", "motion": "steady", "blend": "over"}]}

If you are given a previous recipe and a change request, edit that recipe incrementally (keep what the user did not ask to change) and return the complete new recipe."""


def _scene_user_message(prompt, previous_recipe, tree=None):
    data = "This tree:\n" + json.dumps(tree, separators=(",", ":")) + "\n\n" if tree else ""
    if previous_recipe:
        return (data + "Current recipe:\n" + json.dumps(scene.without_spots(previous_recipe))
                + f"\n\nChange request: {prompt}\n\nReturn the complete updated recipe as one JSON object.")
    return data + f"Prompt: {prompt}\n\nReturn the recipe as one JSON object."


def generate_scene(prompt, api_key, model=None, previous_recipe=None, tree=None, ornaments=None):
    """Ask Claude for a recipe.  tree: scene.describe_tree() of the real tree. Returns (clean_recipe, warnings). One retry on invalid output."""
    prompt = (prompt or "").strip()
    if not prompt:
        raise LLMError("Describe the scene you want first.")
    messages = [{"role": "user", "content": _scene_user_message(prompt[:1000], previous_recipe, tree)}]
    strands = {s["name"]: s["lights"] for s in tree["strands"]} if tree else None
    last_problem = ""
    for attempt in (1, 2):
        text = call_claude(api_key, model, SCENE_SYSTEM, messages, effort="medium")
        try:
            return scene.validate_recipe(extract_json(text), strands, ornaments)
        except ValueError as e:
            last_problem = str(e)
            if attempt == 2:
                break
            messages += [{"role": "assistant", "content": text.strip()},
                         {"role": "user", "content": "That recipe was not valid: " + last_problem
                          + "\nReturn a corrected recipe as ONLY one JSON object."}]
    raise LLMError(f"Claude did not return a usable scene ({last_problem}). Try rephrasing.")


# --------------------------------------------------------------------------
# Feature 2: capture check (vision)
# --------------------------------------------------------------------------
CHECK_SYSTEM = """You review one calibration capture for a 3D Christmas-tree light mapper. A camera watched a string of addressable LEDs wrapped on a tree while the LEDs were lit one at a time in a dark room; a program detected each LED's pixel position. The image is the overlay: the dimmed tree photo with a coloured dot on each detected LED (small gray dots = LEDs that were not detected). The dots should trace the light strings over the tree shape.

Good capture: the whole tree is in frame and upright, most LEDs are detected, and dots lie on the tree.
Known failure modes to look for:
- camera rotated (the tree is not upright / appears sideways)
- stray detections on room lights, the ceiling, windows or reflections (dots far from the tree)
- tree not fully in frame (top or bottom or sides cut off)
- too dark or too bright / washed out
- many LEDs hidden (a large part of the tree with no dots)
- motion blur or the camera moved during capture (dots smeared or doubled)

Reply with ONLY one JSON object, no prose:
{"verdict": "good" | "usable" | "redo", "summary": "one sentence", "issues": ["..."], "tips": ["..."]}
"good" = fine to solve, "usable" = minor problems the solver can probably tolerate, "redo" = recapture before solving. Keep issues and tips short and concrete; use empty lists when there are none."""


BLINK_SYSTEM = """

This capture was made with BLINK CODES instead of one-at-a-time lighting: the LEDs are split into interleaved groups (LED i is in group i % groups); each group in turn blinked its own ID numbers while the others stayed dark, and the phone decoded the pulses. In the overlay, a green dot with a number is a decoded LED (the number is its index along the string); a small orange ring is a candidate blob that failed to decode. An optional second image is a raw phone frame with some LEDs lit. stats.groups gives candidates and decoded counts per group; stats.decode counts what happened to the tracks: dup = glow or reflection of a bulb that was found (normal, harmless, usually the largest number), weak / inconsistent / impossible = could not be read, dup_conflict = seen equally bright in two places, off_wire = too far from its neighbours on the string. Judge: are decoded dots spread over the whole visible tree or only part of it (for example only the bright lower part)? Are there many orange rings (blur, neighbours too close, camera too far, too dark or saturated)? Is the resolution/lens suitable? stats.saved_as_capture=false means the scan found too few LEDs and the previous scan was kept. Give concrete tips (distance, lens, darkness, hold still)."""


def check_capture(image_jpeg, stats, api_key, model=None, extra_images=()):
    """Send the overlay JPEG (bytes) + stats dict (+ optional extra JPEGs) to Claude; return the verdict dict."""
    b64 = base64.standard_b64encode(image_jpeg).decode()
    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}}]
    for extra in extra_images or ():
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                    "data": base64.standard_b64encode(extra).decode()}})
    content.append({"type": "text", "text": "Capture statistics:\n" + json.dumps(stats, indent=1)
                    + "\n\nReview this capture and answer with the JSON verdict."})
    system = CHECK_SYSTEM + (BLINK_SYSTEM if isinstance(stats, dict) and stats.get("method") == "blink" else "")
    text = call_claude(api_key, model, system, [{"role": "user", "content": content}],
                       effort="low")
    try:
        obj = extract_json(text)
        if not isinstance(obj, dict):
            raise ValueError("not an object")
    except ValueError:
        return {"verdict": "usable", "summary": text.strip()[:600], "issues": [], "tips": [],
                "parsed": False}
    verdict = str(obj.get("verdict", "")).strip().lower()
    if verdict not in ("good", "usable", "redo"):
        verdict = "usable"

    def as_list(v):
        if isinstance(v, str):
            v = [v]
        return [str(i)[:300] for i in v][:8] if isinstance(v, list) else []
    return {"verdict": verdict, "summary": str(obj.get("summary", ""))[:600],
            "issues": as_list(obj.get("issues")), "tips": as_list(obj.get("tips")), "parsed": True}
