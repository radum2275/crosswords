# Shared model/backend construction for every script in this package.
#
# Models are defined in JSON config files rather than hardcoded here, so models
# can be added or retired by editing config instead of code. Both files hold a
# list of {"name", "model_id", "backend", ...} records:
#
#   configs/rits_models.json      -- RITS models, each with an explicit base_url
#   configs/frontier_models.json  -- models served by the IBM litellm gateway
#
# "name" is what a script's --model_id takes; a name containing a "/" that
# matches neither config is passed through verbatim as a raw litellm model id.

import importlib.util
import json
import os
import re
from pathlib import Path
from typing import Any, Union

from mellea.backends import Backend, ModelOption
from mellea.backends.litellm import LiteLLMBackend

# RITS lives in mellea_ibm, an IBM-internal package that is not on PyPI. Guard
# the import so the litellm path stays usable outside IBM infrastructure.
try:
    from mellea_ibm.rits import RITSBackend
    _HAS_RITS = True
except ImportError:
    _HAS_RITS = False

# Known litellm/aiohttp interaction; see
# https://github.com/BerriAI/litellm/issues/13251
os.environ.setdefault("DISABLE_AIOHTTP_TRANSPORT", "True")

# Mellea dropped its in-process vLLM backend (mellea.backends.vllm) in 0.8.0, so
# the local path only works with an older Mellea. Checked via find_spec so the
# --list_models flag does not have to import anything.
_HAS_MELLEA_VLLM = importlib.util.find_spec("mellea.backends.vllm") is not None


def _has_vllm() -> bool:
    """
    True if the `vllm` package is importable.

    Checked via find_spec rather than a real import: importing vllm is slow and
    allocates GPU resources, and we only need to know whether it is present.
    """
    return importlib.util.find_spec("vllm") is not None


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
RITS_CONFIG = CONFIG_DIR / "rits_models.json"
FRONTIER_CONFIG = CONFIG_DIR / "frontier_models.json"
# CurveBender (CB) litellm gateway. Same litellm path as the frontier models, but
# its records name their own credential variables (base_url_env / token_env).
CB_CONFIG = CONFIG_DIR / "cb_models.json"
LOCAL_CONFIG = CONFIG_DIR / "local_models.json"

_TRAILING_COMMAS_RE = re.compile(r",(\s*[}\]])")


def load_json_utf8_relaxed(path: Union[str, "os.PathLike"]) -> Any:
    """
    Load a JSON file containing Unicode (e.g., Romanian diacritics) reliably.
    Also tolerates a common non-standard JSON issue: trailing commas before
    } or ].
    """
    # utf-8-sig removes BOM if present, while still handling normal UTF-8
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        text = f.read()

    # Remove trailing commas before closing braces/brackets
    text = _TRAILING_COMMAS_RE.sub(r"\1", text)

    return json.loads(text)


def load_model_config(path: Union[str, "os.PathLike"]) -> dict[str, dict[str, Any]]:
    """
    Load a model config file into a {name: record} dict.

    A missing file is not fatal: it just means that family of models is
    unavailable, so the other backend still works. Returns {} in that case.
    """
    if not os.path.exists(path):
        return {}
    try:
        records = load_json_utf8_relaxed(path)
    except (OSError, ValueError) as e:
        raise RuntimeError(f"Could not parse model config {path}: {e}")

    if not isinstance(records, list):
        raise RuntimeError(f"Model config {path} must contain a JSON list.")  # noqa: TRY004 -- callers catch RuntimeError

    models: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict):
            raise RuntimeError(f"Model config {path} has a non-object entry.")  # noqa: TRY004 -- callers catch RuntimeError
        for field in ("name", "model_id"):
            if not str(record.get(field, "")).strip():
                raise RuntimeError(
                    f"Model config {path} has an entry missing '{field}': {record}"
                )
        models[record["name"]] = record
    return models


ModelConfigs = tuple[
    dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]
]


def available_models() -> ModelConfigs:
    """Return the (rits, frontier, local) model config dicts."""
    # CB models share the litellm path with the frontier models, so they are
    # merged into that dict; each record says which env vars hold its gateway.
    litellm_models = {**load_model_config(FRONTIER_CONFIG), **load_model_config(CB_CONFIG)}
    return (
        load_model_config(RITS_CONFIG),
        litellm_models,
        load_model_config(LOCAL_CONFIG),
    )


def print_models() -> None:
    """Print the configured models. Used by every script's --list_models."""
    rits_models, frontier_models, local_models = available_models()

    print(f"RITS models ({RITS_CONFIG}):")
    if rits_models:
        for name, record in rits_models.items():
            flag = "" if _HAS_RITS else "   [mellea_ibm not installed]"
            print(f"  {name:24s} {record['model_id']}{flag}")
    else:
        print("  (none configured)")

    print(f"\nModels via litellm gateways ({FRONTIER_CONFIG.name}, {CB_CONFIG.name}):")
    if frontier_models:
        for name, record in frontier_models.items():
            print(f"  {name:24s} {record['model_id']:44s} {record.get('provider', '')}")
    else:
        print("  (none configured)")

    print(f"\nLocal models via vLLM ({LOCAL_CONFIG}):")
    if local_models:
        for name, record in local_models.items():
            if not _HAS_MELLEA_VLLM:
                flag = "   [not supported by this mellea version]"
            else:
                flag = "" if _has_vllm() else "   [vllm not installed]"
            print(f"  {name:24s} {record['model_id']}{flag}")
    else:
        print("  (none configured)")


def build_backend(model_id: str, max_tokens: int = 4096) -> Backend:
    """
    Build a mellea backend for the given model name.

    The name is looked up in configs/rits_models.json first, then in
    configs/frontier_models.json. A name containing a "/" that matches neither
    is passed through verbatim as a raw litellm model id, so any model on the
    gateway can be used without touching config.
    """

    rits_models, frontier_models, local_models = available_models()
    model_options: dict[Any, Any] = {ModelOption.MAX_NEW_TOKENS: max_tokens}

    # --- RITS path -----------------------------------------------------------
    if model_id in rits_models:
        record = rits_models[model_id]
        if not _HAS_RITS:
            raise RuntimeError(
                f"--model_id '{model_id}' is a RITS model, but the 'mellea_ibm' "
                "package is not installed. It is IBM-internal and not on PyPI, "
                "so it is only importable on IBM infrastructure. Install it, or "
                "use a frontier model instead (e.g. --model_id claude-opus-4-8)."
            )
        base_url = str(record.get("base_url", "")).strip()
        if not base_url:
            raise RuntimeError(
                f"RITS model '{model_id}' has no 'base_url' in {RITS_CONFIG}."
            )
        if "RITS_API_KEY" not in os.environ:
            raise RuntimeError(
                "RITS_API_KEY is not set. It is the RITS inference key. "
                "Add it to your .env file."
            )
        # RITSBackend appends "/v1" to the endpoint itself, so pass the bare
        # base_url from config.
        return RITSBackend(
            record["model_id"],
            endpoint=base_url.rstrip("/"),
            model_options=model_options,
        )

    # --- local vLLM path -----------------------------------------------------
    if model_id in local_models:
        record = local_models[model_id]
        if not _HAS_MELLEA_VLLM:
            raise RuntimeError(
                f"--model_id '{model_id}' is a local vLLM model, but the installed "
                "Mellea has no in-process vLLM backend (LocalVLLMBackend was removed "
                "in mellea 0.8.0). Serve the model with 'vllm serve' and reach it "
                "through an OpenAI-compatible route instead, or use a RITS/frontier "
                "model."
            )
        # Mellea's LocalVLLMBackend does not support vLLM V1; it must be set
        # before vllm is imported.
        os.environ.setdefault("VLLM_USE_V1", "0")
        try:
            from mellea.backends.vllm import LocalVLLMBackend
        except ImportError as e:
            raise RuntimeError(
                f"--model_id '{model_id}' is a local vLLM model, but Mellea's vLLM "
                f"backend could not be imported: {e}. It needs both 'vllm' and "
                "'outlines' ('pip install vllm outlines'). Note LocalVLLMBackend "
                "loads model weights in-process and requires a CUDA GPU, so it is "
                "not usable on a machine without one."
            )
        # Extra per-model vLLM knobs (e.g. gpu_memory_utilization) come from the
        # config record so they can be tuned without editing code.
        model_options.update(record.get("model_options") or {})
        try:
            return LocalVLLMBackend(record["model_id"], model_options=model_options)
        except Exception as e:  # noqa: BLE001 -- vLLM fails in many ways; rewrapped below
            # vLLM loads weights here, so this is where a machine without a
            # usable GPU fails. Surface it as a configuration error rather than
            # a bare traceback from deep inside the engine.
            raise RuntimeError(
                f"Could not start the local vLLM engine for '{model_id}' "
                f"({record['model_id']}): {type(e).__name__}: {e}\n"
                "LocalVLLMBackend loads model weights in-process and needs a CUDA "
                "GPU with enough free memory. Tune the engine via 'model_options' "
                f"in {LOCAL_CONFIG} (e.g. gpu_memory_utilization, max_model_len), "
                "or use a RITS/frontier model instead."
            )

    # --- litellm gateway path ------------------------------------------------
    record = frontier_models.get(model_id, {})
    if model_id in frontier_models:
        litellm_model = record["model_id"]
    elif "/" in model_id:
        litellm_model = model_id
    else:
        known = sorted(rits_models) + sorted(frontier_models) + sorted(local_models)
        raise ValueError(
            f"Unknown --model_id '{model_id}'. Known models: "
            f"{', '.join(known) if known else '(no config files found)'}. "
            "You can also pass a raw litellm model id containing a '/' "
            "(e.g. openai/gpt-5.5). Use --list_models to see the full list."
        )

    # Which gateway: the default (frontier) one, or the one a record names, e.g.
    # the CB gateway in configs/cb_models.json.
    base_url_env = record.get("base_url_env", "ANTHROPIC_BASE_URL")
    token_env = record.get("token_env", "ANTHROPIC_AUTH_TOKEN")
    base_url = os.getenv(base_url_env)
    api_key = os.getenv(token_env)
    if not base_url:
        raise RuntimeError(
            f"{base_url_env} is not set. It must point at the litellm "
            "gateway. Add it to your .env file."
        )
    if not api_key:
        raise RuntimeError(
            f"{token_env} is not set. It is the litellm gateway API "
            "key. Add it to your .env file."
        )

    # NOTE: api_base/api_key are passed via model_options. Older Mellea stored
    # the base_url constructor argument but never forwarded it; 0.8.0 does, and
    # an api_base in model_options still takes precedence, so this works on both.
    # Mellea logs a warning that it "may drop" these two keys; that is a false
    # positive, litellm does receive them.
    model_options["api_base"] = base_url.rstrip("/")
    model_options["api_key"] = api_key
    # Per-model extras from the config record, e.g. {"reasoning_effort": "low"}
    # for reasoning models whose default thinking budget runs away.
    model_options.update(record.get("model_options", {}))

    return LiteLLMBackend(model_id=litellm_model, model_options=model_options)
