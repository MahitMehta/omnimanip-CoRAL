import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

VLM_MODEL = os.getenv(
    "VLM_MODEL", "gemini/gemini-3.7-flash"
)  # any litellm model id; key read from .env by litellm
VLM_REASONING = os.getenv(
    "VLM_REASONING", "minimal"
)  # litellm reasoning_effort for every prompt (none, minimal, low, medium, high; Claude also xhigh, max)
HOST = os.getenv(
    "HOST", "100.89.37.109"
)  # the GPU box running every sidecar (CoRAL, or the isaac workstation)
# sidecar ports; request schemas in ur5e-manip-hardware/<name>_server/server.py (all msgpack except anygrasp: pickle)
SIDECARS = {
    "pose": 5667,
    "trellis2": 5669,
    # Trellis2Server-mahit (same image and mounts as Albus's, server.py forked for the run_task --low-res-mesh options)
    "trellis2_low_res": int(os.getenv("TRELLIS2_LOW_RES_PORT", "5679")),
    "sam3": 5670,
    # TripoSRServer-mahit (our triposr_server in the TRELLIS.2 image): omnimanip.run --mesh triposr
    "triposr": int(os.getenv("TRIPOSR_PORT", "5675")),
    # CuroboServer-OmniManip (same image and code as Albus's on 5671): motion.py resets and refills the ESDF, which
    # must never touch the live map his bridge feeds
    "curobo": int(os.getenv("CUROBO_PORT", "5681")),
    "any6d": 5672,
    "oriany": 5673,
    "anygrasp": int(os.getenv("ANYGRASP_PORT", "5666")),
}
