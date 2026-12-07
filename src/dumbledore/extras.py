"""How to install the optional packages.

The advice names the packages themselves and the Python that is running. It must never say
`pip install dumbledore[...]`: this project is not on PyPI, and the name there belongs to an
unrelated package.
"""

from __future__ import annotations

import shlex
import sys

EXTRAS = {
    "voice": ("sounddevice", "numpy", "openwakeword", "faster-whisper"),
    "speech": ("piper-tts",),
    "phone": ("starlette", "uvicorn", "cryptography", "segno"),
    "speaker": ("sherpa-onnx", "numpy"),
}


def install_command(extra: str) -> str:
    return f"{shlex.quote(sys.executable)} -m pip install {' '.join(EXTRAS[extra])}"


def missing_packages(extra: str) -> str:
    what = {
        "voice": "Voice needs",
        "speech": "Speaking needs",
        "phone": "The phone link needs",
        "speaker": "Recognising your voice needs",
    }[extra]
    return (
        f"{what} extra packages that this copy of Dumbledore does not have. Install them with:\n"
        f"{install_command(extra)}"
    )
