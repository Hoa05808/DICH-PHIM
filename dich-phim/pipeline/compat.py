"""Ne thu vien 'av' bi Windows Application Control chan.
faster-whisper import av o dau file nhung ta truyen mang numpy vao nen khong can dung toi."""
import sys
from unittest.mock import MagicMock


def stub_av_if_blocked():
    try:
        import av  # noqa: F401
        return False
    except Exception:
        for k in list(sys.modules):
            if k == "av" or k.startswith("av."):
                del sys.modules[k]
        for name in ["av", "av.audio", "av.audio.frame", "av.audio.resampler", "av.audio.fifo",
                     "av.filter", "av.error", "av.container", "av.stream", "av.logging"]:
            sys.modules[name] = MagicMock()
        return True
