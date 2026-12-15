from . import image, office, pdf, text  # noqa: F401
# audio and video import heavy deps (faster-whisper, scenedetect) lazily inside
# their functions, so importing the package stays cheap.
