"""The plugin module must import cleanly (catches syntax and name errors)."""
import importlib


def test_plugin_imports():
    mod = importlib.import_module("package.recall")
    for name in [
        "RecallSearchCommand", "RecallRelatedCommand", "RecallAskCommand", "RecallDownloadModelCommand",
        "RecallPauseDownloadCommand", "RecallDeleteModelCommand", "RecallStatusCommand",
        "RecallReindexCommand", "RecallOpenLogCommand", "RecallAppendCommand", "RecallSetTextCommand",
        "RecallOpenSourceCommand", "RecallEventListener",
    ]:
        assert hasattr(mod, name), name
