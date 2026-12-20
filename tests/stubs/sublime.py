"""Minimal stand-in for Sublime's API so the plugin can be imported in tests."""

HIDE_ON_MOUSE_MOVE_AWAY = 2
ENCODED_POSITION = 1

_settings = {}


class Settings(dict):
    def get(self, key, default=None):  # noqa: D401
        return dict.get(self, key, default)

    def set(self, key, value):
        self[key] = value

    def erase(self, key):
        self.pop(key, None)


def load_settings(name):
    return _settings.setdefault(name, Settings())


def save_settings(name):
    pass


def set_timeout(fn, delay=0):
    pass


def set_timeout_async(fn, delay=0):
    pass


def windows():
    return []


def active_window():
    return None


def status_message(msg):
    pass


def ok_cancel_dialog(msg, ok_title=""):
    return False


def message_dialog(msg):
    pass


class Region(object):
    def __init__(self, a, b=None):
        self.a = a
        self.b = a if b is None else b


class QuickPanelItem(object):
    def __init__(self, trigger, details="", annotation="", kind=None):
        self.trigger = trigger
        self.details = details
        self.annotation = annotation


class View(object):
    def __init__(self, id):
        self._id = id

    def is_valid(self):
        return False
