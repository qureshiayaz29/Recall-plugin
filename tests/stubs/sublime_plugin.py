class EventListener(object):
    pass


class TextCommand(object):
    def __init__(self, view=None):
        self.view = view


class WindowCommand(object):
    def __init__(self, window=None):
        self.window = window
