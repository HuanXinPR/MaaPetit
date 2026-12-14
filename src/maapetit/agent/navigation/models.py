from __future__ import annotations


class NavigationError(ValueError):
    pass


class GameWindowClosed(NavigationError):
    """The controller's game window no longer exists."""
