"""Errors the user can act on, as opposed to bugs."""


# base class for problems the user can fix (bad dataset, bad input); the CLI reports these as plain
# messages
class DvxUserError(ValueError):
    """Input or state problems the user can fix."""
