"""Training authorization for AirportVisionNet v1.

The default is locked. A future training entry must pass the command-line
flag or set the environment variable before any optimizer is constructed.
This module does not unlock training by itself.
"""

from __future__ import annotations

import os


AUTHORIZATION_ENV = "AIRPORTVISIONNET_V1_AUTHORIZE_TRAINING"
AUTHORIZATION_VALUE = "AUTHORIZED"


class TrainingNotAuthorized(RuntimeError):
    """Raised when a training entry is called without explicit authorization."""


def require_training_authorization(authorized: bool = False) -> None:
    """Reject training before model optimization starts.

    ``authorized`` is the ``--authorize-training`` flag. The environment
    variable is a second explicit switch for a future launcher. Either one
    must be set on purpose. An unset variable does not authorize training.
    """
    env = os.environ.get(AUTHORIZATION_ENV, "")
    if authorized or env == AUTHORIZATION_VALUE:
        return
    raise TrainingNotAuthorized(
        "AirportVisionNet v1 training is locked. Pass --authorize-training or set "
        f"{AUTHORIZATION_ENV}={AUTHORIZATION_VALUE}. No optimizer was constructed."
    )
