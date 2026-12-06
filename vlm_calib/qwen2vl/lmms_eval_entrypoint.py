#!/usr/bin/env python3
"""Run pinned lmms-eval v0.4 with anonymous access to public task datasets.

ATV's official task YAML files occasionally request ``token=True`` for public
repositories.  This transport-only shim lets those requests run on a machine
without saved Hugging Face credentials.  It does not replace or mutate any ATV
task definition.
"""

from __future__ import annotations

import datasets


_load_dataset = datasets.load_dataset


def _anonymous_public_load_dataset(*args, **kwargs):
    if kwargs.get("token") is True:
        kwargs["token"] = False
    return _load_dataset(*args, **kwargs)


datasets.load_dataset = _anonymous_public_load_dataset

from lmms_eval.__main__ import cli_evaluate


if __name__ == "__main__":
    cli_evaluate()
