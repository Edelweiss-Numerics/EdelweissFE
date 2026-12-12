#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#  ---------------------------------------------------------------------
#
#  _____    _      _              _         _____ _____
# | ____|__| | ___| |_      _____(_)___ ___|  ___| ____|
# |  _| / _` |/ _ \ \ \ /\ / / _ \ / __/ __| |_  |  _|
# | |__| (_| |  __/ |\ V  V /  __/ \__ \__ \  _| | |___
# |_____\__,_|\___|_| \_/\_/ \___|_|___/___/_|   |_____|
#
#
#  Unit of Strength of Materials and Structural Analysis
#  University of Innsbruck,
#  2017 - today
#
#  Manuel Hradsky manuel.hradsky@uibk.ac.at
#
#  This file is part of EdelweissFE.
#
#  This library is free software; you can redistribute it and/or
#  modify it under the terms of the GNU Lesser General Public
#  License as published by the Free Software Foundation; either
#  version 2.1 of the License, or (at your option) any later version.
#
#  The full text of the license can be found in the file LICENSE.md at
#  the top level directory of EdelweissFE.
#  ---------------------------------------------------------------------
"""The mortar regression decks of ``testfiles/edelweiss-only``, run as they are or weighted with the standard basis.

The decks are written for the dual basis, the default. :func:`deckDirectory` gives the directory to run a deck in:
its own for ``testFunctions="dual"``, and for ``"standard"`` a copy in which the contact weights with the standard
basis -- a deck of the penalty branch gains ``testFunctions=standard``, and a deck of the multiplier branch becomes
the augmented penalty branch (``penaltyStiffness=1e6``) with ``testFunctions=standard``, since the multipliers take
the dual basis only.
"""

import re
import shutil
from pathlib import Path

DECK_ROOT = Path(__file__).resolve().parents[1] / "testfiles" / "edelweiss-only"


def withStandardBasis(text: str) -> str:
    """The deck ``text`` with its mortar contact weighted with the standard basis."""

    if re.search(r"^formulation=penalty$", text, flags=re.M):
        converted, n = re.subn(
            r"^formulation=penalty$", "formulation=penalty\ntestFunctions=standard", text, flags=re.M
        )
    else:
        converted, n = re.subn(
            r"^cn=1000\.0$",
            "formulation=penalty\npenaltyStiffness=1e6\naugmentedLagrange=True\ntestFunctions=standard",
            text,
            flags=re.M,
        )
    if n != 1:
        raise ValueError(f"expected one mortar contact to convert, found {n}")
    return converted


def deckDirectory(deckName: str, testFunctions: str, scratch: Path) -> Path:
    """The directory to run the deck ``deckName`` in, with the given ``testFunctions`` (``scratch``: where to copy
    the deck to for ``"standard"``)."""

    if testFunctions == "dual":
        return DECK_ROOT / deckName
    if testFunctions != "standard":
        raise ValueError(f"unknown testFunctions '{testFunctions}'")
    directory = Path(scratch) / deckName
    shutil.copytree(DECK_ROOT / deckName, directory)
    deck = directory / "test.inp"
    deck.write_text(withStandardBasis(deck.read_text()))
    return directory
