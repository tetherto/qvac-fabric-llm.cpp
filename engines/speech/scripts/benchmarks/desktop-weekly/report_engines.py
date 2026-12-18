"""Shared engine labels for saved Speech Bench pages and dashboard exports."""

QVAC = "qvac-fabric"


def canonical_engine(engine):
    """Map the retired speech engine label without renaming custom builds."""
    return QVAC if engine == QVAC + "-speech.cpp" else engine
