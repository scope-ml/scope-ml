"""
Roman WFI light curves from local exports in the Rubin DP2 layout.

Roman has no forced-photometry service yet, so light curves built from the
per-visit L3 skycell catalogs are written in the same one-row-per-(object,
visit) layout as the Rubin DP2 export and read with the same code.
"""

import os

from .rubin import RubinLocalDP2Client

# Roman WFI imaging filters. The IDs stay clear of ZTF/Rubin (0-5) and WISE (10-13).
ROMAN_WFI_BAND_MAP = {
    "f062": 20,
    "f087": 21,
    "f106": 22,
    "f129": 23,
    "f146": 24,
    "f158": 25,
    "f184": 26,
    "f213": 27,
}


class RomanLocalClient(RubinLocalDP2Client):
    """
    Client for Roman WFI light curves in a local DP2-layout parquet export.

    Each row is one ``(diaObjectId, visit)`` measurement with ``band`` set to
    the lowercase WFI filter name, ``psfFlux``/``psfFluxErr`` in nJy,
    ``expMidptMJD``, ``ra``/``dec``, ``detector`` and the DP2 flag columns.

    Parameters
    ----------
    data_path : str
        Path to the export, or to a directory containing exactly one parquet
        file.
    band_map : dict, optional
        Mapping from band name to integer filter ID. Defaults to
        ``ROMAN_WFI_BAND_MAP``.
    flux_column : str, optional
        ``'psfFlux'`` (default) or ``'psfDiffFlux'``.
    dedupe : bool, optional
        Drop repeated ``(diaObjectId, visit)`` rows. Default True.
    """

    #: Value of the ``survey`` column in generated features.
    survey = "roman"

    def __init__(self, data_path, band_map=None, flux_column="psfFlux", dedupe=True):
        super().__init__(
            data_path,
            band_map=band_map or ROMAN_WFI_BAND_MAP,
            flux_column=flux_column,
            dedupe=dedupe,
        )


def make_roman_client(config=None):
    """
    Create a RomanLocalClient from a config section.

    Parameters
    ----------
    config : dict, optional
        Roman config section (e.g., from ``config['roman']``). ``data_path``
        falls back to the ``ROMAN_DATA_PATH`` environment variable.

    Returns
    -------
    RomanLocalClient
    """
    config = config or {}
    data_path = config.get("data_path") or os.environ.get("ROMAN_DATA_PATH")
    if not data_path:
        raise ValueError(
            "The Roman backend reads a local export; set roman.data_path "
            "(or ROMAN_DATA_PATH) to a DP2-layout parquet file."
        )
    return RomanLocalClient(
        data_path=data_path,
        band_map=config.get("band_map"),
        flux_column=config.get("flux_column", "psfFlux"),
    )
