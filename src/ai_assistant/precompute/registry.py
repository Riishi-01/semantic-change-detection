"""Ordered AOI registry shared by the precompute engine.

Mirrors the 11 AOIs exposed by the web viewer (Satamrai is the default).
"""

from __future__ import annotations

# Land-cover classes: code, name, RGB colour (matches pipeline output classes).
CLASS_LEGEND = [
    (1, "tree_cover", (0, 100, 0)),
    (2, "shrubland", (160, 120, 60)),
    (3, "grassland", (170, 220, 80)),
    (4, "cropland", (240, 200, 60)),
    (5, "built_up", (220, 40, 40)),
    (6, "bare_sparse", (200, 170, 140)),
    (7, "snow_ice", (170, 220, 255)),
    (8, "water", (0, 90, 255)),
    (9, "herbaceous_wetland", (0, 180, 200)),
    (10, "mangroves", (140, 80, 200)),
    (11, "moss_lichen", (110, 160, 110)),
]

CLASS_COLOURS = {name: "#{:02x}{:02x}{:02x}".format(*rgb) for _, name, rgb in CLASS_LEGEND}
CLASS_NAMES = {code: name for code, name, _ in CLASS_LEGEND}

AOIS = [
    {
        "id": "satamrai",
        "aoi": "out_hyderabad",
        "name": "Satamrai, Shamshabad, Hyderabad",
        "shortName": "Satamrai",
        "group": "hyderabad",
        "groupLabel": "Hyderabad, India",
    },
    {
        "id": "kokapet",
        "aoi": "in_kokapet_neopolis",
        "name": "Kokapet–Neopolis, Hyderabad",
        "shortName": "Kokapet–Neopolis",
        "group": "hyderabad",
        "groupLabel": "Hyderabad, India",
    },
    {
        "id": "tukkuguda",
        "aoi": "in_tukkuguda_raviryal",
        "name": "Tukkuguda–Raviryal, Hyderabad",
        "shortName": "Tukkuguda–Raviryal",
        "group": "hyderabad",
        "groupLabel": "Hyderabad, India",
    },
    {
        "id": "sunnam",
        "aoi": "in_sunnam_cheruvu",
        "name": "Sunnam Cheruvu, Hyderabad",
        "shortName": "Sunnam Cheruvu",
        "group": "hyderabad",
        "groupLabel": "Hyderabad, India",
        "note": (
            "The Dec-2026 lake surface is green/turbid and Stage 2 labels it "
            "bare_sparse rather than water — a known class-transfer limitation."
        ),
    },
    {
        "id": "uppal",
        "aoi": "in_uppal_nalla_cheruvu",
        "name": "Uppal Nalla Cheruvu, Hyderabad",
        "shortName": "Uppal Nalla Cheruvu",
        "group": "hyderabad",
        "groupLabel": "Hyderabad, India",
        "note": (
            "The water-level increase is only partly flagged by Stage 1; lake-polygon "
            "validation shows spectral water rising from 6.1% to 68.7%."
        ),
    },
    {
        "id": "amsterdam",
        "aoi": "out_amsterdam",
        "name": "Amsterdam, Netherlands",
        "shortName": "Amsterdam",
        "group": "out_of_domain",
        "groupLabel": "Out-of-domain · Europe",
    },
    {
        "id": "bordeaux",
        "aoi": "out_bordeaux",
        "name": "Bordeaux, France",
        "shortName": "Bordeaux",
        "group": "out_of_domain",
        "groupLabel": "Out-of-domain · Europe",
    },
    {
        "id": "grenoble",
        "aoi": "out_grenoble",
        "name": "Grenoble, France",
        "shortName": "Grenoble",
        "group": "out_of_domain",
        "groupLabel": "Out-of-domain · Europe",
    },
    {
        "id": "orleans",
        "aoi": "out_orleans",
        "name": "Orléans, France",
        "shortName": "Orléans",
        "group": "out_of_domain",
        "groupLabel": "Out-of-domain · Europe",
    },
    {
        "id": "32ulu",
        "aoi": "in_32ULU",
        "name": "32ULU · Vosges, France",
        "shortName": "32ULU",
        "group": "in_domain",
        "groupLabel": "In-domain · WorldCover tile",
        "note": (
            "In-domain WorldCover tile; most flagged change is grassland/cropland "
            "same-season shifts and should be checked visually."
        ),
    },
    {
        "id": "32ulv",
        "aoi": "in_32ULV",
        "name": "32ULV · Moselle border, France",
        "shortName": "32ULV",
        "group": "in_domain",
        "groupLabel": "In-domain · WorldCover tile",
    },
]

DEFAULT_AOI = "satamrai"
