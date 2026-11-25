"""Class prompts for the proposed model.

Each list is ordered by class index. Index 0 is the negative or lowest class.
"""

ATTRIBUTE_PROMPTS = {
    "texture": [
        "Hazy ground-glass opacity with preserved underlying lung vessels and bronchial structures.",
        "A part-solid, mixed-density nodule with both a solid core and ground-glass component; neither purely GGO nor purely solid.",
        "A completely opaque and homogeneous soft-tissue density that obscures all underlying lung structures.",
    ],
    "sphericity": [
        "A thin, elongated, and linear needle-like lung lesion.",
        "A perfectly symmetrical, circular, and spherical lung nodule.",
    ],
    "spiculation": [
        "A smooth lung nodule with well-defined, rounded boundaries and no radiating spikes.",
        "A spiculated lung nodule with radiating lines extending from the margin into the surrounding parenchyma",
    ],
    "lobulation": [
        "A nodule with a smooth, continuous surface and no visible lobular divisions.",
        "A nodule with multiple outward bulges and a scalloped, wavy, or lobulated contour.",
    ],
    "margin": [
        "Fuzzy, ill-defined, and blurred margins that blend into the surrounding lung tissue.",
        "Sharp, well-defined, and distinct boundaries with high contrast against the lung.",
    ],
    "calcification": [
        "A non-calcified lung nodule without visible internal high-density foci.",
        "A calcified lung nodule with clearly visible, high-density calcific foci.",
    ],
    "subtlety": [
        "An extremely faint and nearly invisible nodule with very low contrast.",
        "A highly obvious and easily visible nodule with sharp contrast.",
    ],
    "malignancy": [
        "Imaging findings consistent with a benign lung nodule.",
        "Imaging findings suspicious for a malignant lung nodule.",
    ],
}
