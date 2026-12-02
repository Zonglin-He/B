"""Benchmark-provided semantic roles used by TRACE."""

from __future__ import annotations

from collections.abc import Sequence

PASCAL_CONTEXT_THING_CLASSES = frozenset(
    {
        "aeroplane",
        "bag",
        "bed",
        "bench",
        "bicycle",
        "bird",
        "boat",
        "book",
        "bottle",
        "bus",
        "car",
        "cat",
        "chair",
        "computer",
        "cow",
        "cup",
        "dog",
        "horse",
        "keyboard",
        "motorbike",
        "mouse",
        "person",
        "plate",
        "pottedplant",
        "sheep",
        "sofa",
        "table",
        "train",
        "truck",
        "tvmonitor",
    }
)

TRACE_ROLES = frozenset({"thing", "stuff", "background"})

CITYSCAPES_THING_CLASSES = frozenset(
    {
        "person",
        "rider",
        "car",
        "truck",
        "bus",
        "train",
        "motorcycle",
        "bicycle",
    }
)

SUPPORTED_DATASETS = frozenset(
    {
        "PascalVOC20Dataset",
        "PascalVOC21Dataset",
        "PascalContext59Dataset",
        "PascalContext60Dataset",
        "COCOObjectDataset",
        "COCOStuffDataset",
        "CityscapesDataset",
        "COCOCDDataset",
        "WaterbirdsSegDataset",
    }
)


def class_roles_for(
    dataset_name: str,
    classes: Sequence[str],
) -> tuple[str, ...]:
    """Return roles derived from the benchmark's published label taxonomy."""

    if dataset_name not in SUPPORTED_DATASETS:
        raise KeyError(f"TRACE has no semantic-role metadata for {dataset_name}")

    normalized = tuple(str(name).strip().lower() for name in classes)
    if dataset_name == "PascalVOC20Dataset":
        roles = ("thing",) * len(normalized)
    elif dataset_name in {
        "PascalVOC21Dataset",
        "COCOObjectDataset",
        "COCOCDDataset",
        "WaterbirdsSegDataset",
    }:
        roles = tuple(
            "background" if name == "background" else "thing"
            for name in normalized
        )
    elif dataset_name == "COCOStuffDataset":
        if len(normalized) != 171:
            raise ValueError(
                "COCO-Stuff roles expect 80 thing and 91 stuff categories; "
                f"received {len(normalized)} classes"
            )
        roles = ("thing",) * 80 + ("stuff",) * 91
    elif dataset_name == "CityscapesDataset":
        roles = tuple(
            "thing" if name in CITYSCAPES_THING_CLASSES else "stuff"
            for name in normalized
        )
    else:
        roles = tuple(
            "background"
            if name == "background"
            else "thing"
            if name in PASCAL_CONTEXT_THING_CLASSES
            else "stuff"
            for name in normalized
        )

    validate_class_roles(classes, roles)
    return roles


def extend_class_roles(
    base_roles: Sequence[str],
    extension_to_class: Sequence[int],
) -> tuple[str, ...]:
    """Make each vocabulary extension inherit its real class's role."""

    roles = tuple(str(role).lower() for role in base_roles)
    invalid_indices = [
        int(index)
        for index in extension_to_class
        if int(index) < 0 or int(index) >= len(roles)
    ]
    if invalid_indices:
        raise ValueError(
            f"Class-extension mapping contains invalid indices: {invalid_indices}"
        )
    return tuple(roles[int(index)] for index in extension_to_class)


def validate_class_roles(
    classes: Sequence[str],
    roles: Sequence[str],
) -> tuple[str, ...]:
    """Validate that every active text category has exactly one legal role."""

    if len(classes) != len(roles):
        raise ValueError(
            f"class_roles has {len(roles)} entries for {len(classes)} classes"
        )
    normalized = tuple(str(role).lower() for role in roles)
    invalid = sorted(set(normalized) - TRACE_ROLES)
    if invalid:
        raise ValueError(f"Unknown TRACE class roles: {invalid}")
    return normalized
