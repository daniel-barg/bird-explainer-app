"""Part schemas define the ordered landmark outputs for a dataset."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PartSchema:
    """Ordered mapping from dataset part IDs to model output slots."""

    name: str
    part_names: tuple[str, ...]
    # When omitted, retain the legacy 1-based ID convention used by CUB.
    # NABirds supplies explicit zero-based IDs (0..10).
    part_ids: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.part_ids is not None:
            if len(self.part_ids) != len(self.part_names):
                raise ValueError("part_ids and part_names must have the same length")
            if len(set(self.part_ids)) != len(self.part_ids):
                raise ValueError("Part IDs must be unique")

    @property
    def num_parts(self) -> int:
        return len(self.part_names)

    def id_to_index(self, part_id: int) -> int:
        """Map a dataset annotation ID to its zero-based output index."""
        ids = self.part_ids if self.part_ids is not None else tuple(range(1, self.num_parts + 1))
        try:
            return ids.index(part_id)
        except ValueError:
            raise ValueError(f"Part ID {part_id} is outside schema {self.name!r}")


CUB_PART_SCHEMA = PartSchema(
    name="CUB-200-2011",
    part_names=(
        "back",
        "beak",
        "belly",
        "breast",
        "crown",
        "forehead",
        "left eye",
        "left leg",
        "left wing",
        "nape",
        "right eye",
        "right leg",
        "right wing",
        "tail",
        "throat",
    ),
    part_ids=tuple(range(1, 16)),
)


def load_part_schema(dataset_path: str | Path, name: str = "custom") -> PartSchema:
    """Build a schema from a dataset's parts/parts.txt in annotation-ID order."""
    names_by_id: dict[int, str] = {}
    with (Path(dataset_path) / "parts" / "parts.txt").open() as file:
        for line in file:
            pieces = line.strip().split(maxsplit=1)
            if len(pieces) != 2:
                raise ValueError(f"Invalid part definition: {line!r}")
            part_id = int(pieces[0])
            if part_id in names_by_id:
                raise ValueError(f"Duplicate part ID {part_id}")
            names_by_id[part_id] = pieces[1]

    ordered_ids = tuple(sorted(names_by_id))
    return PartSchema(
        name=name,
        part_names=tuple(names_by_id[part_id] for part_id in ordered_ids),
        part_ids=ordered_ids,
    )
