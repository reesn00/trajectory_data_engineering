"""Shared P1 selection and delivery services."""
from dataclasses import dataclass
from pathlib import Path

from trajectory_pipeline.assembler import builder, task_view, views
from trajectory_pipeline.executor.archive import select_archives
from trajectory_pipeline.storage import refined_dir


def selected_paths(root: Path) -> list[Path]:
    return [p for p, _reviewed in select_archives(root)]


@dataclass(frozen=True)
class Synthesis:
    root: Path
    mode: str
    sidecars: Path | None = None
    overwrite: bool = False
    include_legacy: bool = False

    @property
    def refined_dir(self) -> Path:
        return self.sidecars if self.sidecars is not None else refined_dir(self.root)

    def _inputs(self) -> dict:
        return dict(source_root=self.root, target_root=self.root,
                    archive_filter=[p.name for p in selected_paths(self.root)],
                    overwrite=self.overwrite, include_legacy=self.include_legacy,
                    prune_stale=True, refined_dir=self.refined_dir, mode=self.mode)

    def build_native(self) -> tuple[tuple[Path, ...], dict[str, int]]:
        from trajectory_pipeline.assembler.native import export_native

        return export_native(selected_paths(self.root), self.root / "native")

    def build_samples(self, *, era_filter: str = builder.ERA_ALL):
        return builder.build_all(era_filter=era_filter, **self._inputs())

    def build_views(self):
        return views.build_views_from_dir(root=self.root, overwrite=self.overwrite,
                                          include_legacy=self.include_legacy,
                                          prune_stale=True)

    def build_task_views(self, *, backfill_from_filename: bool = True):
        return task_view.build_all_task_views(
            backfill_from_filename=backfill_from_filename, **self._inputs()
        )
