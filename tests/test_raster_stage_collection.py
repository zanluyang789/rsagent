from pathlib import Path

from agent.config import Settings
from agent.registry import ToolContext
from agent.schemas import TaskRequest
from agent.tools.raster_workflows import raster_stage_collection


def _context(tmp_path: Path) -> ToolContext:
    return ToolContext(
        task=TaskRequest(prompt="汇集多景光学影像"),
        output_dir=str(tmp_path / "output"),
        node_id="stage",
        settings=Settings(output_root=tmp_path / "state"),
    )


def test_raster_stage_collection_copies_when_links_are_unavailable(
    tmp_path: Path,
    monkeypatch,
) -> None:
    source = tmp_path / "input" / "Tile_12_wgs84.tif"
    source.parent.mkdir()
    source.write_bytes(b"raster-bytes")
    Path(f"{source}.aux.xml").write_text("<xml/>", encoding="utf-8")

    def deny_link(*_args, **_kwargs):
        raise OSError("links disabled")

    monkeypatch.setattr(Path, "symlink_to", deny_link)
    monkeypatch.setattr(Path, "hardlink_to", deny_link)

    result = raster_stage_collection(
        _context(tmp_path),
        {"rasters": [str(source)]},
        {"include_sidecars": True},
    )

    staged = Path(result.artifacts[0].uri)
    assert (staged / source.name).read_bytes() == b"raster-bytes"
    assert Path(f"{staged / source.name}.aux.xml").read_text(encoding="utf-8") == "<xml/>"
    assert result.metrics["raster_count"] == 1
    assert result.metrics["staging_methods"] == {"symlink": 0, "hardlink": 0, "copy": 2}
    assert any("自动复制" in warning for warning in result.warnings)


def test_raster_stage_collection_can_disable_copy_fallback(
    tmp_path: Path,
    monkeypatch,
) -> None:
    source = tmp_path / "Tile_9_wgs84.tif"
    source.write_bytes(b"raster")

    def deny_link(*_args, **_kwargs):
        raise OSError("links disabled")

    monkeypatch.setattr(Path, "symlink_to", deny_link)
    monkeypatch.setattr(Path, "hardlink_to", deny_link)

    try:
        raster_stage_collection(
            _context(tmp_path),
            {"rasters": [str(source)]},
            {"copy_fallback": False},
        )
    except RuntimeError as exc:
        assert "copy_fallback=false" in str(exc)
    else:
        raise AssertionError("expected RuntimeError when copy fallback is disabled")


def test_raster_stage_collection_reports_underlying_copy_error(
    tmp_path: Path,
    monkeypatch,
) -> None:
    source = tmp_path / "Tile_13_wgs84.tif"
    source.write_bytes(b"raster")

    def deny_link(*_args, **_kwargs):
        raise OSError("links disabled")

    def deny_copy(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "symlink_to", deny_link)
    monkeypatch.setattr(Path, "hardlink_to", deny_link)
    monkeypatch.setattr("agent.tools.raster_workflows.shutil.copy2", deny_copy)

    try:
        raster_stage_collection(
            _context(tmp_path),
            {"rasters": [str(source)]},
            {},
        )
    except RuntimeError as exc:
        message = str(exc)
        assert "No space left on device" in message
        assert "源文件大小=" in message
        assert "输出文件系统剩余=" in message
    else:
        raise AssertionError("expected the underlying copy error to be reported")
