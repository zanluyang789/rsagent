from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import box

from agent.config import Settings
from agent.service import AnalysisAgent


def test_pv_potential_filters_north_and_calculates_energy(tmp_path: Path) -> None:
    source = tmp_path / "roofs.gpkg"
    gpd.GeoDataFrame(
        {
            "slope_deg": [10.0, 10.0, 35.0],
            "aspect_deg": [180.0, 0.0, 180.0],
            "shadow_fraction": [0.1, 0.0, 0.0],
        },
        geometry=[box(0, 0, 10, 10), box(20, 0, 30, 10), box(40, 0, 50, 10)],
        crs="EPSG:3857",
    ).to_file(source, driver="GPKG")
    settings = Settings(
        output_root=tmp_path / "out",
        model_registry_path=tmp_path / "models.json",
        allowed_data_roots=[tmp_path],
    )
    result = AnalysisAgent(settings).handle(
        {
            "taskId": "pv",
            "messageContent": {
                "prompt": "执行屋顶光伏计算",
                "inputs": [{"id": "roofs", "uri": str(source), "kind": "vector"}],
                "workflow": {
                    "name": "pv",
                    "nodes": [
                        {
                            "id": "n1",
                            "tool": "pv_potential",
                            "inputs": {"input": "asset:roofs"},
                            "arguments": {
                                "shadow_fraction_field": "shadow_fraction",
                                "specific_yield_kwh_per_kw": 1200
                            }
                        }
                    ]
                }
            }
        }
    )
    assert result.status == "completed"
    assert result.metrics["n1"]["installed_capacity_kw"] == pytest.approx(18.0)
    assert result.metrics["n1"]["annual_energy_kwh"] == pytest.approx(21_600.0)
