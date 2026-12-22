"""Offline tests for the four-stage workflow coordinator.

These tests deliberately inject a service and never instantiate a camera,
robot SDK, Qt window or controller connection.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import unittest

ROOT = Path(__file__).resolve().parents[1] / "d405_handeye"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from workflow_pipeline import (WorkflowConfig, WorkflowError, _merged_cloud_from_config,
                               _program_from_config, execute, run_all)


def _config(tmp_path: Path, **updates):
    data = {"schema": "cleanbot.algorithm_workflow.v1",
            "output_root": str(tmp_path / "out"),
            "positions_file": str(tmp_path / "vis1.json"),
            "speed_percent": 5, "frequency_hz": 200}
    data.update(updates)
    path = tmp_path / "workflow.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return WorkflowConfig.load(path)


class WorkflowPipelineTests(unittest.TestCase):
  def setUp(self):
    import tempfile
    self._tmp = tempfile.TemporaryDirectory()
    self.tmp_path = Path(self._tmp.name)

  def tearDown(self):
    self._tmp.cleanup()

  def test_motion_stages_require_fresh_confirmation(self):
    cfg = _config(self.tmp_path)
    with self.assertRaisesRegex(WorkflowError, "操作者授权"):
        execute(cfg, program_path=self.tmp_path / "missing.json")


  def test_execute_uses_injected_service_without_hardware(self):
    tmp_path = self.tmp_path
    program = tmp_path / "program.json"
    program.write_text("{}", encoding="utf-8")
    cfg = _config(tmp_path, program=str(program))

    class FakeConfig:
        ip = "127.0.0.1"
        port = 8080
        speed_percent = 5
        canfd_frequency_hz = 200

    class FakeService:
        config = FakeConfig()
        client = object()

        def import_program(self, path):
            assert Path(path) == program.resolve()
            return {"base_xyyaw_mm_deg": [0, 0, 0]}

        def configure(self, **kwargs):
            self.kwargs = kwargs

        def set_execution_mode(self, mode):
            assert mode == "canfd_stream"

        def set_canfd_frequency(self, value):
            self.frequency = value

        def set_canfd_interpolation(self, value):
            self.interpolate = value

        def connect(self):
            self.connected = True

        def execute_checked(self, **kwargs):
            assert kwargs["operator_confirmed"] is True
            assert kwargs["controller_identity_confirmed"] is True
            return {"completed": True, "physical_motion_sent": False}

    result = execute(cfg, service=FakeService(), operator_confirmed=True,
                     controller_identity_confirmed=True)
    self.assertEqual(result["stage"], "execute")
    self.assertEqual(result["frequency_hz"], 200)


  def test_latest_merged_cloud_is_selected_by_mtime(self):
    tmp_path = self.tmp_path
    positions = tmp_path / "vis1.json"
    positions.write_text("{}", encoding="utf-8")
    old = tmp_path / "scan_001" / "stitched" / "merged.npz"
    new = tmp_path / "scan_002" / "stitched" / "merged.npz"
    old.parent.mkdir(parents=True); new.parent.mkdir(parents=True)
    old.write_bytes(b"old"); new.write_bytes(b"new")
    import os, time
    os.utime(old, (time.time() - 10, time.time() - 10))
    cfg = _config(tmp_path, merged_cloud="latest")
    self.assertEqual(_merged_cloud_from_config(cfg), new.resolve())

  def test_program_falls_back_to_latest_saved_export_when_path_is_empty(self):
    tmp_path = self.tmp_path
    output = tmp_path / "ik_output"
    older = output / "execution_001" / "joint_program.json"
    newer = output / "execution_002" / "joint_program.json"
    older.parent.mkdir(parents=True)
    newer.parent.mkdir(parents=True)
    older.write_text("{}", encoding="utf-8")
    newer.write_text("{}", encoding="utf-8")
    import os, time
    old_time = time.time() - 10
    os.utime(older, (old_time, old_time))
    cfg = _config(tmp_path, ik_output=str(output), program="")
    self.assertEqual(_program_from_config(cfg), newer.resolve())

  def test_all_runs_four_stages_in_order_with_one_call(self):
    cfg = _config(self.tmp_path)
    events = []
    from unittest.mock import patch

    def capture(config, confirmed, start_index):
      events.append(("④", confirmed, start_index))
      return {"merged_cloud": "merged.npz"}

    def registration(config, source_path):
      events.append(("⑤", source_path))
      return {"registration": "registration.json"}

    def solve_stage(config, registration_path):
      events.append(("⑥", registration_path))
      return {"program": "joint_program.json"}

    def execute_stage(config, program_path, service, operator_confirmed,
                      controller_identity_confirmed):
      events.append(("⑧", program_path, operator_confirmed, controller_identity_confirmed))
      return {"completed": True}

    with patch("workflow_pipeline._capture_cli", capture), \
         patch("workflow_pipeline.register", registration), \
         patch("workflow_pipeline.solve", solve_stage), \
         patch("workflow_pipeline.execute", execute_stage):
      result = run_all(cfg, capture_confirmed=True, operator_confirmed=True,
                       controller_identity_confirmed=True, start_index=3)
    self.assertEqual([event[0] for event in events], ["④", "⑤", "⑥", "⑧"])
    self.assertEqual(events[0], ("④", True, 3))
    self.assertTrue(result["completed"])


if __name__ == "__main__":
    unittest.main()
