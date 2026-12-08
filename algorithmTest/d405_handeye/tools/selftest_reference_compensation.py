"""Offline functional checks for step 5 tool/base compensation and fresh export."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5.QtWidgets import QApplication
from calib import reference_registration as rr
from ui.panels.reference_panel import ReferencePanel
from ui.main_window import MainWindow
from utils import transforms


def main():
    app = QApplication.instance() or QApplication([])
    contact = np.array([[-0.6, 0.1, -0.5], [-0.55, 0.12, -0.51], [-0.5, 0.08, -0.49]])
    base_settings = {"tcp_pose": [0, 0, 373, 0, 0, 0], "orientation_mode": "base_negative_z",
                     "base_position_enabled": True, "base_position_xyyaw_mm_deg": [-300, 50, 90]}
    # Independent inverse for captureBase<-currentBase: yaw +90deg and translation(-.3,.05).
    current_from_capture = np.array([[0., 1., 0., -0.05], [-1., 0., 0., -0.3],
                                     [0., 0., 1., 0.], [0., 0., 0., 1.]])
    expected_contact = contact @ current_from_capture[:3, :3].T + current_from_capture[:3, 3]
    settings = rr.TrajectorySettings.from_params(base_settings)
    generated = rr.build_flange_trajectory([contact], contact, np.eye(4), settings=settings)
    np.testing.assert_allclose(generated["tool_matrices"][:, :3, 3], expected_contact, atol=1e-12)
    np.testing.assert_allclose(generated["flange_matrices"][:, :3, 3], expected_contact + [0, 0, 0.373], atol=1e-12)
    tcp = transforms.pose_to_matrix([0, 0, 0.373, 0, 0, 0])
    np.testing.assert_allclose(generated["flange_matrices"] @ tcp, generated["tool_matrices"], atol=1e-12)
    # Disabling base compensation must ignore retained nonzero motion fields.
    disabled = rr.build_flange_trajectory([contact], contact, np.eye(4), settings=rr.TrajectorySettings.from_params(
        dict(base_settings, base_position_enabled=False)))
    np.testing.assert_allclose(disabled["tool_matrices"][:, :3, 3], contact, atol=1e-12)

    with tempfile.TemporaryDirectory(prefix="step5_compensation_") as tmp:
        directory = Path(tmp)
        a = rr.save_tool_tcp(directory / "tool_tcp.json", base_settings["tcp_pose"])
        b = rr.save_base_position(directory / "base.json", True, [-300, 50, 90], source_path="captured.npz")
        assert rr.load_tool_tcp(a["path"])["pose_mm_deg"] == [0, 0, 373, 0, 0, 0]
        assert rr.load_base_position(b["path"])["source_cloud"] == "captured.npz"
        np.testing.assert_allclose(np.linalg.inv(b["matrix"]), current_from_capture, atol=1e-12)
        for invalid in ([0, 0, 373], [0, 0, float("nan"), 0, 0, 0]):
            try:
                rr.save_tool_tcp(directory / "invalid.json", invalid)
            except rr.ReferenceRegistrationError:
                pass
            else:
                raise AssertionError("Invalid TCP accepted")
        bad = json.loads(Path(a["path"]).read_text())
        bad["T_flange_from_tool"][2][3] = 373  # 1000x unit conflict must be rejected.
        Path(a["path"]).write_text(json.dumps(bad))
        try:
            rr.load_tool_tcp(a["path"])
        except rr.ReferenceRegistrationError:
            pass
        else:
            raise AssertionError("Contradictory TCP matrix accepted")

        panel = ReferencePanel()
        assert panel.tcp_spins[2].value() == 373
        assert not panel.chk_base_position.isChecked()
        panel.set_tool_tcp(rr.save_tool_tcp(directory / "tcp.json", base_settings["tcp_pose"]))
        panel.set_base_position(b)
        assert panel.params()["base_position_xyyaw_mm_deg"] == [-300, 50, 90]
        loaded = {"source": {"xyz": contact, "rgb": None, "unit": "m"},
                  "reference": {"xyz": contact, "rgb": None, "unit": "m"},
                  "trajectory": {"segments": [contact]}}
        registration = {"T_base_from_reference": np.eye(4), "T_reference_from_base": np.eye(4),
                        "reference_aligned": contact, "source_points_used": contact,
                        "metrics": {"median_mm": 0, "within_10mm": 1}}
        panel.set_loaded(loaded)
        panel.set_registration(registration)
        panel.set_trajectory(generated)
        # Both scene cloud and target path must be in current Base, not mixed frames.
        np.testing.assert_allclose(panel.cloud._paths[0], expected_contact + [0, 0, 0.373])
        np.testing.assert_allclose(panel.cloud._points[:len(contact)], expected_contact)
        panel.tcp_spins[2].setValue(250)
        assert panel._trajectory is None and panel.trajectory_table.table.rowCount() == 0
        panel.edit_source.setText("a_new_scan.npz")
        assert not panel.chk_base_position.isChecked()
        panel.resize(1350, 3000)
        panel.show(); app.processEvents()
        screenshot_dir = Path(os.environ.get("STEP5_TEST_OUTPUT", tempfile.gettempdir()))
        panel._tcp_card.grab().save(str(screenshot_dir / "step5_tcp_card.png"))
        panel._base_card.grab().save(str(screenshot_dir / "step5_base_card.png"))

        # Invoke the actual export handler with a deliberately stale cached trajectory.
        class FakeWorker:
            def __init__(self, job, parent=None):
                self.job = job

        class Harness:
            _reference_data = loaded
            _reference_registration = registration
            _reference_trajectory = disabled
            reference_panel = panel
            def log(self, *_args): pass
            def _reference_inputs_current(self, _params): return True
            def _save_reference_compensation(self, _params): return True
            def _start_reference_worker(self, worker, done, _label):
                done(worker.job(lambda *_args: None, self.log))

        harness = Harness()
        class FakePreferences:
            def __init__(self, *_args): pass
            def setValue(self, *_args): pass
        persisted_params = dict(base_settings, tcp_config_path=str(directory / "persist_tcp.json"),
                                base_config_path=str(directory / "persist_base.json"), source_path="captured.npz")
        with patch("ui.main_window.QSettings", FakePreferences):
            assert MainWindow._save_reference_compensation(harness, persisted_params)
            panel.tcp_spins[2].setValue(42)
            MainWindow._do_reference_tcp_load(harness, persisted_params)
            MainWindow._do_reference_base_load(harness, persisted_params)
        assert panel.tcp_spins[2].value() == 373
        assert panel.chk_base_position.isChecked()
        assert panel.params()["base_position_xyyaw_mm_deg"] == [-300, 50, 90]
        export_params = dict(base_settings, paths_reference=[contact.tolist()], output_dir=str(directory / "export"))
        with patch("calib.reference_worker.ReferenceWorker", FakeWorker):
            MainWindow._do_reference_export(harness, export_params)
        exported = json.loads((directory / "export/flange_trajectory.json").read_text(encoding="utf-8"))
        np.testing.assert_allclose(exported["T_base_from_reference"], current_from_capture, atol=1e-12)
        first = exported["segments"][0]["poses"][0]
        np.testing.assert_allclose(np.array(first["T_base_from_flange"])[:3, 3], expected_contact[0] + [0, 0, 0.373])
        assert exported["settings"]["tcp_pose"][2] == 0.373
        assert exported["tcp_compensation_applied"] is True
        import open3d as o3d
        aligned = np.asarray(o3d.io.read_point_cloud(str(directory / "export/reference_aligned_base.ply")).points)
        np.testing.assert_allclose(aligned, expected_contact, atol=1e-12)
        poly = rr.load_poly(directory / "export/trajectory_base.poly")
        # load_poly returns a metadata dict including segments.
        np.testing.assert_allclose(poly["segments"][0], expected_contact, atol=1e-8)
        # Change TCP after preview and export again: derive from contact points, never accumulate offsets.
        export_params["tcp_pose"] = [0, 0, 250, 0, 0, 0]
        with patch("calib.reference_worker.ReferenceWorker", FakeWorker):
            MainWindow._do_reference_export(harness, export_params)
        again = json.loads((directory / "export/flange_trajectory.json").read_text(encoding="utf-8"))
        np.testing.assert_allclose(np.array(again["segments"][0]["poses"][0]["T_base_from_flange"])[:3, 3],
                                   expected_contact[0] + [0, 0, 0.250])
        panel.close()
    print("PASS: TCP 373mm, base translation/yaw inverse, disabled mode, config roundtrip/validation")
    print("PASS: UI defaults/load/invalidation/new-scan reset and current-Base preview")
    print("PASS: real export handler ignores stale cache; matrices/cloud/poly/TCP agree; repeated export is not cumulative")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
