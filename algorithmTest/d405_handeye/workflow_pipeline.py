"""Four-stage Gemini 336L cleaning workflow.

This module only coordinates the existing ④/⑤/⑥/⑧ implementations.  The
calibration and IK code remains the source of truth for units, transforms and
safety checks.  Each public function writes a small JSON summary and returns a
dictionary that can be passed to the next stage or inspected before resuming.

Stage ④ and stage ⑧ can move the arm.  They therefore require an explicit
per-call confirmation.  Importing this module, loading a configuration, and
running stages ⑤/⑥ never opens a camera, controller or SDK handle.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional


class WorkflowError(RuntimeError):
    """A workflow input, stage ordering or safety-gate error."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _path(value: Any, *, name: str, required: bool = True) -> Optional[Path]:
    if value in (None, ""):
        if required:
            raise WorkflowError(f"配置缺少 {name}")
        return None
    result = Path(os.path.expandvars(str(value))).expanduser().resolve()
    if required and not result.is_file():
        raise WorkflowError(f"{name} 不存在：{result}")
    return result


def _jsonable(value: Any) -> Any:
    """Convert numpy/scalar paths in stage summaries without importing numpy."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    if hasattr(value, "item"):
        return _jsonable(value.item())
    return value


def _write_json(path: Path, value: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(value), ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")
    return path


@dataclass
class WorkflowConfig:
    """Static paths and operator-selected parameters for one workflow."""

    config_path: Path
    values: dict[str, Any]

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "WorkflowConfig":
        config_path = Path(path).expanduser().resolve()
        try:
            values = json.loads(config_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            raise WorkflowError(f"无法读取工作流配置：{config_path}：{exc}") from exc
        if not isinstance(values, dict):
            raise WorkflowError("工作流配置根节点必须是 JSON 对象")
        if values.get("schema") not in (None, "cleanbot.algorithm_workflow.v1"):
            raise WorkflowError("工作流配置 schema 不匹配")
        return cls(config_path, values)

    def get(self, name: str, default: Any = None) -> Any:
        return self.values.get(name, default)

    def file(self, name: str, *, required: bool = True) -> Optional[Path]:
        return _path(self.get(name), name=name, required=required)

    def directory(self, name: str, *, required: bool = True) -> Optional[Path]:
        value = self.get(name)
        if value in (None, ""):
            if required:
                raise WorkflowError(f"配置缺少 {name}")
            return None
        result = Path(os.path.expandvars(str(value))).expanduser().resolve()
        if required and not result.is_dir():
            raise WorkflowError(f"{name} 目录不存在：{result}")
        return result

    @property
    def output_root(self) -> Path:
        value = self.get("output_root") or str(self.config_path.parent / "workflow_runs")
        result = Path(os.path.expandvars(str(value))).expanduser().resolve()
        result.mkdir(parents=True, exist_ok=True)
        return result

    def new_run(self, stage: str) -> Path:
        configured = self.get(f"{stage}_output")
        if configured not in (None, ""):
            run = Path(os.path.expandvars(str(configured))).expanduser().resolve()
            run.mkdir(parents=True, exist_ok=True)
            return run
        run = self.output_root / f"{time.strftime('%Y%m%d_%H%M%S')}_{stage}"
        run.mkdir(parents=True, exist_ok=False)
        return run

    def confirm_token(self, key: str, expected: str) -> bool:
        return self.get(key) == expected


def _summary(stage: str, run: Path, **values: Any) -> dict[str, Any]:
    result = {"schema": "cleanbot.algorithm_workflow.stage.v1", "stage": stage,
              "created": time.strftime("%Y-%m-%d %H:%M:%S"), "run": str(run)}
    result.update(values)
    _write_json(run / "stage.json", result)
    return result


def capture_and_stitch(config: WorkflowConfig, *, runner=None, handeye=None,
                       confirmed: bool = False, start_index: int = 1,
                       positions=None, sequence=None) -> dict[str, Any]:
    """④ auto-capture at ``vis1.json`` positions and directly stitch to Base.

    ``runner`` is the already-created :class:`calib.stitch.StitchRunner` from
    the Gemini-enabled GUI.  Keeping construction outside this function avoids
    a second camera/robot owner.  The caller must run this function away from
    the Qt GUI thread because ``ScanSequence.run`` waits for real motion and
    camera capture.  No call is made unless ``confirmed is True``.
    """
    if confirmed is not True:
        raise WorkflowError("④会驱动机械臂，必须为本次采图传入 confirmed=True")
    position_path = config.file("positions_file")
    from ui.panels.stitch_positions import read_position_file
    file_positions, names, speed = read_position_file(position_path)
    if positions is not None:
        file_positions = positions
    if runner is None or handeye is None:
        raise WorkflowError("④需要 Gemini 336L GUI 已创建的 StitchRunner 和手眼结果对象")
    from calib.stitch_positions import ScanSequence

    if sequence is None:
        sequence = ScanSequence(runner, file_positions, speed, True, start_index=int(start_index))
    elif sequence.runner is not runner:
        raise WorkflowError("④自动采图序列和 StitchRunner 不匹配")
    captured = sequence.run()
    stitched = runner.stitch_all(handeye, source="raw", save=True)
    if not stitched.get("saved"):
        raise WorkflowError("④未保存整批 stitched/merged.npz，已阻止进入⑤")
    merged = Path(runner.writer.directory) / "stitched" / "merged.npz"
    if not merged.is_file():
        raise WorkflowError(f"④报告已标记保存，但 merged.npz 不存在：{merged}")
    run = config.new_run("capture_stitch")
    return _summary("capture_stitch", run, positions_file=str(position_path),
                    point_count=len(file_positions), names=names, speed_percent=speed,
                    session=str(runner.writer.directory), merged_cloud=str(merged),
                    captured=_jsonable(captured), stitched=_jsonable(stitched))


def _registration_inputs(config: WorkflowConfig, source_path: Path):
    from calib import reference_registration as rr
    reference_path = config.file("reference_mesh")
    data = rr.load_inputs(source_path, reference_path, trajectory_path=None,
                          source_unit=str(config.get("source_unit", "m")),
                          reference_unit=str(config.get("reference_unit", "auto")),
                          handeye_path=str(config.file("handeye_result", required=False) or "") or None)
    manual_path = config.file("manual_alignment")
    manual = rr.load_manual_alignment(manual_path)
    return rr, data, manual


def _merged_cloud_from_config(config: WorkflowConfig) -> Path:
    value = config.get("merged_cloud")
    if value not in (None, "", "latest"):
        return _path(value, name="merged_cloud")
    positions = config.file("positions_file")
    root = positions.parent
    candidates = sorted(root.glob("scan_*/stitched/merged.npz"),
                        key=lambda item: item.stat().st_mtime, reverse=True)
    if not candidates:
        raise WorkflowError(f"④尚未找到整批拼接云：{root}")
    return candidates[0].resolve()


def register(config: WorkflowConfig, *, source_path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """⑤ register the stitched/one-view cloud against the 812 Mesh.

    The source is the measured point cloud.  The Mesh is the reference.  The
    existing visible-area point-to-Mesh path in ``reference_registration`` is
    used whenever the reference has triangle faces.
    """
    source = (Path(source_path).expanduser().resolve() if source_path
              else _merged_cloud_from_config(config))
    if not source.is_file():
        raise WorkflowError(f"⑤源点云不存在：{source}")
    rr, data, manual = _registration_inputs(config, source)
    from calib import registration_document as rd
    settings = rr.RegistrationSettings.from_params(config.get("registration", {}))
    output = config.new_run("registration")
    roi = manual.get("source_roi_base_m")
    result = rd.register_with_history(
        data, settings, output_dir=output, source_roi=roi,
        manual_transform_reference_from_base=manual["matrix"],
        on_log=lambda level, text: None,
    )
    result.update(source_path=str(data["source"]["path"]), reference_path=str(data["reference"]["path"]))
    files = rr.export_results(output, source=data["source"], reference=data["reference"],
                             registration=result)
    # export_results is the human-facing exporter.  Save the binding-safe
    # registration_document form last so later stages can verify hashes.
    rd.save_registration(output / "registration.json", data, result)
    return _summary("registration", output, source=str(source), reference=str(config.file("reference_mesh")),
                    registration=str(output / "registration.json"), files=files,
                    metrics=_jsonable(result.get("metrics", {})), mode=result.get("mode"))


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise WorkflowError(f"无法读取 JSON：{path}：{exc}") from exc
    if not isinstance(value, dict):
        raise WorkflowError(f"JSON 根节点必须是对象：{path}")
    return value


def _geometry_source(config: WorkflowConfig, report_path: Path) -> Path:
    configured = config.file("trajectory_geometry", required=False)
    if configured is not None:
        return configured
    report = _load_json(report_path)
    source = report.get("source")
    if isinstance(source, str):
        adjacent = report_path.parent / Path(source).name
        if adjacent.is_file():
            return adjacent.resolve()
        candidate = Path(source).expanduser()
        if candidate.is_file():
            return candidate.resolve()
    raise WorkflowError("⑥缺少 trajectory_geometry。首轮报告未携带可复用的名义轨迹文件")


def _tolerance_spec(doc, raw: Any, *, base: Optional[dict[str, Any]] = None) -> Optional[dict[str, Any]]:
    """Load a complete IK constraint spec without dropping point overrides."""
    from calib.ik_constraints import geometry_key, spec_for, validate_spec, validate_tolerance

    spec = copy.deepcopy(base) if base is not None else copy.deepcopy(spec_for(doc)[0])
    counts = [len(segment.xyz) for segment in doc.segments]
    if raw in (None, ""):
        return spec if base is not None else None
    if isinstance(raw, str):
        raw = _load_json(_path(raw, name="ik_constraints"))
    if not isinstance(raw, dict):
        raise WorkflowError("ik_tolerance 必须是对象或 ik_constraints JSON 路径")

    # A full schema object is copied as-is, then rebound to the current geometry.
    if raw.get("schema") == "cleanbot.ik_constraints.v1":
        candidate = copy.deepcopy(raw)
        candidate["point_counts"] = counts
        candidate["nominal_geometry_sha256"] = geometry_key(doc)
        if "point_default" in candidate and not candidate.get("points"):
            point_default = validate_tolerance(candidate.pop("point_default"))
            candidate["points"] = {
                f"{sid}:{index}": copy.deepcopy(point_default)
                for sid, count in enumerate(counts) for index in range(count)
            }
        return validate_spec(candidate, counts)

    if "position_reference" in raw:
        spec["position_reference"] = str(raw["position_reference"])
    if "rotation_convention" in raw:
        spec["rotation_convention"] = str(raw["rotation_convention"])
    if "default" in raw:
        spec["default"] = validate_tolerance(raw["default"])
    elif "position_mm" in raw or "rotation_deg" in raw:
        p = float(raw.get("position_mm", 0.0))
        r = float(raw.get("rotation_deg", 0.0))
        spec["default"] = validate_tolerance({
            "xyz_min_mm": [-p] * 3, "xyz_max_mm": [p] * 3,
            "rpy_min_deg": [-r] * 3, "rpy_max_deg": [r] * 3,
        })
        # The scalar form intentionally replaces per-point values.
        spec["points"] = {}
    if "points" in raw:
        spec["points"] = copy.deepcopy(raw["points"])
    elif "point_default" in raw:
        point_default = validate_tolerance(raw["point_default"])
        spec["points"] = {
            f"{sid}:{index}": copy.deepcopy(point_default)
            for sid, count in enumerate(counts) for index in range(count)
        }
    if "max_segment_step_deg_by_point" in raw:
        spec["max_segment_step_deg_by_point"] = copy.deepcopy(raw["max_segment_step_deg_by_point"])
    spec["schema"] = "cleanbot.ik_constraints.v1"
    spec["point_counts"] = counts
    spec["nominal_geometry_sha256"] = geometry_key(doc)
    return validate_spec(spec, counts)


def _geometry_for_ik(config: WorkflowConfig, registration: dict[str, Any],
                     report_path: Path, output: Path,
                     first_report: Optional[dict[str, Any]] = None) -> Path:
    from calib import trajectory_document as td
    from cleanbot_hardware.restriction_points import normalize_config
    source = _geometry_source(config, report_path)
    doc = td.load_geometry_document(source)
    from calib.ik_constraints import geometry_key, spec_for, validate_spec
    prior_spec, _ = spec_for(doc)
    prior_seed_settings = copy.deepcopy(doc.metadata.get("ik_seed_settings"))
    reference_path = config.file("reference_mesh")
    try:
        doc = td.rebase_registration(doc, registration, reference_path=str(reference_path))
    except Exception as exc:
        raise WorkflowError(f"⑥无法将轨迹绑定到本次⑤配准：{exc}") from exc
    # rebase_registration intentionally invalidates derived metadata. Restore
    # the authored per-point constraints and seed search policy on the new key.
    if prior_spec is not None:
        counts = [len(segment.xyz) for segment in doc.segments]
        prior_spec["point_counts"] = counts
        prior_spec["nominal_geometry_sha256"] = geometry_key(doc)
        try:
            prior_spec = validate_spec(prior_spec, counts)
        except (TypeError, ValueError):
            prior_spec = None
        if prior_spec is not None:
            doc.metadata["ik_constraints"] = copy.deepcopy(prior_spec)
    if prior_seed_settings is not None:
        doc.metadata["ik_seed_settings"] = prior_seed_settings
    template = doc.metadata.setdefault("geometry_template", {})
    settings = template.setdefault("settings", {})
    if config.get("tool_tcp_mm_deg") is not None:
        raw = [float(v) for v in config.get("tool_tcp_mm_deg")]
        if len(raw) != 6:
            raise WorkflowError("tool_tcp_mm_deg 必须是 6 个数")
        import math
        settings["tcp_pose"] = [*([v / 1000.0 for v in raw[:3]]),
                                 *([math.radians(v) for v in raw[3:]])]
    if config.get("tool_geometry_mm") is not None:
        settings["tool_geometry_mm"] = copy.deepcopy(config.get("tool_geometry_mm"))
    restriction_path = config.file("restriction_points", required=False)
    if restriction_path is not None:
        restriction = _load_json(restriction_path)
        template["restriction_config"] = normalize_config(restriction)
        doc.metadata["restriction_config"] = copy.deepcopy(template["restriction_config"])
    report_constraints = (first_report or {}).get("constraints")
    configured_tolerance = config.get("ik_tolerance")
    tolerance_raw = configured_tolerance if configured_tolerance not in (None, "") else report_constraints
    tolerance = _tolerance_spec(doc, tolerance_raw,
                                base=doc.metadata.get("ik_constraints"))
    if tolerance is not None:
        template["ik_constraints"] = tolerance
        doc.metadata["ik_constraints"] = copy.deepcopy(tolerance)
    geometry = output / "nominal_geometry.json"
    td.save_geometry(doc, geometry)
    return geometry


def solve(config: WorkflowConfig, *, registration_path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """⑥ bind the first report, warm-start point IK, then audit the full path."""
    first_report = config.file("first_ik_report")
    registration_file = (Path(registration_path).expanduser().resolve()
                         if registration_path else config.file("registration_file"))
    if not registration_file.is_file():
        raise WorkflowError(f"⑤配准结果不存在：{registration_file}")
    report = _load_json(registration_file)
    from calib import reference_registration as rr
    from calib import registration_document as rd
    source = _merged_cloud_from_config(config)
    reference = config.file("reference_mesh")
    inputs = rr.load_inputs(source, reference, source_unit=str(config.get("source_unit", "m")),
                            reference_unit=str(config.get("reference_unit", "auto")))
    registration = rd.load_registration(registration_file, inputs, require_input_binding=True)
    registration.update(source_path=str(source), reference_path=str(reference))
    output = config.new_run("ik")
    first = _load_json(first_report)
    geometry = _geometry_for_ik(config, registration, first_report, output, first_report=first)
    from cleanbot_hardware import board_settings
    model_root = config.directory("model_root")
    settings = board_settings.load(model_root / "operator_settings.json")
    updates = {key: config.get(key) for key in
               ("tool_tcp_mm_deg", "tool_geometry_mm", "base_installation_pose_mm_deg")
               if config.get(key) is not None}
    settings.update(updates)
    settings = board_settings.validate(settings)
    seed = first.get("seed_joint_deg")
    if not isinstance(seed, list) and isinstance(first.get("rows"), list) and first["rows"]:
        seed = first["rows"][0].get("joint_deg")
    if not isinstance(seed, list) or len(seed) != 7:
        raise WorkflowError("首轮 IK 报告缺少 7 轴 seed_joint_deg")
    from calib.geometry_ik_audit import audit_geometry
    from cleanbot_hardware.editor_program import CONTINUOUS_IK_MODE, export
    point_report = output / "ik_point_warm_start.json"
    report_search = dict(first.get("search_options") or {})
    configured_search = dict(config.get("ik_search") or {})
    search = {key: value for key, value in report_search.items()
              if key in ("budget", "multiple_seeds", "joint_preference",
                         "max_segment_step_deg", "check_ground", "point_cloud_mode")}
    search.update({key: value for key, value in configured_search.items()
                   if key in ("budget", "multiple_seeds", "joint_preference",
                              "max_segment_step_deg", "check_ground", "point_cloud_mode")})
    search["solve_mode"] = str(configured_search.get("solve_mode", CONTINUOUS_IK_MODE))
    search["check_ground"] = bool(config.get("check_ground", search.get("check_ground", True)))
    search["point_cloud_mode"] = str(config.get("point_cloud_mode", search.get("point_cloud_mode", "automatic")))
    search["max_segment_step_deg"] = float(search.get("max_segment_step_deg", 50.0))
    from calib import trajectory_document as td
    geometry_doc = td.load_geometry_document(geometry)
    geometry_doc.metadata["ik_seed_settings"] = copy.deepcopy(search)
    td.save_geometry(geometry_doc, geometry)
    base_options = dict(search, point_only=True, seed_source="workflow_first_report")
    point = audit_geometry(geometry, model_root, settings, seed, point_report,
                           options=base_options, registration_seed_report=first_report)
    if point.get("failures") or point.get("point_checked_points") != point.get("points"):
        raise WorkflowError("⑥点级 warm-start 未全部通过，已阻止路径审核和⑧")
    full_report = output / "ik_path_report.json"
    full_options = dict(base_options, point_only=False)
    full_options.pop("seed_source", None)
    full = audit_geometry(geometry, model_root, settings, point.get("seed_joint_deg", seed),
                          full_report, options=full_options, verify_rows=point["rows"])
    if full.get("failures") or full.get("geometric_checks_passed") is not True:
        raise WorkflowError("⑥完整路径审核未通过，已阻止生成真机程序")
    program = export(full_report, model_root)
    return _summary("ik", output, geometry=str(geometry), first_report=str(first_report),
                    point_report=str(point_report), path_report=str(full_report),
                    program=str(program), points=full.get("points"),
                    point_only_passed=True, path_passed=True)


def _visual_observation_options(config: WorkflowConfig) -> Optional[dict[str, Any]]:
    raw = config.get("visual_servo")
    if not raw:
        return None
    options = copy.deepcopy(raw)
    if options.get("mode") != "observe":
        raise WorkflowError("普通 CANFD 视觉模块只允许 mode=observe，不允许修改轨迹")
    handeye = config.file("handeye_result")
    options["handeye_path"] = str(handeye)
    options["handeye_sha256"] = _sha256(handeye)
    return options


def _program_from_config(config: WorkflowConfig) -> Path:
    value = config.get("program")
    if value not in (None, ""):
        return _path(value, name="program")
    roots = []
    for key in ("ik_output", "output_root"):
        item = config.get(key)
        if item not in (None, ""):
            roots.append(Path(os.path.expandvars(str(item))).expanduser().resolve())
    candidates = []
    for root in roots:
        if root.is_file() and root.name == "joint_program.json":
            candidates.append(root)
        elif root.is_dir():
            candidates.extend(root.glob("execution_*/joint_program.json"))
            candidates.extend(root.glob("**/execution_*/joint_program.json"))
    candidates = [item for item in candidates if item.is_file()]
    if not candidates:
        raise WorkflowError("⑧缺少 program。请填写执行程序路径，或先完成⑥ solve")
    return max(candidates, key=lambda item: item.stat().st_mtime).resolve()


def execute(config: WorkflowConfig, *, program_path: str | os.PathLike[str] | None = None,
            service=None, operator_confirmed: bool = False,
            controller_identity_confirmed: bool = False) -> dict[str, Any]:
    """⑧ import and execute a reviewed program through the CANFD service.

    The two confirmations are deliberately function arguments and are never
    read from a static ``allow_motion`` flag.  A standalone service is created
    only after both confirmations pass.  Tests can inject a fake service.
    """
    if not operator_confirmed or not controller_identity_confirmed:
        raise WorkflowError("⑧需要本次操作者授权和现场控制器身份核对，未连接、未下发运动")
    program = (Path(program_path).expanduser().resolve()
               if program_path else _program_from_config(config))
    if not program.is_file():
        raise WorkflowError(f"⑧关节程序不存在：{program}")
    visual_options = _visual_observation_options(config)
    own_service = service is None
    if own_service:
        from cleanbot_hardware.client import HardwareConfig
        from cleanbot_hardware.gui_service import GuiService
        speed = int(config.get("speed_percent", 5))
        frequency = int(config.get("frequency_hz", 200))
        hw = HardwareConfig(ip=str(config.get("robot_ip", "192.168.200.1")),
                            port=int(config.get("robot_port", 8080)), speed_percent=speed,
                            execution_mode="canfd_stream", canfd_frequency_hz=frequency,
                            canfd_interpolate_points=bool(config.get("canfd_interpolate_points", True)),
                            expected_tcp_mm_deg=list(config.get("tool_tcp_mm_deg", [0, 0, 373, 0, 0, 0])),
                            expected_tool_geometry_mm=copy.deepcopy(config.get(
                                "tool_geometry_mm", {"shaft_diameter": 20., "head_diameter": 50.,
                                                       "total_length": 373.})),
                            allow_motion=False)
        service = GuiService(hw)
    try:
        imported = service.import_program(program)
        service.configure(ip=str(config.get("robot_ip", service.config.ip)),
                          port=int(config.get("robot_port", service.config.port)),
                          speed_percent=int(config.get("speed_percent", service.config.speed_percent)),
                          base_xyyaw_mm_deg=imported.get("base_xyyaw_mm_deg", [0, 0, 0]))
        service.set_execution_mode("canfd_stream")
        if hasattr(service, "set_canfd_frequency"):
            service.set_canfd_frequency(int(config.get("frequency_hz", 200)))
        if hasattr(service, "set_canfd_interpolation"):
            service.set_canfd_interpolation(bool(config.get("canfd_interpolate_points", True)))
        if getattr(service, "client", None) is None:
            service.connect()
        result = service.execute_checked(operator_confirmed=True,
            controller_identity_confirmed=True,
            visual_servo=visual_options)
        run = config.new_run("execute")
        return _summary("execute", run, program=str(program), speed_percent=service.config.speed_percent,
                        frequency_hz=service.config.canfd_frequency_hz,
                        visual_observation=bool(config.get("visual_servo")),
                        result=_jsonable(result))
    finally:
        if own_service and service is not None and getattr(service, "client", None) is not None:
            service.disconnect()


def _capture_cli(config: WorkflowConfig, confirmed: bool, start_index: int = 1) -> dict[str, Any]:
    """Run ④ through the existing Gemini GUI camera/robot objects headlessly."""
    if not confirmed:
        raise WorkflowError("请使用 --confirm-capture=RUN_REAL_CAPTURE 明确授权④运动")
    try:
        from PyQt5.QtCore import QEventLoop
        from PyQt5.QtWidgets import QApplication
    except Exception as exc:
        raise WorkflowError(f"④需要 PyQt5/Gemini GUI 环境：{exc}") from exc
    from calib.cloud import load_handeye
    from calib.stitch import StitchSettings
    from calib.stitch_positions import ScanSequence
    from calib.stitch_worker import StitchWorker
    from ui.main_window import MainWindow
    import config as app_config
    if app_config.CAMERA_BACKEND != app_config.GEMINI_BACKEND:
        raise WorkflowError("当前相机设置不是 Gemini 336L，请设置 CLEANBOT_WRIST_CAMERA=gemini336l")
    from ui.panels.stitch_positions import read_position_file
    positions, _names, speed = read_position_file(config.file("positions_file"))
    if not 1 <= int(start_index) <= len(positions):
        raise WorkflowError(f"续采起点需在 1～{len(positions)} 之间")
    # Validate calibration and all static settings before opening a controller
    # connection. The real scan authorization is still consumed only by the
    # ScanSequence instance below.
    handeye = load_handeye(config.file("handeye_result"))
    settings = StitchSettings.from_params(config.get("capture", {}))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    worker = None
    try:
        info = window.client.connect(str(config.get("robot_ip", "192.168.200.1")),
                                     int(config.get("robot_port", 8080)))
        window._robot_info = dict(info or {})
        runner = window._stitch_runner_for(settings)
        sequence = ScanSequence(runner, positions, speed, True, start_index=int(start_index))
        # Match the GUI path: let Qt keep dispatching events while the scan
        # worker owns the robot and Gemini camera for the capture sequence.
        from threading import Event
        released = Event()
        window.camera_worker.submit("workflow_scan_release", released.set)

        def capture_job():
            deadline = time.monotonic() + 6.0
            while not released.is_set():
                if time.monotonic() >= deadline:
                    raise WorkflowError("相机预览尚未释放，未走位")
                released.wait(0.03)
            if getattr(window._live_stream, "opened", False):
                raise WorkflowError("相机预览流未关闭，未走位")
            return capture_and_stitch(config, runner=runner, handeye=handeye, confirmed=True,
                                      start_index=start_index, sequence=sequence)

        worker = StitchWorker(runner, capture_job, parent=window)
        event_loop = QEventLoop()
        outcome: dict[str, Any] = {}
        import signal

        def request_cancel(_signum, _frame):
            sequence.cancelled.set()
            print("④ 收到停止请求，正在停止当前点位并保留已保存样本", flush=True)

        previous_handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        for sig in previous_handlers:
            signal.signal(sig, request_cancel)

        def capture_finished(value):
            outcome["result"] = value
            event_loop.quit()

        def capture_failed(message):
            outcome["error"] = str(message)
            event_loop.quit()

        worker.result.connect(capture_finished)
        worker.failed.connect(capture_failed)
        worker.log.connect(lambda level, message: print(f"④ [{level}] {message}", flush=True))
        worker.state.connect(lambda text, _level: print(f"④ {text}", flush=True))
        worker.progress.connect(lambda percent, text: print(f"④ {percent}% {text}", flush=True))
        try:
            worker.start()
            event_loop.exec_()
            worker.wait()
        finally:
            if worker.isRunning():
                sequence.cancelled.set()
                worker.wait()
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)
        if "error" in outcome:
            raise WorkflowError(f"④自动采图失败：{outcome['error']}")
        return outcome["result"]
    finally:
        try:
            if worker is not None and worker.isRunning():
                if "sequence" in locals():
                    sequence.cancelled.set()
                worker.wait()
            if window.client.connected:
                window.client.disconnect()
        finally:
            window.close()
            app.processEvents()


def run_all(config: WorkflowConfig, *, capture_confirmed: bool,
            operator_confirmed: bool, controller_identity_confirmed: bool,
            start_index: int = 1, service=None, capture_runner=None,
            handeye=None, scan_sequence=None, on_stage=None) -> dict[str, Any]:
    """Run ④→⑤→⑥→⑧ in order, stopping immediately when a stage fails.

    All three one-run confirmations are required before stage ④ begins. The
    execute function still performs its full controller-side check immediately
    before dispatch. ``service`` is injectable for offline orchestration tests.
    """
    if not (capture_confirmed and operator_confirmed and controller_identity_confirmed):
        raise WorkflowError("all 需要采图授权、真机运动授权和控制器身份核对三项本次确认")
    stages = {}
    if capture_runner is None:
        if on_stage:
            on_stage("④ 自动采图拼接", True)
        stages["capture_stitch"] = _capture_cli(config, True, start_index)
    else:
        if handeye is None or scan_sequence is None:
            raise WorkflowError("GUI 工作流缺少当前手眼结果或已确认采图序列")
        if on_stage:
            on_stage("④ 自动采图拼接", True)
        stages["capture_stitch"] = capture_and_stitch(
            config, runner=capture_runner, handeye=handeye, confirmed=True,
            start_index=start_index, sequence=scan_sequence)
    if on_stage:
        on_stage("⑤ Mesh 可见区配准", False)
    print("④ 采图拼接完成", flush=True)
    stages["registration"] = register(config, source_path=stages["capture_stitch"]["merged_cloud"])
    print("⑤ Mesh 可见区配准完成", flush=True)
    if on_stage:
        on_stage("⑥ IK 与完整路径审核", False)
    stages["ik"] = solve(config, registration_path=stages["registration"]["registration"])
    print("⑥ IK 与完整路径审核完成", flush=True)
    if on_stage:
        on_stage("⑧ CANFD 执行", False)
    stages["execute"] = execute(config, program_path=stages["ik"]["program"], service=service,
                                 operator_confirmed=True,
                                 controller_identity_confirmed=True)
    print("⑧ CANFD 执行完成", flush=True)
    run = config.new_run("all")
    result = _summary("all", run, stages=stages, completed=True)
    if on_stage:
        on_stage("流程完成", False)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Gemini 336L ④⑤⑥⑧算法流程串联")
    parser.add_argument("--config", type=Path, required=True, help="静态 JSON 配置")
    sub = parser.add_subparsers(dest="command", required=True)
    capture_parser = sub.add_parser("capture-stitch")
    capture_parser.add_argument("--confirm-capture", choices=["RUN_REAL_CAPTURE"], required=True)
    capture_parser.add_argument("--start-index", type=int, default=1)
    register_parser = sub.add_parser("register")
    register_parser.add_argument("--source", type=Path, help="覆盖配置中的 merged_cloud，可传单帧点云")
    solve_parser = sub.add_parser("solve")
    solve_parser.add_argument("--registration", type=Path, help="覆盖配置中的 registration_file")
    execute_parser = sub.add_parser("execute")
    execute_parser.add_argument("--program", type=Path, help="覆盖配置中的 program")
    execute_parser.add_argument("--confirm-operator", choices=["RUN_REAL_HARDWARE"], required=True)
    execute_parser.add_argument("--confirm-controller", choices=["CONTROLLER_ID_CONFIRMED"], required=True)
    all_parser = sub.add_parser("all", help="依序执行④采图、⑤配准、⑥审核和⑧ CANFD 真机执行")
    all_parser.add_argument("--confirm-capture", choices=["RUN_REAL_CAPTURE"], required=True)
    all_parser.add_argument("--confirm-operator", choices=["RUN_REAL_HARDWARE"], required=True)
    all_parser.add_argument("--confirm-controller", choices=["CONTROLLER_ID_CONFIRMED"], required=True)
    all_parser.add_argument("--start-index", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        config = WorkflowConfig.load(args.config)
        if args.command == "capture-stitch":
            result = _capture_cli(config, args.confirm_capture == "RUN_REAL_CAPTURE", args.start_index)
        elif args.command == "register":
            result = register(config, source_path=args.source)
        elif args.command == "solve":
            result = solve(config, registration_path=args.registration)
        elif args.command == "execute":
            result = execute(config, program_path=args.program,
                             operator_confirmed=args.confirm_operator == "RUN_REAL_HARDWARE",
                             controller_identity_confirmed=args.confirm_controller == "CONTROLLER_ID_CONFIRMED")
        else:
            result = run_all(config,
                capture_confirmed=args.confirm_capture == "RUN_REAL_CAPTURE",
                operator_confirmed=args.confirm_operator == "RUN_REAL_HARDWARE",
                controller_identity_confirmed=args.confirm_controller == "CONTROLLER_ID_CONFIRMED",
                start_index=args.start_index)
        print(json.dumps(_jsonable(result), ensure_ascii=False, indent=2))
        return 0
    except (WorkflowError, ValueError, OSError, ImportError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
