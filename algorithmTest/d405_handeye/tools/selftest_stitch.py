# -*- coding: utf-8 -*-
"""自检：④ 拼接采图链路干跑（**假相机 + 假机器人 + 解析渲染的合成深度**，不需要硬件）。

跑法（在 d405_handeye 目录，用 work 环境）::

    python tools/selftest_stitch.py

为什么要有它：这一页的正确性几乎全押在一件事上 —— **深度点必须先在彩色光轴系下表达，
再乘 X**（③页 PnP 解的就是这个系）。真机上错了不会报错，只会"拼出来差一点点"，
所以这里用解析可算的合成场景把它钉死：

1. **解析场景**：基座系里一个平面，给定相机位姿就能精确算出每个像素的深度与颜色
   （不引入数值噪声，误差只剩 uint16 量化的 0.05mm）；
2. **非平凡 depth→color 外参**（5° / 20mm）：故意让深度系≠彩色系，
   这样"忘了外参"或"把外参转置了"都会当场露馅；
3. **负例断言**：跳过外参时平面距离中位必须明显变差（>5mm），而正确链路 <0.5mm；
4. 端到端：假相机写图 → :class:`calib.stitch.StitchRunner` 采 3 个点位 → 拼接 → 校验
   F_i·X 链、体素抽稀、npz/PLY 往返、重叠抽查、坏样本跳过、result.json 读入报错等分支；
5. 渲染核（``utils/cloud_render.py``）的投影/遮挡/适应视图等纯函数也在这里钉一遍。

全部通过退出码 0；任一失败打印原因并退出码 1。
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import registration_fixture as reg_fixture  # noqa: E402 - 配准链路的合成场景（tools/ 下）
from calib import cloud, register  # noqa: E402
from calib.stitch import (ScanWriter, StitchError, StitchRunner,  # noqa: E402
                          StitchSettings, load_roi, roi_path, save_roi, scan_index)
from calib.stitch import CLOUD_FILE, SAMPLE_PAYLOAD  # noqa: E402
from utils import cloud_render, transforms  # noqa: E402

_RESULTS: list = []


def check(name: str, ok: bool, detail: str = "") -> None:
    _RESULTS.append((name, bool(ok)))
    print(f"  [{'OK  ' if ok else 'FAIL'}] {name}"
          + (f"\n         → {detail}" if detail and not ok else ""))


# ====================================================================== 合成场景
#: 平面（基座系）：过 P0、法向 N —— 场景里唯一的几何，点到面距离就是"误差"
SCENE_P0 = np.array([0.02, 0.10, 0.05])
SCENE_N = np.array([0.15, -0.25, 0.95])
SCENE_N = SCENE_N / np.linalg.norm(SCENE_N)

#: 深度→彩色 外参（**故意非平凡**：5° 旋转 + 20mm 平移）
COLOR_FROM_DEPTH = np.array([
    [1.0, 0.0, 0.0, 0.02],
    [0.0, 0.9986295, -0.0523360, -0.005],
    [0.0, 0.0523360, 0.9986295, 0.010],
    [0.0, 0.0, 0.0, 1.0],
])


def camera_pose_looking_at(distance: float = 0.45) -> np.ndarray:
    """相机放在平面正前方 ``distance`` 处、正对平面看。"""
    center = SCENE_P0 + SCENE_N * distance
    forward = -SCENE_N
    right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    matrix = np.eye(4)
    matrix[:3, :3] = np.stack([right, down, forward], axis=0)
    matrix[:3, 3] = center
    return matrix


def delta_pose(dx_mm: float, dy_mm: float, deg: float) -> np.ndarray:
    """相机系里的小偏移（模拟"换个位姿再看一眼"）。"""
    matrix = np.eye(4)
    matrix[:3, :3] = transforms.rotation_matrix(0.0, np.radians(deg), 0.0)
    matrix[:3, 3] = np.array([dx_mm, dy_mm, 0.0]) / 1000.0
    return matrix


class FakeScene:
    """解析场景：给相机位姿 + 内参，直接算出深度图与彩色图（没有光线追踪、没有噪声）。"""

    def __init__(self, width: int = 640, height: int = 360, fx: float = 400.0,
                 fy: float = 400.0) -> None:
        self.width, self.height = int(width), int(height)
        self.fx, self.fy = float(fx), float(fy)
        self.ppx, self.ppy = (self.width - 1) / 2.0, (self.height - 1) / 2.0

    def intrinsics(self) -> dict:
        return {"fx": self.fx, "fy": self.fy, "ppx": self.ppx, "ppy": self.ppy,
                "model": "distortion.brown_conrady", "coeffs": [0.0] * 5,
                "w": self.width, "h": self.height}

    def base_points(self, base_from_frame: np.ndarray) -> np.ndarray:
        """每个像素对应的基座系 3D 点（``(H, W, 3)``）；打在平面后面/背面的像素为 ``inf``。"""
        rows, columns = np.mgrid[0:self.height, 0:self.width]
        directions = np.stack([(columns - self.ppx) / self.fx,
                               (rows - self.ppy) / self.fy,
                               np.ones_like(columns, dtype=np.float64)], axis=-1)
        rotation = base_from_frame[:3, :3]
        origin = base_from_frame[:3, 3]
        in_base = directions @ rotation.T
        denominator = in_base @ SCENE_N
        numerator = float(SCENE_N @ (SCENE_P0 - origin))
        with np.errstate(divide="ignore", invalid="ignore"):
            distance = numerator / denominator
        points = origin + in_base * distance[..., None]
        invisible = ~np.isfinite(distance) | (distance <= 0.0)
        points[invisible] = np.inf
        return points

    def frame_points(self, points: np.ndarray, base_from_frame: np.ndarray) -> np.ndarray:
        """基座系点 → 该相机系。"""
        return (points - base_from_frame[:3, 3]) @ base_from_frame[:3, :3]

    def render_depth(self, base_from_frame: np.ndarray, depth_scale_m: float) -> np.ndarray:
        """渲染深度图（uint16，单位 = depth_scale_m 米）。"""
        points = self.base_points(base_from_frame)
        in_frame = self.frame_points(points, base_from_frame)
        depth = in_frame[..., 2]
        units = np.where(np.isfinite(depth), np.rint(depth / depth_scale_m), 0.0)
        return np.clip(units, 0, 65535).astype(np.uint16)

    def render_color(self, base_from_frame: np.ndarray) -> np.ndarray:
        """渲染彩色图（BGR uint8）：颜色只跟**基座系位置**有关，方便反查验证。"""
        points = self.base_points(base_from_frame)
        visible = np.isfinite(points[..., 0])
        safe = np.where(visible[..., None], points, 0.0)
        # 波长 150mm 的正弦条纹：位置错了颜色就明显不对（细条纹容易过度敏感，粗一点更稳）
        wave = 2.0 * np.pi / 0.15
        red = 128.0 + 90.0 * np.sin(wave * safe[..., 0] + 0.4)
        green = 128.0 + 90.0 * np.sin(wave * safe[..., 1] + 1.7)
        blue = 128.0 + 90.0 * np.sin(wave * safe[..., 2] + 3.1)
        image = np.stack([blue, green, red], axis=-1)  # BGR
        image[~visible] = 0
        return np.clip(image, 0, 255).astype(np.uint8)

    def expected_rgb(self, points_base: np.ndarray) -> np.ndarray:
        """给定基座系点，算它"应该"是什么颜色（RGB）——用来验收色路径。"""
        wave = 2.0 * np.pi / 0.15
        red = 128.0 + 90.0 * np.sin(wave * points_base[:, 0] + 0.4)
        green = 128.0 + 90.0 * np.sin(wave * points_base[:, 1] + 1.7)
        blue = 128.0 + 90.0 * np.sin(wave * points_base[:, 2] + 3.1)
        return np.clip(np.stack([red, green, blue], axis=-1), 0, 255).astype(np.uint8)


def plane_error(points: np.ndarray) -> np.ndarray:
    """点到平面的距离（米）。"""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return (points - SCENE_P0) @ SCENE_N


def write_fixture_samples(writer, samples) -> None:
    """把合成样本写成**真正的会话目录**（``cloud_00.npz`` + ``scan.json``）。

    给配准链路的端到端用：:meth:`StitchRunner.stitch_registered` 走的是 ``load_samples()``，
    从磁盘读，所以测试也得落到盘上（用临时目录）。
    """
    for index, sample in enumerate(samples, start=1):
        folder = writer.samples_dir / f"scan_{index:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        cloud.save_npz(folder / CLOUD_FILE, sample["xyz"])
        (folder / SAMPLE_PAYLOAD).write_text(json.dumps({
            "index": index, "created": "2026-09-24 10:00:00", "source": "manual",
            "frame": "rgb_optical", "flange_pose": sample.get("flange_pose"),
            "flange_matrix": sample["flange_matrix"],
            "cloud": {"file": CLOUD_FILE, "points": int(sample["xyz"].shape[0]),
                      "frame": "rgb_optical", "pixel_stride": 2,
                      "depth_range_m": list(config.STITCH_DEPTH_RANGE_M),
                      "median_frames": 3, "extrinsics_source": "test",
                      "color_lookup": "test",
                      "depth_stats": {"min_m": 0.2, "median_m": 0.4, "max_m": 0.6}},
        }, ensure_ascii=False), encoding="utf-8")


# ====================================================================== 假件
class FakeSession:
    """测试夹具：当前点位索引 + 各位姿的相机/法兰位姿。"""

    def __init__(self, scene: FakeScene, X: np.ndarray, camera_poses) -> None:
        self.scene = scene
        self.X = X
        self.camera_poses = [np.asarray(item, dtype=np.float64) for item in camera_poses]
        self.index = 0
        self.counter = 0

    @property
    def base_from_cam(self) -> np.ndarray:
        return self.camera_poses[self.index]

    @property
    def flange_pose(self):
        """SDK 位姿 = 基座←法兰（由相机位姿反推：F = T_base←cam · X⁻¹）。"""
        matrix = self.base_from_cam @ transforms.invert(self.X)
        return transforms.matrix_to_pose(matrix)


class FakeCamera:
    """假 D405：按当前点位渲染彩色 + 多帧深度，写进 preview 目录并返回真链路要的 dict。"""

    def __init__(self, fixture: FakeSession, root: Path, *, frames: int = 3,
                 depth_scale_m: float = 0.0001, jitter_m: float = 0.0003) -> None:
        self.fixture = fixture
        self.root = Path(root)
        self.frames = int(frames)
        self.depth_scale_m = float(depth_scale_m)
        self.jitter_m = float(jitter_m)
        self.calls = 0

    def capture(self, frames: int = 1, save_extra=None, align=None) -> dict:
        import cv2

        self.calls += 1
        fixture = self.fixture
        scene = fixture.scene
        out_dir = self.root / f"cap_{fixture.counter:03d}"
        self.counter = getattr(self, "counter", 0) + 1
        fixture.counter += 1
        out_dir.mkdir(parents=True, exist_ok=True)

        base_from_cam = fixture.base_from_cam
        base_from_depth = base_from_cam @ COLOR_FROM_DEPTH
        color = scene.render_color(base_from_cam)
        color_path = out_dir / "color_00.jpg"
        cv2.imwrite(str(color_path), color)

        depth_paths = []
        for index in range(max(1, int(frames or self.frames))):
            # 每帧加一点点噪声：让"取中位"真的有东西可取
            depth = scene.render_depth(base_from_depth, self.depth_scale_m).astype(np.float64)
            if self.jitter_m:
                noise = np.random.default_rng(1000 + index).normal(0.0, self.jitter_m, depth.shape)
                depth = np.clip(depth + noise / self.depth_scale_m, 0, 65535)
            path = out_dir / f"depth_{index:02d}.png"
            cv2.imwrite(str(path), depth.astype(np.uint16))
            depth_paths.append(path)

        intrinsics = scene.intrinsics()
        meta = {
            "device": "FakeD405", "serial": "00000000", "firmware": "selftest",
            "color": {"w": scene.width, "h": scene.height, "fps": 30},
            "color_intrinsics": {key: intrinsics[key] for key in
                                 ("fx", "fy", "ppx", "ppy", "model", "coeffs")},
            "streams": {"color": intrinsics, "depth": dict(intrinsics)},
            "enabled_streams": ["color", "depth"],
            "depth_scale_m": self.depth_scale_m,
            # SDK 对齐图不开（④页不用）
            "extrinsics": {"depth_to_color": {
                # **设备约定**：rs2_extrinsics.rotation 是列主序存的，假相机也得这么写，
                # 否则就测不出"读法反了"这类错误（2026-09-23 真机踩到过）
                "rotation": cloud.rotation_to_device(COLOR_FROM_DEPTH[:3, :3]),
                "translation_m": COLOR_FROM_DEPTH[:3, 3].tolist()}},
        }
        return {"files": [str(color_path)],
                "extra": {"depth": [str(path) for path in depth_paths]},
                "meta": meta, "stamp": out_dir.name, "dir": out_dir,
                "local_dir": self.root}


class FakeRobot:
    """假机械臂：只实现 ④页用到的四个方法，并记录工具系切换。"""

    def __init__(self, fixture: FakeSession, *, settle: bool = True) -> None:
        self.fixture = fixture
        self.settle = settle
        self.tool_frames: list = []
        self.current = "user_tool"

    def ensure_zero_tool_frame(self, name: str = "flange0") -> str:
        self.tool_frames.append(("switch", name))
        previous, self.current = self.current, name
        return previous

    def restore_tool_frame(self, name: str) -> None:
        self.tool_frames.append(("restore", name))
        self.current = name

    def get_state(self) -> dict:
        return {"pose": list(self.fixture.flange_pose), "joint": [1.0] * 7, "alarm": []}

    def wait_until_settled(self, *args) -> bool:
        return bool(self.settle)


# ====================================================================== 主流程
def main() -> int:
    import cv2  # noqa: F401 - 只在真链路里用到，这里提前确认装了

    print("\n[1] 渲染核（utils/cloud_render.py）纯函数")
    camera = cloud_render.OrbitCamera(target=np.zeros(3), distance=1.0,
                                      yaw_deg=0.0, pitch_deg=0.0)
    uv, depth, valid = cloud_render.project_points(np.array([[0.0, 0.0, 0.0]]), camera,
                                                  (400, 300))
    check("投影居中且深度=距离",
          bool(valid[0]) and abs(uv[0, 0] - 200) < 1e-6 and abs(depth[0] - 1.0) < 1e-9)
    image = cloud_render.render_points(np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]),
                                       np.array([[255, 0, 0], [0, 255, 0]], dtype=np.uint8),
                                       camera, (400, 300))
    check("近点盖远点（画家算法）", tuple(image[150, 200]) == (0, 255, 0),
          tuple(image[150, 200]))
    behind = cloud_render.render_points(np.array([[2.0, 0.0, 0.0]]), None, camera, (64, 64))
    check("相机背后的点不画", bool((behind == np.array(cloud_render.BACKGROUND,
                                                       dtype=np.uint8)).all()))
    fitted = cloud_render.fit_camera(np.array([[-0.2, -0.2, -0.2], [0.2, 0.2, 0.2]]))
    check("适应视图：居中", bool(np.allclose(fitted.target, 0.0, atol=1e-9)))
    palette = cloud_render.sample_palette(5)
    check("按样本上色：颜色互异", len({tuple(item) for item in palette.tolist()}) == 5)

    print("\n[2] result.json 读取与校验")
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        X_true = transforms.pose_to_matrix([0.0082, -0.0039, 0.0208, 0.0076, 0.0188, 3.0175])
        good = root / "session_x"
        good.mkdir()
        (good / "result.json").write_text(json.dumps({
            "session": "session_x", "created": "2026-09-23 15:27:11",
            "main_label": "BA（初值 Daniilidis）", "X": X_true.tolist()}), encoding="utf-8")
        handeye = cloud.load_handeye(good)
        check("load_handeye 读出 X", bool(np.allclose(handeye.X, X_true, atol=1e-12)))
        check("摘要含平移与旋转", "X 平移" in handeye.summary() and "旋转" in handeye.summary(),
              handeye.summary())
        broken = root / "broken"
        broken.mkdir()
        (broken / "result.json").write_text(json.dumps({"X": np.eye(4).tolist() * 2}),
                                            encoding="utf-8")
        try:
            cloud.load_handeye(broken)
            check("非刚体变换的 X 被拒", False, "居然接受了")
        except cloud.CloudError:
            check("非刚体变换的 X 被拒", True)
        try:
            cloud.load_handeye(root / "nope")
            check("缺文件给可读报错", False, "居然没报错")
        except cloud.CloudError as exc:
            check("缺文件给可读报错", "result.json" in str(exc))

        print("\n[2b] depth→color 外参读法（设备是列主序存的）")
        device_numbers = cloud.rotation_to_device(COLOR_FROM_DEPTH[:3, :3])
        check("转置往返一致",
              bool(np.allclose(cloud.rotation_from_device(device_numbers),
                               COLOR_FROM_DEPTH[:3, :3], atol=1e-12)))
        matrix = cloud.depth_to_color_matrix({
            "depth_to_color": {"rotation": device_numbers,
                               "translation_m": COLOR_FROM_DEPTH[:3, 3].tolist()}})
        check("按设备约定读回来的矩阵 = 真值",
              matrix is not None and bool(np.allclose(matrix, COLOR_FROM_DEPTH, atol=1e-12)),
              str(matrix))
        check("旧读法（行主序）确实不是同一个矩阵 —— 差一个转置",
              not np.allclose(np.asarray(device_numbers, dtype=np.float64).reshape(3, 3),
                              COLOR_FROM_DEPTH[:3, :3], atol=1e-9))

        print("\n[3] 参数默认值 = config.STITCH_*")
        settings = StitchSettings()
        check("像素步长同源", settings.pixel_stride == config.STITCH_PIXEL_STRIDE)
        check("深度范围同源",
              tuple(settings.depth_range_m) == tuple(config.STITCH_DEPTH_RANGE_M))
        check("体素同源", abs(settings.voxel_m - config.STITCH_VOXEL_M) < 1e-12)
        from_params = StitchSettings.from_params({"voxel_mm": 7.0, "pixel_stride": 3,
                                                 "depth_range_m": (1.5, 0.2),
                                                 "auto_zero_tool": False})
        check("from_params 换算正确",
              abs(from_params.voxel_m - 0.007) < 1e-12 and from_params.pixel_stride == 3
              and from_params.depth_range_m == (0.2, 1.5)
              and from_params.auto_zero_tool is False)

        print("\n[4] 端到端：3 个点位 → 拼接（合成场景，非平凡 depth→color 外参）")
        scene = FakeScene()
        camera_poses = [camera_pose_looking_at(0.45) @ delta_pose(0.0, 0.0, 0.0),
                        camera_pose_looking_at(0.45) @ delta_pose(25.0, 10.0, 3.0),
                        camera_pose_looking_at(0.45) @ delta_pose(-20.0, -15.0, -2.5)]
        fixture = FakeSession(scene, X_true, camera_poses)
        fake_camera = FakeCamera(fixture, root / "preview", frames=3)
        fake_robot = FakeRobot(fixture)
        writer = ScanWriter(root=root / "stitch_data", name="scan_20260101_000000")

        runner = StitchRunner(settings=StitchSettings(frames_per_pose=3),
                              camera=fake_camera, writer=writer, robot=fake_robot)
        captured = []
        for index in range(len(camera_poses)):
            fixture.index = index
            captured.append(runner.capture_once())
        check("三个点位都采到点云", all(item["points"] > 1000 for item in captured),
              [item["points"] for item in captured])
        check("工具系每次切了又恢复",
              [kind for kind, _ in fake_robot.tool_frames]
              == ["switch", "restore"] * len(camera_poses),
              fake_robot.tool_frames)
        check("样本序号从 1 连号", [item["index"] for item in captured] == [1, 2, 3])
        check("会话计数与文件对得上",
              writer.count_samples() == 3 and scan_index(writer.samples_dir / "scan_001") == 1)

        sample_dir = writer.samples_dir / "scan_001"
        payload = json.loads((sample_dir / "scan.json").read_text(encoding="utf-8"))
        check("scan.json 写明坐标系是 rgb_optical",
              payload.get("frame") == "rgb_optical" and payload["cloud"]["frame"] == "rgb_optical")
        check("scan.json 记了位姿矩阵",
              payload.get("flange_matrix") is not None and payload.get("joint_deg"))
        check("样本目录里图/深度/点云齐了",
              (sample_dir / "color_00.jpg").exists()
              and (sample_dir / "depth_00.png").exists()
              and (sample_dir / "cloud_00.npz").exists()
              and (sample_dir / "depth_02.png").exists())
        sample_npz = cloud.load_npz(sample_dir / "cloud_00.npz")
        check("每份采集都有 PLY 副本（cloud_00.ply，点数与 npz 一致）",
              (sample_dir / "cloud_00.ply").exists()
              and cloud.read_ply_vertex_count(sample_dir / "cloud_00.ply")
              == int(np.asarray(sample_npz["xyz"]).shape[0]),
              str(sorted(item.name for item in sample_dir.iterdir())))
        check("scan.json 记了 PLY 副本名",
              (payload.get("cloud") or {}).get("ply_file") == "cloud_00.ply",
              str(payload.get("cloud")))
        meta = json.loads((writer.directory / "meta.json").read_text(encoding="utf-8"))
        check("会话 meta 记了相机几何与外参",
              bool((meta.get("camera") or {}).get("extrinsics"))
              and bool((meta.get("camera") or {}).get("streams", {}).get("depth")))
        check("会话 meta 记了采集设置", meta.get("settings", {}).get("pixel_stride")
              == config.STITCH_PIXEL_STRIDE)

        print("\n[5] 坐标系链：单帧点云经 F·X 后必须落在平面上")
        data = cloud.load_npz(sample_dir / "cloud_00.npz")
        xyz_cam = np.asarray(data["xyz"], dtype=np.float64)
        base_from_cam = camera_poses[0]
        xyz_base = cloud.transform(xyz_cam, base_from_cam)
        error_mm = np.abs(plane_error(xyz_base)) * 1000.0
        check("单帧平面距离 中位 <0.5mm", float(np.median(error_mm)) < 0.5,
              f"中位 {float(np.median(error_mm)):.4f}mm")
        check("单帧平面距离 最大 <2mm", float(error_mm.max()) < 2.0,
              f"最大 {float(error_mm.max()):.4f}mm")
        check("单帧点云帧号/说明齐全", payload["cloud"]["median_frames"] == 3
              and payload["cloud"]["extrinsics_source"] == "meta")

        print("\n[6] 负例：漏掉 depth→color 外参必须明显变差")
        median_depth = runner._median_depth(
            sorted(sample_dir.glob("depth_*.png")))
        without = cloud.build_cloud(median_depth, sample_dir / "color_00.jpg",
                                    depth_intrinsics=scene.intrinsics(),
                                    color_intrinsics=scene.intrinsics(),
                                    depth_scale_m=0.0001, extrinsics=None,
                                    stride=config.STITCH_PIXEL_STRIDE,
                                    depth_range_m=config.STITCH_DEPTH_RANGE_M)
        bad_mm = np.abs(plane_error(cloud.transform(
            np.asarray(without["xyz"]), base_from_cam))) * 1000.0
        check("漏外参后误差 ≫ 正确链路",
              float(np.median(bad_mm)) > 5.0 and float(np.median(bad_mm)) > 10 * float(np.median(error_mm)),
              f"漏外参中位 {float(np.median(bad_mm)):.2f}mm vs 正确 {float(np.median(error_mm)):.3f}mm")
        check("漏外参时会记由来（extrinsics_source=missing）",
              without["extrinsics_source"] == "missing")

        print("\n[7] 取色路径（SDK 投影 vs 同像素回退）")
        expected = scene.expected_rgb(xyz_base)
        rgb = np.asarray(data["rgb"], dtype=np.int16)
        color_error = np.abs(rgb - expected.astype(np.int16))
        check("取色方法记录在案", payload["cloud"]["color_lookup"] in ("sdk", "same_pixel"))
        check("取色与场景颜色对得上（中位误差 <40/255）",
              float(np.median(color_error)) < 40.0,
              f"中位 {float(np.median(color_error)):.1f}（{payload['cloud']['color_lookup']}）")

        print("\n[8] 拼接（F_i·X → 基座系）")
        summary = runner.stitch_all(handeye)
        merged_mm = np.abs(plane_error(summary["xyz"])) * 1000.0
        check("合并点数 = 各样本之和（未抽稀）",
              summary["points_before_voxel"] == sum(item["points"] for item in captured),
              f"{summary['points_before_voxel']} vs {sum(item['points'] for item in captured)}")
        check("拼接后平面距离 中位 <0.5mm", float(np.median(merged_mm)) < 0.5,
              f"中位 {float(np.median(merged_mm)):.4f}mm")
        check("拼接后平面距离 最大 <3mm", float(merged_mm.max()) < 3.0,
              f"最大 {float(merged_mm.max()):.4f}mm")
        check("样本号逐点带上了",
              int(summary["sample_ids"].max()) == 2
              and set(np.unique(summary["sample_ids"]).tolist()) == {0, 1, 2})
        size_mm = summary["size_m"] * 1000.0
        # 合成场景是 0.45m 外的一整片平面（±38° 视场），横跨一米多是正常的
        check("包围盒量级合理（几十~两千 mm）",
              20.0 < float(max(size_mm)) < 2000.0, f"{size_mm}")
        overlap = summary.get("overlap")
        check("重叠抽查有结果且很小（<3mm）",
              overlap is not None and overlap["median_mm"] < 3.0,
              str(overlap))
        stitched_meta = json.loads((writer.directory / "stitched" / "meta.json")
                                   .read_text(encoding="utf-8"))
        check("拼接结果落盘含 X 来源与逐样本清单",
              stitched_meta["handeye"]["session"] == handeye.session
              and len(stitched_meta["per_sample"]) == 3
              and stitched_meta["points"] == summary["points"])

        print("\n[9] 体素抽稀")
        dense = summary["points"]
        coarse = cloud.stitch(runner.load_samples(), X_true, voxel_m=0.01)
        dense_mm = np.abs(plane_error(coarse["xyz"])) * 1000.0
        check("体素 10mm 后点数明显变少", coarse["points"] < dense,
              f"{dense} → {coarse['points']}")
        check("抽稀后仍落在平面上（中位 <0.5mm）", float(np.median(dense_mm)) < 0.5,
              f"中位 {float(np.median(dense_mm)):.4f}mm")
        check("体素抽稀保留 rgb 与样本号",
              coarse["rgb"].shape[0] == coarse["points"]
              and coarse["sample_ids"].shape[0] == coarse["points"])

        print("\n[10] npz / PLY 往返")
        npz_path = root / "roundtrip.npz"
        cloud.save_npz(npz_path, summary["xyz"], summary["rgb"], summary["sample_ids"])
        back = cloud.load_npz(npz_path)
        check("npz 往返点数一致", back["xyz"].shape[0] == summary["points"])
        check("npz 往返坐标一致（float32 容差）",
              bool(np.allclose(back["xyz"], summary["xyz"], atol=1e-6)))
        ply_path = root / "roundtrip.ply"
        cloud.save_ply(ply_path, summary["xyz"], summary["rgb"])
        check("PLY 头部顶点数正确",
              cloud.read_ply_vertex_count(ply_path) == summary["points"])
        expected_bytes = len(cloud.save_ply(root / "roundtrip2.ply", summary["xyz"],
                                            summary["rgb"]).read_bytes())
        check("PLY 是 binary（记录数×15 字节 + 头部）",
              expected_bytes > summary["points"] * 15,
              f"{expected_bytes} 字节")

        print("\n[11] 坏样本 / 缺件样本要跳过并说明")
        broken_dir = writer.samples_dir / "scan_004"
        shutil.copytree(sample_dir, broken_dir)
        payload_broken = json.loads((broken_dir / "scan.json").read_text(encoding="utf-8"))
        payload_broken["flange_matrix"] = None
        (broken_dir / "scan.json").write_text(json.dumps(payload_broken), encoding="utf-8")
        orphan_dir = writer.samples_dir / "scan_005"
        shutil.copytree(sample_dir, orphan_dir)
        (orphan_dir / "cloud_00.npz").unlink()
        logs: list = []
        runner.on_event = lambda kind, payload: logs.append((kind, payload))
        loaded = runner.load_samples()
        check("无位姿 / 缺点云的样本被跳过", len(loaded) == len(camera_poses),
              f"{len(loaded)} 个")
        warnings = [payload["message"] for kind, payload in logs if kind == "log"
                    and payload.get("level") == "WARN"]
        check("跳过时打 WARN 说明原因",
              any("没有法兰位姿" in text for text in warnings)
              and any("点云文件" in text for text in warnings), str(warnings))
        runner.on_event = None

        print("\n[12] 样本表行 & 会话序号")
        row = StitchRunner.row_for({"index": 2, "status": "ok", "points": 12345,
                                    "pose": fixture.flange_pose}, 10)
        check("行有 10 列且序号/状态/点数/位姿都填了",
              len(row) == 10 and row[0] == "002" and "✔" in row[1]
              and row[2] == "12,345" and row[3] != "—")
        check("next_index 跳过已占用的号", writer.next_index() == 6, writer.next_index())

        print("\n[14] 会话扫描 & 样本清单（④页「读取会话」/「参与」勾选列的数据来源）")
        from calib.stitch import read_session_samples, search_sessions

        rows = read_session_samples(writer.directory)
        check("5 个样本都读回来了（好/坏都要露一行）",
              [item["index"] for item in rows] == [1, 2, 3, 4, 5],
              str([item["index"] for item in rows]))
        by_index = {item["index"]: item for item in rows}
        check("好样本：ok + 点数 + 位姿",
              by_index[1]["status"] == "ok" and by_index[1]["points"] > 1000
              and by_index[1]["pose"] is not None, str(by_index[1]))
        check("无位姿样本：warn（看得到、拼不了）",
              by_index[4]["status"] == "warn" and "位姿" in by_index[4]["message"],
              str(by_index[4]))
        check("缺点云样本：fail 且说明原因",
              by_index[5]["status"] == "fail" and "点云文件" in by_index[5]["message"],
              str(by_index[5]))
        check("available_indices 只给能拼的",
              runner.available_indices() == [1, 2, 3], str(runner.available_indices()))
        sessions = search_sessions(root=root / "stitch_data")
        found = next((item for item in sessions if item["name"] == writer.name), None)
        check("search_sessions：总数与「能拼」分开数，并标出已有 merged",
              found is not None and found["samples"] == 5 and found["usable"] == 3
              and found["has_stitch"] and found["created"], str(found))

        print("\n[15] 子集试拼（只勾几个样本：看合不合得上，不落盘）")
        stitched_dir = writer.directory / "stitched"
        merged_before = (stitched_dir / "merged.npz").read_bytes()
        meta_before = (stitched_dir / "meta.json").read_bytes()
        subset = runner.stitch_all(handeye, indices=[1, 3], save=False)
        check("只拼勾选的样本",
              [item["name"] for item in subset["per_sample"]] == ["scan_001", "scan_003"],
              str([item["name"] for item in subset["per_sample"]]))
        check("样本号重编 0/1 且逐点带号",
              set(np.unique(subset["sample_ids"]).tolist()) == {0, 1},
              str(np.unique(subset["sample_ids"]).tolist()))
        check("summary 里记了参与清单 / 总量 / 是否落盘",
              subset["indices"] == [1, 3] and subset["total_available"] == 3
              and subset["saved"] is False,
              str({key: subset[key] for key in ("indices", "total_available", "saved")}))
        check("子集拼出来仍落在平面上（中位 <0.5mm）",
              float(np.median(np.abs(plane_error(subset["xyz"])) * 1000.0)) < 0.5,
              f"{float(np.median(np.abs(plane_error(subset['xyz'])) * 1000.0)):.4f}mm")
        check("试拼不动盘上的整批结果（merged.npz / stitched/meta.json 原封不动）",
              (stitched_dir / "merged.npz").read_bytes() == merged_before
              and (stitched_dir / "meta.json").read_bytes() == meta_before)
        check("load_samples(indices) 只读勾选的",
              [item["index"] for item in runner.load_samples([2])] == [2])
        chunk = runner.load_samples([1, 3])
        check("未勾选的样本连 npz 都不读",
              [item["index"] for item in chunk] == [1, 3]
              and len(runner.load_samples([])) == 0,
              str([item["index"] for item in chunk]))
        full = runner.stitch_all(handeye, indices=[1, 2, 3], save=True)
        check("勾满全部能拼的样本 → 落盘（点数与整批一致）",
              full["saved"] is True and full["points"] == summary["points"],
              f"{full['points']} vs {summary['points']}")
        partial = runner.stitch_all(handeye, indices=[1, 2], save=True)
        check("就算 save=True，只勾一部分也自动降为不落盘（不覆盖整批）",
              partial["saved"] is False and partial["total_available"] == 3)

        print("\n[16] ScanWriter(resume=True)：读旧会话后接着采，不冲掉旧 meta")
        resumed = ScanWriter(root=root / "stitch_data", name=writer.name, resume=True,
                             on_log=lambda level, message: None)
        meta_after = json.loads((writer.directory / "meta.json").read_text(encoding="utf-8"))
        check("旧 meta 的相机几何 / 设置 / 创建时间都保住了",
              (meta_after.get("camera") or {}).get("depth_scale_m") is not None
              and "settings" in meta_after and bool(meta_after.get("created")),
              str(sorted(meta_after.keys())))
        check("续采编号接着排（下一个 = 6）", resumed.next_index() == 6, resumed.next_index())
        fresh = ScanWriter(root=root / "stitch_data", name="scan_20260101_235959")
        check("新会话（resume=False）meta 是干净的", "camera" not in fresh.meta
              and "settings" not in fresh.meta)

        print("\n[17] 裁剪盒（ROI）：掩膜 + 初始盒（④页“只看我要的那块”）")
        grid = np.array([[x, y, z] for x in (0.0, 0.5, 1.0)
                         for y in (0.0, 0.5, 1.0) for z in (0.0, 0.5, 1.0)])
        inside_mask = cloud.box_mask(grid, [0.1, 0.1, 0.1], [0.9, 0.9, 0.9])
        check("盒内的点才留下（三轴各只有 0.5 在盒里 → 1 个点）",
              int(inside_mask.sum()) == 1, int(inside_mask.sum()))
        check("正好落在面上的点算在盒内",
              bool(cloud.box_mask(np.array([[0.1, 0.1, 0.1]]), [0.1, 0.1, 0.1],
                                  [0.9, 0.9, 0.9])[0]))
        check("盒给反了 → 全 False（宁可什么都不显示）",
              not cloud.box_mask(grid, [0.9, 0.9, 0.9], [0.1, 0.1, 0.1]).any())
        check("空点云 → 空掩膜",
              cloud.box_mask(np.zeros((0, 3)), [0, 0, 0], [1, 1, 1]).size == 0)
        check("盒里有 NaN 也算不出来 → 全 False",
              not cloud.box_mask(grid, [np.nan, 0, 0], [1, 1, 1]).any())

        pair = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 0.4]])
        low, high = cloud.box_bounds_from_points(pair, shrink=0.05)
        check("初始盒 = 包围盒缩 5%（中心不变、每轴缩 10%）",
              bool(np.allclose(0.5 * (low + high), 0.5 * (pair.min(0) + pair.max(0))))
              and bool(np.allclose(high - low, (pair.max(0) - pair.min(0)) * 0.9,
                                   atol=1e-12)), f"{low} {high}")
        flat = np.array([[0.0, 0.0, 0.5], [0.2, 0.3, 0.5]])      # 共面：z 方向零厚度
        low, high = cloud.box_bounds_from_points(flat)
        check("退化方向按最小边长撑开（不会得到零厚度的盒）",
              float(high[2] - low[2]) >= 1e-3 * (1 - 1e-9), float(high[2] - low[2]))
        check("空点云 → 没有初始盒", cloud.box_bounds_from_points(np.zeros((0, 3))) is None)

        bulk = np.random.default_rng(3).normal(0.0, 0.3, (400_000, 3))
        started = time.monotonic()
        hits = int(cloud.box_mask(bulk, [-0.1] * 3, [0.1] * 3).sum())
        elapsed_ms = (time.monotonic() - started) * 1000.0
        check("40 万点掩膜 <10ms（拖动时要实时跟手）",
              elapsed_ms < 10.0 and hits > 0, f"{elapsed_ms:.2f}ms / {hits} 点")

        print("\n[18] ROI 存档（跟着会话走：<会话>/roi.json）")
        target = roi_path(writer.directory)
        check("存档路径 = 会话目录下 roi.json",
              target == writer.directory / "roi.json", str(target))
        check("没有存档时返回 None", load_roi(writer.directory) is None)
        low_in = np.array([-0.1234, 0.5, -0.0678])
        high_in = np.array([0.4321, 0.9876, 0.15])
        path = save_roi(writer.directory, low_in, high_in)
        payload = json.loads(path.read_text(encoding="utf-8"))
        check("写入的 json 带坐标系/单位/两套单位值",
              payload["frame"] == "base(robot)" and payload["units"] == "meters"
              and len(payload["low_mm"]) == 3 and abs(payload["low_mm"][0] + 123.4) < 1e-9
              and payload["session"] == writer.name, str(payload)[:120])
        back = load_roi(writer.directory)
        check("读回来逐位一致（米制权威值）",
              back is not None and bool(np.array_equal(back["low"], low_in))
              and bool(np.array_equal(back["high"], high_in)),
              f"{None if back is None else (back['low'], back['high'])}")
        check("载入结果带来源信息（时间/会话）",
              bool(back["created"]) and back["session"] == writer.name)
        save_roi(writer.directory, high_in, low_in)          # 故意给反
        flipped = load_roi(writer.directory)
        check("两端给反也自动排序（不会存出反盒）",
              bool(np.array_equal(flipped["low"], low_in))
              and bool(np.array_equal(flipped["high"], high_in)))
        path.write_text("{ 这不是 json", encoding="utf-8")
        try:
            load_roi(writer.directory)
            check("坏存档给可读报错", False, "居然没报错")
        except StitchError as exc:
            check("坏存档给可读报错", "roi.json" in str(exc), str(exc))
        path.write_text(json.dumps({"low_m": [0, 0, 0]}), encoding="utf-8")
        try:
            load_roi(writer.directory)
            check("缺 high 的存档被拒", False, "居然没报错")
        except StitchError as exc:
            check("缺 high 的存档被拒", "缺 low/high" in str(exc), str(exc))
        path.unlink()
        check("删掉后又能当没有存档", load_roi(writer.directory) is None)

        print("\n[19] 配准：边构造 / ROI 裁切 / 位姿工具 / 参数换算")
        edge_list = register.build_edges(4)
        kinds = [item[2] for item in edge_list]
        check("N=4 的边 = 相邻 3 + 跳帧 2 + 回环 1（照 merge.py）",
              len(edge_list) == 6 and kinds.count("odom") == 3 and kinds.count("skip") == 2
              and kinds.count("loop") == 1 and edge_list[-1][3] is True, str(edge_list))
        check("关掉回环只剩 5 条 / 单样本不造边",
              len(register.build_edges(4, loop=False)) == 5 and register.build_edges(1) == [])
        loose = np.array([[0.0, 0.0, 0.0], [0.05, 0.05, 0.05], [0.5, 0.0, 0.0]])
        check("ROI 裁切：只留框内的点",
              register.crop_to_roi(loose, [-0.1] * 3, [0.1] * 3).shape[0] == 2)
        try:
            register.crop_to_roi(loose, [-0.01] * 3, [0.01] * 3, min_points=2)
            check("框里点太少给可读错误", False, "居然没报错")
        except register.RegisterError as exc:
            check("框里点太少给可读错误", "裁剪盒" in str(exc), str(exc))
        two_poses = [transforms.pose_to_matrix([0.01, 0, 0, 0, 0, 0]),
                     transforms.pose_to_matrix([0, 0.02, 0, 0, 0, 0.1])]
        check("边 = inv(pose_j) @ pose_i（与 merge.py 同一约定）",
              bool(np.allclose(register.relative_pose(two_poses, 0, 1),
                               np.linalg.inv(two_poses[1]) @ two_poses[0], atol=1e-12)))
        moved, turned = register.pose_delta(
            two_poses[0], transforms.pose_to_matrix([0.013, 0.004, 0, 0, 0, 0]))
        check("pose_delta 报「平移 mm / 旋转 °」",
              abs(moved - 5.0) < 1e-6 and turned < 1e-9, f"{moved:.4f}mm {turned:.5f}°")
        reg_settings = register.RegisterSettings.from_params({"reg_voxel_mm": 5.0})
        check("参数换算 mm→m，且法线半径 = 2×体素",
              abs(reg_settings.voxel_m - 0.005) < 1e-12
              and abs(reg_settings.normal_radius_m - 0.010) < 1e-12)
        try:
            register.require_open3d()
            has_open3d = True
            check("open3d 可用 —— 配准拼接可以跑", True)
        except register.RegisterError as exc:
            has_open3d = False
            check("没装 open3d → 可读提示（其余功能不受影响）",
                  "pip install open3d" in str(exc), str(exc))

        if not has_open3d:
            print("\n[20]-[23] 跳过：这台机器没装 open3d（pip install open3d 后再跑）")
        else:
            print("\n[20] 端到端：给 X 故意加偏差（+6mm / 0.2°）→ 直接拼接 vs 配准拼接")
            data = reg_fixture.make_samples(views=3)
            reg_samples = list(data["samples"])
            direct = cloud.stitch(reg_samples, data["X_bias"])
            poses_init = [np.asarray(item["flange_matrix"]) @ data["X_bias"]
                          for item in reg_samples]
            report = register.register(reg_samples, data["X_bias"], data["roi"])
            registered = cloud.stitch(reg_samples, data["X_bias"], poses=report["poses"])

            def worst_mm(poses) -> float:
                return max(reg_fixture.relative_pose_error(data["poses_true"], poses, i, i + 1)[0]
                           for i in range(len(poses) - 1))

            check("直接拼接：相对位姿误差 ≈ 注入的偏差（>3mm）", worst_mm(poses_init) > 3.0,
                  f"{worst_mm(poses_init):.2f}mm")
            check("配准拼接：相对位姿误差 <0.5mm（ICP 把偏差修回来）",
                  worst_mm(report["poses"]) < 0.5, f"{worst_mm(report['poses']):.3f}mm")
            check("两两重叠中位：配准比直接小一个量级",
                  registered["overlap"]["median_mm"] < 0.5
                  and registered["overlap"]["median_mm"]
                  < 0.3 * direct["overlap"]["median_mm"],
                  f"配准 {registered['overlap']['median_mm']:.2f}mm vs "
                  f"直接 {direct['overlap']['median_mm']:.2f}mm")
            check("每样本修正量与注入偏差同量级（< 20mm / 1°）",
                  all(item["mm"] < 20.0 and item["deg"] < 1.0 for item in report["corrections"]),
                  str([(round(item["mm"], 2), round(item["deg"], 3))
                       for item in report["corrections"]]))
            check("贴合度（配对·点到局部平面）：配准前明显偏离（>1mm）",
                  report["overlap"]["arm_mm"] > 1.0,
                  f"{report['overlap']['arm_mm']:.2f}mm")
            check("贴合度：配准后 <0.6mm（ICP 真把点贴回去了）且比配准前小",
                  report["overlap"]["icp_mm"] < 0.6
                  and report["overlap"]["icp_mm"] < report["overlap"]["arm_mm"],
                  f"{report['overlap']['arm_mm']:.2f} → {report['overlap']['icp_mm']:.2f}mm")
            check("贴合度逐边记账（per_edge 与采纳边数一致）",
                  len(report["overlap"]["per_edge"]) == len(report["edges"])
                  and all(item["arm_mm"] is not None and item["icp_mm"] is not None
                          for item in report["overlap"]["per_edge"]),
                  str(report["overlap"]["per_edge"]))
            check("cloud.stitch 标了位姿来源（arm / icp）",
                  registered["poses_source"] == "icp" and direct["poses_source"] == "arm")
            try:
                cloud.stitch(reg_samples, data["X_bias"], poses=report["poses"][:1])
                check("poses 个数对不上要报错", False, "居然没报错")
            except cloud.CloudError as exc:
                check("poses 个数对不上要报错", "对不上" in str(exc), str(exc))

            print("\n[21] 裁剪盒真的在决定「配准看哪些点」")
            for index, item in enumerate(reg_samples):
                in_base = cloud.transform(item["xyz"],
                                          np.asarray(item["flange_matrix"]) @ data["X_bias"])
                expect = int(cloud.box_mask(in_base, *data["roi"]).sum())
                check(f"样本 {index + 1}：配准用点数 = 框内点数（{expect:,}）",
                      report["points_per_sample"][index] == expect)
            blob = reg_fixture.make_samples(views=3, interference=True)
            tight = register.register(blob["samples"], blob["X_bias"], blob["roi"])
            wide = register.register(blob["samples"], blob["X_bias"], blob["wide_roi"])
            check("框外那一大团噪声确实被裁掉（两边的点数差一个量级）",
                  max(tight["points_per_sample"]) * 3 < max(wide["points_per_sample"]),
                  f"{tight['points_per_sample']} vs {wide['points_per_sample']}")
            try:
                register.register(reg_samples, data["X_bias"], None)
                check("没给裁剪盒 → 拒绝并说明原因", False, "居然跑下去了")
            except register.RegisterError as exc:
                check("没给裁剪盒 → 拒绝并说明原因", "裁剪盒" in str(exc), str(exc))
            check("修正量闸默认开着（照 config）",
                  register.RegisterSettings().max_fix_mm == config.STITCH_REG_MAX_FIX_MM > 0
                  and register.RegisterSettings().max_fix_deg == config.STITCH_REG_MAX_FIX_DEG,
                  register.RegisterSettings().describe())
            tight_gate = register.RegisterSettings.from_params({"reg_max_fix_mm": 0.001})
            fallen = register.register(reg_samples, data["X_bias"], data["roi"],
                                       settings=tight_gate)
            check("修正量闸拉紧 → 全部边被丢、**退回机械臂位姿**（不报错、不瞎拼）",
                  not fallen["edges"] and len(fallen["dropped"]) > 0
                  and all(np.allclose(np.asarray(pose), np.asarray(init))
                          for pose, init in zip(fallen["poses"], poses_init)),
                  f"edges={len(fallen['edges'])} dropped={len(fallen['dropped'])}")
            pairs: list = []
            pair_logs: list = []
            gated = register.register(reg_samples, data["X_bias"], data["roi"],
                                      settings=tight_gate, on_pair=pairs.append,
                                      on_log=lambda level, message:
                                      pair_logs.append(message))
            check("on_pair：每条做了配准的边都回调一次（采纳+丢弃=总回调数）",
                  len(pairs) > 0
                  and len(pairs) == len(gated["edges"]) + len(gated["dropped"]),
                  f"pairs={len(pairs)} edges={len(gated['edges'])} "
                  f"dropped={len(gated['dropped'])}")
            gated_drops = [item for item in pairs if item.get("reason")]
            check("被丢弃的记录带真实原因（fitness/fix_gate）与真实结果（修正量/贴合度）",
                  bool(gated_drops)
                  and all(item.get("reason_kind") in ("fitness", "fix_gate")
                          and item.get("overlap_arm_mm") is not None
                          and item.get("overlap_icp_mm") is not None
                          for item in gated_drops),
                  str([item.get("reason_kind") for item in gated_drops]))
            drop_lines = [message for message in pair_logs if "丢弃的边" in message]
            check("丢弃清单：不再写「fit=x < 门槛」假不等式，改为真实原因+数字",
                  bool(drop_lines)
                  and all("<" not in message and "rmse=" in message
                          and "贴合" in message for message in drop_lines),
                  drop_lines[0] if drop_lines else "没有丢弃清单")
            text = register.describe_edge(pairs[0])
            check("describe_edge：一行看全（对名/修正量/贴合度 + 真实原因措辞）",
                  all(bit in text for bit in ("scan_", "ICP 修正", "贴合"))
                  and ("超过手眼残差" in text or "低于门槛" in text), text)
            limited = register.RegisterSettings.from_params({"reg_algorithm": "limited"})
            fallback = register.RegisterSettings.from_params({"reg_algorithm": "nonsense"})
            check("reg_algorithm 能读进设置；未知名字回退 baseline",
                  limited.algorithm == "limited"
                  and limited.budget_mm == config.STITCH_REG_LIMIT_BUDGET_MM
                  and fallback.algorithm == "baseline",
                  limited.describe())
            report_lim = register.register(reg_samples, data["X_bias"], data["roi"],
                                           settings=limited)
            edge_fixes = [(item["fix_mm"], item["fix_deg"])
                          for item in report_lim["edges"] + report_lim["dropped"]]
            check("受限 ICP：每条边的修正都在预算内（5mm/1°）",
                  bool(edge_fixes)
                  and all(mm <= limited.budget_mm + 1e-6
                          and deg <= limited.budget_deg + 1e-6 for mm, deg in edge_fixes),
                  str([(round(mm, 2), round(deg, 3)) for mm, deg in edge_fixes]))
            check("受限 ICP：跑通且不超修正量闸",
                  bool(report_lim["edges"] or report_lim["dropped"])
                  and all(not (item["fix_mm"] > config.STITCH_REG_MAX_FIX_MM
                               or item["fix_deg"] > config.STITCH_REG_MAX_FIX_DEG)
                          for item in report_lim["edges"] + report_lim["dropped"]),
                  f"edges={len(report_lim['edges'])} dropped={len(report_lim['dropped'])}")
            feature = register.RegisterSettings.from_params({"reg_algorithm": "feature"})
            feature_logs: list = []
            report_feature = register.register(reg_samples, data["X_bias"], data["roi"],
                                               settings=feature,
                                               on_log=lambda level, message:
                                               feature_logs.append(message))
            check("特征 ICP：跑通且日志给出特征点数",
                  bool(report_feature["edges"] or report_feature["dropped"])
                  and any("特征点" in message for message in feature_logs),
                  f"edges={len(report_feature['edges'])}")
            color = register.RegisterSettings.from_params({"reg_algorithm": "coloricp"})
            color_logs: list = []
            report_color = register.register(reg_samples, data["X_bias"], data["roi"],
                                             settings=color,
                                             on_log=lambda level, message:
                                             color_logs.append(message))
            check("ColorICP：fixture 无 rgb → 逐边回退基线（有 WARN、不崩）",
                  any("缺 rgb" in message or "回退" in message for message in color_logs)
                  and bool(report_color["edges"] or report_color["dropped"]),
                  str(color_logs[:2]))

            print("\n[22] 框里没点的样本：排除出配准，但保留在机械臂位姿上")
            rng = np.random.default_rng(3)
            far = rng.uniform(-0.05, 0.05, (4000, 3)) + np.array([0.0, 0.0, 1.20])
            extra = {"name": "scan_004", "index": 4, "xyz": far, "rgb": None,
                     "flange_matrix": reg_samples[0]["flange_matrix"], "flange_pose": None}
            report4 = register.register(reg_samples + [extra], data["X_bias"], data["roi"])
            check("它进了 unusable 名单（说明原因）",
                  [item["name"] for item in report4["unusable"]] == ["scan_004"]
                  and "裁剪盒" in report4["unusable"][0]["reason"], str(report4["unusable"]))
            check("它被点名孤立、修正为 0（继续用机械臂位姿）",
                  report4["isolated"] == ["scan_004"]
                  and all(abs(item["mm"]) < 1e-6 and not item["touched"]
                          for item in report4["corrections"] if item["name"] == "scan_004"),
                  str(report4["corrections"]))
            check("其余样本仍配准准确（<0.5mm）",
                  max(reg_fixture.relative_pose_error(data["poses_true"], report4["poses"], i, i + 1)[0]
                      for i in range(2)) < 0.5)

            print("\n[23] StitchRunner.stitch_registered：守卫 + 不落盘")
            biased = cloud.Handeye(X=data["X_bias"], session="bias", main_label="配准测试")
            try:
                runner.stitch_registered(biased, indices=[1, 2])
                check("没给 ROI → 拒绝", False, "居然跑下去了")
            except StitchError as exc:
                check("没给 ROI → 拒绝", "裁剪盒" in str(exc), str(exc))
            try:
                runner.stitch_registered(biased, indices=[1], roi_mm=[[-100.0] * 3, [100.0] * 3])
                check("只勾 1 个样本 → 拒绝", False, "居然跑下去了")
            except StitchError as exc:
                check("只勾 1 个样本 → 拒绝", "2 个" in str(exc), str(exc))

            writer_reg = ScanWriter(root=root / "stitch_data", name="scan_registered")
            write_fixture_samples(writer_reg, reg_samples)
            runner_reg = StitchRunner(settings=StitchSettings(pixel_stride=2), camera=None,
                                      writer=writer_reg, robot=None)
            before = sorted(item.name for item in writer_reg.directory.iterdir())
            roi_mm = [[value * 1000.0 for value in data["roi"][0]],
                      [value * 1000.0 for value in data["roi"][1]]]
            summary = runner_reg.stitch_registered(biased, roi_mm=roi_mm)
            after = sorted(item.name for item in writer_reg.directory.iterdir())
            check("跑通并合并（位姿来源 = icp）",
                  summary["poses_source"] == "icp" and summary["points"] > 1000,
                  f"{summary['points']} 点 / {summary['poses_source']}")
            check("不落盘：会话目录里没多出 stitched/",
                  "stitched" not in after and after == before, f"{before} → {after}")
            check("带上了配准诊断（边 / 修正 / 中位 / saved=False）",
                  bool(summary["registration"]["edges"])
                  and bool(summary["registration"]["corrections"])
                  and summary["registration"]["median_mm"] < 20.0
                  and summary["saved"] is False)
            check("合并后的样本数 / 参与清单齐全",
                  len(summary["per_sample"]) == len(reg_samples)
                  and summary["indices"] == [1, 2, 3]
                  and summary["total_available"] == 3)

    print("\n[13] SDK 对账函数（无相机时应安静返回 None 或给出数值）")
    result = cloud.spot_check_sdk(np.zeros((4, 4), dtype=np.uint16),
                                  {"fx": 400, "fy": 400, "ppx": 1.5, "ppy": 1.5,
                                   "model": "distortion.brown_conrady", "coeffs": [0] * 5,
                                   "w": 4, "h": 4},
                                  0.0001, None)
    check("没外参时返回 None", result is None, str(result))

    failed = [name for name, ok in _RESULTS if not ok]
    total = len(_RESULTS)
    print(f"\n{'=' * 66}")
    if failed:
        print(f"失败 {len(failed)}/{total}：")
        for name in failed:
            print(f"  ✗ {name}")
        return 1
    print(f"全部通过：{total} 项")
    return 0


if __name__ == "__main__":
    sys.exit(main())
