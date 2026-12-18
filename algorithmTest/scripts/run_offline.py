"""Run the portable D405 regression baseline without a robot or camera."""
import os
from pathlib import Path
import subprocess
import sys


MODULE = Path(__file__).resolve().parents[1]
APP = MODULE / 'd405_handeye'
MODELS = MODULE / 'models' / 'rm75'
SUITES = (
    ('test_optional_path_scan.py', True),
    ('test_continuous_ik.py', True),
    ('test_registration_ik.py', True),
    ('test_lingbot_device.py', False),
    ('test_reference_mesh_sampling.py', False),
    ('test_editor_handoff.py', True),
    ('test_contact_ik.py', True),
    ('test_point_cloud_collision.py', True),
    ('test_runtime_entry.py', True),
    ('test_geometry_program_revocation.py', True),
    ('test_poly_reference_binding.py', True),
    ('test_chassis_navigation_panel.py', False),
    ('test_canfd_frequency.py', False),
    ('test_scan_sequence.py', False),
    ('gui_stitch_positions.py', False),
    ('test_visible_mesh.py', False),
    ('test_visual_binding.py', False),
    ('test_visual_inspection.py', False),
    ('test_visual_mesh.py', False),
    ('test_visual_surface.py', False),
    ('test_visual_servo.py', True),
    ('gui_visual_servo.py', False),
    ('test_canfd_observe.py', True),
    ('gui_canfd_observe.py', False),
    ('test_force_stream.py', True),
    ('test_force_diagnostics.py', False),
    ('gui_ik_smoke.py', True),
    ('gui_live_robot_smoke.py', True),
)


def main():
    env = dict(os.environ, QT_QPA_PLATFORM='offscreen', OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
    env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(APP), env.get('PYTHONPATH'))))
    failures = []
    for name, needs_models in SUITES:
        command = [sys.executable, '-X', 'utf8', '-X', 'faulthandler', str(MODULE / 'tests' / name)]
        if needs_models:
            command.append(str(MODELS))
        print(f'\n[{name}]', flush=True)
        result = subprocess.run(command, cwd=MODULE, env=env, check=False)
        if result.returncode:
            failures.append(name)
    print(f'\nPassed {len(SUITES) - len(failures)}/{len(SUITES)} suites.')
    if failures:
        print('Failed suites: ' + ', '.join(failures), file=sys.stderr)
    return bool(failures)


if __name__ == '__main__':
    sys.exit(main())
