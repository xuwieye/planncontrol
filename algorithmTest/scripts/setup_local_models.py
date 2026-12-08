"""Install the included RM75 model files in a new application checkout."""
from hashlib import sha256
import json
from pathlib import Path


MODULE = Path(__file__).resolve().parents[1]
APP = MODULE / 'd405_handeye'
FIXTURES = MODULE / 'models' / 'rm75'
MOTION = APP / 'motion_data'
MODEL_FILES = ('physical_model.urdf', 'model_bounds.json')


def main():
    models = {MOTION / name: (FIXTURES / name).read_bytes() for name in MODEL_FILES}
    paths = {
        'cleanbot_hardware/board_plan.py': (APP / 'cleanbot_hardware' / 'board_plan.py').read_bytes(),
        'motion_data/model_bounds.json': models[MOTION / 'model_bounds.json'],
    }
    manifest = {name: sha256(contents).hexdigest() for name, contents in paths.items()}
    manifest_path = MOTION / 'planner_manifest.json'

    for target, expected in models.items():
        if target.exists() and target.read_bytes() != expected:
            raise SystemExit(f'Existing model differs from the bundled model: {target}')
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding='utf-8')) != manifest:
        raise SystemExit(f'Existing planner manifest differs: {manifest_path}')

    MOTION.mkdir(parents=True, exist_ok=True)
    for target, contents in models.items():
        if not target.exists():
            with target.open('xb') as handle:
                handle.write(contents)
    if not manifest_path.exists():
        with manifest_path.open('x', encoding='utf-8') as handle:
            json.dump(manifest, handle, indent=2)
            handle.write('\n')
    print(f'RM75 model files and planner manifest available in {MOTION}')


if __name__ == '__main__':
    main()
