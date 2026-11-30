"""Exercise promotion and checkpoint restart with deterministic evaluations."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from training import demonstration_study as study


class DemonstrationStudyTests(TestCase):
    def test_next_objective_clones_once_and_resumes(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            run = root/'tactile-shelf/ppo'
            run.mkdir(parents=True)
            catalog = root/'catalog.json'
            cases = [dict(color=color, start=[.18, -.195, .627]) for color in range(9)]
            catalog.write_text(json.dumps(dict(version=2, splits=dict.fromkeys(
                ('train', 'validation', 'test'), cases))))
            stopped = False
            cloned = []

            def evaluate(*_, env_config, **__):
                nonlocal stopped
                if env_config['pickup_goal'] == 'lift_1cm' and len(cloned) == 2:
                    stopped = True
                    return None
                return dict(success_rate=1.)

            def demonstrations(config, *_):
                return (np.zeros((16, 66), dtype=np.float32),
                        np.zeros((16, 7), dtype=np.float32), config['objective'])

            clone = study.clone_policy

            def track_clone(model, norm, batch, stopping):
                cloned.append(batch[2])
                return clone(model, norm, batch, stopping)

            with (patch.multiple(study, ROLLOUT=16, SAVE_EVERY=16, EVAL_EVERY=16, SHELF_CATALOG=catalog),
                  patch('evaluation.evaluate.evaluate_policy', side_effect=evaluate),
                  patch('training.demonstration_data.load_batch', side_effect=demonstrations),
                  patch.object(study, 'clone_policy', side_effect=track_clone)):
                self.assertEqual(study.train(root, 'tactile-shelf', 'ppo', lambda: stopped), 130)
                stopped = False
                self.assertEqual(study.train(root, 'tactile-shelf', 'ppo', lambda: stopped), 130)

            first = 'stage-1/level-0-grasp'
            next_goal = 'stage-1/level-0-lift_1cm'
            self.assertEqual(cloned, [first, next_goal])
            metadata = study.json_data(run/'latest/metadata.json')
            self.assertEqual(metadata['steps'], 32)
            self.assertEqual(metadata['config']['demonstration_sha256'], next_goal)
            self.assertTrue((run/'validation'/first/'after-training-32.json').is_file())
            self.assertTrue((run/'validation'/next_goal/'before-cloning.json').is_file())
