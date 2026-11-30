import json
from pathlib import Path
import tempfile
import unittest

from training.study_checkpoint import checked_bundle, recover_unified_bundle, save_bundle
from training.unified_study import Recordings, recording_complete


class Payload:
    def __init__(self, steps):
        self.num_timesteps = steps

    def save(self, path):
        path.write_text(str(self.num_timesteps))


class UnifiedCheckpointTests(unittest.TestCase):
    def save(self, run, steps):
        payload = Payload(steps)
        return save_bundle(run, payload, payload, dict(algorithm='ppo', env_config={}), 31,
                           'latest', state={'version':1}, jobs=dict(validate=True, record_episodes=1))

    def test_damaged_latest_recovers_the_previous_committed_jobs(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            expected = self.save(run, 45)
            self.save(run, 96)
            (run/'latest/model.zip').write_text('corrupted')
            self.assertEqual(recover_unified_bundle(run), expected)
            self.assertEqual(checked_bundle(run/'latest'), expected)
            self.assertEqual(len(list(run.glob('latest.damaged-*'))), 1)

    def test_recording_tracks_its_committed_model_and_survives_later_checkpoints(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            self.save(run, 45)
            recordings = Recordings(run)
            recordings.committed_steps = 45
            recordings.enqueue(45, 1)
            recording, job = recordings.pending()[0]
            self.save(run, 60)
            self.assertEqual(checked_bundle(recording/'checkpoint')['steps'], 45)
            output = recording/'videos'
            output.mkdir()
            manifest = dict(checkpoint_steps=45, checkpoint_sha256=job['checkpoint_sha256'],
                            entries=[dict(video='replay.mp4', poster='poster.jpg', metadata='replay.json')])
            (output/'replays.json').write_text(json.dumps(manifest))
            self.assertFalse(recording_complete(output,45,1,job['checkpoint_sha256']))
            for filename in manifest['entries'][0].values():
                (output/filename).write_text('present')
            self.assertFalse(recordings.pending())


if __name__ == '__main__':
    unittest.main()
