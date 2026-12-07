"""Deterministic episode seeds for comparing independent learners."""
import gymnasium as gym


TRAINING_SEED_LIMIT = 1_000_000_000


class EpisodeSeeds(gym.Wrapper):
    """Same nth reset seed across algorithms, independent of episode length."""
    def __init__(self, env, first_seed, *, log_seed=False, seed_limit=TRAINING_SEED_LIMIT):
        super().__init__(env)
        self.next_seed = first_seed
        self.current_seed = None
        self.log_seed = log_seed
        self.seed_limit = seed_limit

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.next_seed = seed
        chosen = self.next_seed % self.seed_limit
        self.next_seed += 1
        self.current_seed = chosen
        obs, info = self.env.reset(seed=chosen, options=options)
        return obs, dict(info, scenario_seed=chosen)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self.log_seed:
            info['training_seed'] = self.current_seed
        return obs, reward, terminated, truncated, info
