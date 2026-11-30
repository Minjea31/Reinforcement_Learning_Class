"""Validated reset cases and shared, disjoint episode schedules."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from simulation.dual_reacher import MODEL_PATH
from simulation.reward_design import UNIFIED_SCHEME, STUDY_REWARD_VERSIONS


SCENARIOS = ('solo', 'obstacle', 'handoff')
SCENARIO_WEIGHTS = (50, 30, 20)
VALIDATION_COLD = 1_300_000_000
VALIDATION_WARM = VALIDATION_COLD + 10_000
TEST_COLD = 2_300_000_000
TEST_WARM = TEST_COLD + 10_000
RECORDING_SEED = 2_200_000_000
SPLIT_COUNTS = {'train': (6, 4, 3), 'validation': (15, 9, 6), 'test': (6, 4, 3)}
VALIDATION_EPISODES = 2*sum(SPLIT_COUNTS['validation'])
WARM_VALIDATION_EPISODES = 20
RECORDING_OFFSETS = (0, 1, 30, 31, 48, 49)
ASSISTED_MIX = dict(original=40, near=20, prelift=15, warm=10, preplace=15)
ASSISTED_BLOCK = 400
ASSISTED_START_BLOCK = 20


def catalog_environment():
    return dict(version=STUDY_REWARD_VERSIONS[UNIFIED_SCHEME], mujoco=mujoco.__version__,
                model_sha256=hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest())


def read_catalog(path):
    raw = Path(path).read_bytes()
    catalog = json.loads(raw)
    if catalog.get('environment') != catalog_environment():
        raise ValueError('Regenerate the transport catalog for this reward and MuJoCo model')
    if not catalog.get('approved') or catalog.get('success_bonus') not in (120, 160, 200):
        raise ValueError('The transport catalog must pass the physical and reward checks')
    near_pickup = catalog.get('near_pickup')
    if near_pickup is not None and (not near_pickup.get('source_sha256') or near_pickup.get('cold_fraction') != .5):
        raise ValueError('Invalid near-pickup catalog settings')
    assisted = catalog.get('assisted_start')
    if assisted is not None and (not near_pickup or not assisted.get('source_sha256')
                                 or assisted.get('mix') != ASSISTED_MIX):
        raise ValueError('Invalid assisted-start catalog settings')
    identifiers = set()
    for split, counts in SPLIT_COUNTS.items():
        cases = catalog['splits'][split]
        for kind, count in zip(SCENARIOS, counts):
            for side in range(2):
                group = [case for case in cases if (case['kind'], case['side']) == (kind, side)]
                if len(group) != count:
                    raise ValueError(f'Incomplete transport catalog: {split}, {kind}, arm {side}')
                for case in group:
                    identity = (tuple(case['start']), tuple(case['goal']), tuple(case['obstacle']))
                    if identity in identifiers or not case.get('warm') or len(case.get('pose', ())) != 14:
                        raise ValueError('Invalid or duplicate transport reset case')
                    if not all(case['proof'][mode]['success'] for mode in ('cold','warm')):
                        raise ValueError('A catalog case must complete from both start states')
                    if near_pickup and split == 'train':
                        near = case.get('near', {})
                        proof = case['proof'].get('near', {})
                        if (not near.get('physics') or len(near.get('target', ())) != 14
                                or not proof.get('success') or not .07 <= proof.get('distance', 0.) <= .13
                                or (kind == 'handoff' and not proof.get('handoff'))):
                            raise ValueError('Each training case needs a verified open-gripper near start')
                    if assisted and split == 'train':
                        for mode in ('prelift', 'preplace'):
                            snapshot = case.get(mode, {})
                            proof = case['proof'].get(mode, {})
                            if (not snapshot.get('physics') or len(snapshot.get('target', ())) != 14
                                    or not proof.get('success') or (kind == 'handoff' and not proof.get('handoff'))):
                                raise ValueError(f'Each training case needs a verified {mode} reset')
                        if (not .02 <= case['proof']['preplace'].get('clearance', 0.) <= .05
                                or case['preplace'].get('carrier') not in (0, 1)
                                or bool(case['preplace'].get('handoff')) != (kind == 'handoff')):
                            raise ValueError('A lowering reset must start with a held payload above the goal')
                    if kind == 'handoff':
                        # Conservatively bound the sum of shoulder-to-pad and
                        # center-to-object-surface reach even at full extension.
                        giver_x = -.68 if side == 0 else .68
                        if (min(abs(case['start'][0]+giver_x),abs(case['goal'][0]-giver_x))<=1.02
                                or not all(case['proof'][mode]['handoff'] for mode in ('cold','warm'))):
                            raise ValueError('A transfer case must span both arms and prove a handoff')
                        if assisted and not case['proof'].get('strict_handoff'):
                            raise ValueError('A transfer case must pass the assisted task success check')
                    identifiers.add(identity)
    return catalog, hashlib.sha256(raw).hexdigest()


def grouped_cases(cases):
    return {(kind, side): [case for case in cases if case['kind'] == kind and case['side'] == side]
            for kind in SCENARIOS for side in range(2)}


def evaluation_cases(cases, warm=False):
    groups = grouped_cases(cases)
    ordered = []
    for kind, count in zip(SCENARIOS, (5, 3, 2) if warm else (None, None, None)):
        ordered.extend(case for pair in zip(groups[kind, 0][:count], groups[kind, 1][:count])
                       for case in pair)
    return ordered


@lru_cache(maxsize=128)
def training_slots(block):
    slots = [(kind, side, warm) for kind, weight in zip(SCENARIOS, SCENARIO_WEIGHTS)
             for side in range(2) for warm, fraction in ((False, 4), (True, 1))
             for _ in range(weight*fraction//10)]
    order = np.random.default_rng((block, 9487)).permutation(len(slots))
    return tuple(slots[index] for index in order)


@lru_cache(maxsize=128)
def near_training_slots(block):
    cold_groups = {}
    for index, (kind, side, warm) in enumerate(training_slots(block)):
        if not warm:
            cold_groups.setdefault((kind, side), []).append(index)
    rng = np.random.default_rng((block, 7214))
    return frozenset(int(index) for group in cold_groups.values()
                     for index in rng.permutation(group)[:len(group)//2])


@lru_cache(maxsize=128)
def assisted_training_slots(block):
    rng = np.random.default_rng((block, 27931))
    by_mode = {}
    for mode, share in ASSISTED_MIX.items():
        cases = [(kind, side, mode) for kind, weight in zip(SCENARIOS, SCENARIO_WEIGHTS)
                 for side in range(2) for _ in range(ASSISTED_BLOCK*weight*share//20_000)]
        by_mode[mode] = [cases[index] for index in rng.permutation(len(cases))]
    starts = [mode for mode, share in ASSISTED_MIX.items()
              for _ in range(ASSISTED_START_BLOCK*share//100)]
    return tuple(by_mode[mode].pop() for _ in range(ASSISTED_BLOCK//ASSISTED_START_BLOCK)
                 for mode in rng.permutation(starts))


def select_case(catalog, seed):
    if seed < 1_000_000_000:
        assisted = bool(catalog.get('assisted_start'))
        if assisted:
            block, offset = divmod(seed, ASSISTED_BLOCK)
            kind, side, mode = assisted_training_slots(block)[offset]
            warm = mode in ('warm', 'preplace')
        else:
            block, offset = divmod(seed, 100)
            kind, side, warm = training_slots(block)[offset]
            mode = 'warm' if warm else 'original'
            if not warm and catalog.get('near_pickup') and offset in near_training_slots(block):
                mode = 'near'
        cases = [case for case in catalog['splits']['train']
                 if (case['kind'], case['side']) == (kind, side)]
        index = np.random.default_rng((seed, 521)).integers(len(cases))
        case = cases[index]
        if mode == 'near':
            case = dict(case, near_reset=True)
        elif mode in ('prelift', 'preplace'):
            case = dict(case, assisted_reset=mode)
        return case, warm
    if seed >= TEST_COLD:
        warm = seed >= TEST_WARM
        base = TEST_WARM if warm else TEST_COLD
        cases = evaluation_cases(catalog['splits']['test'], warm)
    elif seed >= RECORDING_SEED:
        warm, base = False, RECORDING_SEED
        cases = evaluation_cases(catalog['splits']['validation'])
    elif seed >= 2_000_000_000:
        # Preserve the layout IDs recorded by older archive manifests.
        warm, base = False, 2_100_000_000
        cases = evaluation_cases(catalog['splits']['test'])
    else:
        warm = seed >= VALIDATION_WARM
        base = VALIDATION_WARM if warm else VALIDATION_COLD
        cases = evaluation_cases(catalog['splits']['validation'], warm)
    return cases[(seed-base) % len(cases)], warm
