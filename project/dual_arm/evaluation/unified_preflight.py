"""Prove that mixed reset cases and their reward ordering work in MuJoCo."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import mujoco
import numpy as np

from simulation.dual_reacher import MAX_ROT, quat_rotvec, rotvec_quat
from simulation.layout_sampling import HIDDEN_OBSTACLE, HOME, OBSTACLE_SIZE
from simulation.unified_catalog import ASSISTED_MIX, SCENARIOS, SPLIT_COUNTS, catalog_environment, read_catalog
from simulation.unified_transport import UnifiedTransportEnv
from training.history import atomic_json


class UnverifiedCase(Exception):
    pass


def _rotation(vector):
    result = np.empty(9)
    mujoco.mju_quat2Mat(result, rotvec_quat(vector))
    return result.reshape(3, 3)


def _rotvec(rotation):
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, np.ascontiguousarray(rotation).ravel())
    return quat_rotvec(quaternion)


_TWISTS = [_rotation([angle, 0., 0.]) for angle in np.linspace(-np.pi, np.pi, 49)]
_INCREMENTS = np.array([.012]*6 + [.15] + [.012]*6 + [.15])


class PhysicalProbe:
    """An offline waypoint controller using the same incremental actions as PPO/A2C."""
    def __init__(self, env):
        self.env = env
        self.target = env.target_action.copy()
        self.actions = []
        self.discounted = 0.
        self.discount = 1.
        self.phase = 'reset'
        self.info = env.info()
        self.done = False

    def move(self, arm, point=None, *, grip=None, steps=42, axis=None):
        if point is not None:
            self.target[7*arm:7*arm+6] = _arm_pose(arm, point, axis, self.target[7*arm:7*arm+6])
        if grip is not None:
            self.target[7*arm+6] = grip
        for _ in range(steps):
            if self.done:
                break
            self.step(np.clip((self.target-self.env.target_action)/_INCREMENTS, -1., 1.))

    def step(self, action):
        _, reward, terminated, truncated, self.info = self.env.step(action)
        self.actions.append(action.copy())
        self.discounted += self.discount*reward
        self.discount *= self.env.reward_gamma
        self.done = terminated or truncated

    def replay(self, actions):
        for action in actions:
            if self.done:
                break
            self.step(action)
        return self

    def wait(self):
        while not self.done:
            self.step(np.zeros(14))
        return self

    def score(self):
        return dict(success=self.info.get('is_success', False), steps=len(self.actions),
                    reward=self.env.episode_return, discounted_reward=self.discounted,
                    torque=self.env.episode_torque, gripper=self.env.episode_gripper,
                    handoff=self.env.handoff_complete, collisions=self.env.collision_total)


def _arm_pose(arm, point, axis, previous):
    """Find a joint-limited grasp pose by solving the two-link triangle."""
    sign = 1 if arm == 0 else -1
    axis = np.array([0., 1., 0.]) if axis is None else axis.copy()
    if axis[1]*sign < 0:
        axis = -axis
    base = np.diag([sign, sign, 1])
    offset = np.asarray(point)-[-.68*sign, 0., 1.05]
    along_axis = offset @ axis
    plane = offset-along_axis*axis
    distance = np.linalg.norm(plane)
    if distance < 1e-6:
        raise UnverifiedCase('singular waypoint')
    upper_plane_squared = .43**2-along_axis**2
    forearm = np.hypot(.36, .085)
    along = (distance**2+upper_plane_squared-forearm**2)/(2*distance)
    height_squared = upper_plane_squared-along**2
    if height_squared < 0:
        raise UnverifiedCase('unreachable waypoint')
    direction = plane/distance
    normal = np.cross(axis, direction)
    best_cost, best = np.inf, None
    for elbow_sign in (-1, 1):
        elbow = along_axis*axis+along*direction+elbow_sign*np.sqrt(height_squared)*normal
        if elbow[2]+1.05 < .638:
            continue
        lower = (offset-elbow)/forearm
        across = np.cross(lower, axis)
        palm = np.column_stack(((.36*lower+.085*across)/forearm, axis,
                                (-.085*lower+.36*across)/forearm))
        if palm[2, 2] < .4:
            continue
        upper = base.T @ elbow/.43
        swing_axis = np.cross([1., 0., 0.], upper)
        length = np.linalg.norm(swing_axis)
        swing = _rotation(swing_axis*(np.arctan2(length, upper[0])/length)) if length else np.eye(3)
        for twist in _TWISTS:
            shoulder = swing @ twist
            lower_joint = shoulder.T @ base.T @ palm
            angles = np.r_[_rotvec(shoulder), _rotvec(lower_joint)]/MAX_ROT
            norms = np.linalg.norm(angles.reshape(2, 3), axis=1)
            if np.any(norms > .985):
                continue
            cost = np.linalg.norm(angles-previous)+.1*(1.-palm[2, 2])+.015*np.sum(norms**4)
            if cost < best_cost:
                best_cost, best = cost, angles
    if best is None:
        raise UnverifiedCase('joint limit or table clearance')
    return best


def candidate(kind, side, seed):
    rng = np.random.default_rng(seed)
    sign = -1 if side == 0 else 1
    start_y = rng.uniform(-.305, -.21)
    start = [sign*rng.uniform(.477, .516), start_y, .625]
    obstacle, size = HIDDEN_OBSTACLE.tolist(), OBSTACLE_SIZE.tolist()
    if kind == 'handoff':
        start[1] = start_y = rng.uniform(-.252, -.194)
        goal = [-sign*rng.uniform(.399, .449), start_y+rng.uniform(-.012, .028), .625]
    elif kind == 'obstacle':
        start[1] = start_y = rng.uniform(-.35, -.315)
        goal = [sign*rng.uniform(.141, .19), rng.uniform(-.020, .005), .625]
        size = [rng.uniform(.06, .075), rng.uniform(.035, .04), rng.uniform(.05, .073)]
        obstacle = [(start[0]+goal[0])/2, (start_y+goal[1])/2, .60+size[2]]
    else:
        goal = [sign*rng.uniform(.125, .18), start_y+rng.uniform(-.04, .065), .625]
    return dict(kind=kind, side=side, start=start, goal=goal, obstacle=obstacle, size=size, seed=seed)


def physical_path(env, *, capture_approach=False):
    probe = PhysicalProbe(env)
    arm = env.initial_side
    receiver = 1-arm
    kind = env.case['kind']
    sign = -1 if arm == 0 else 1
    grasp_offset = np.array([sign*.056, 0, 0]) if kind == 'handoff' else np.zeros(3)
    probe.phase = 'pickup'
    probe.move(receiver, HOME[receiver], steps=85)
    probe.move(arm, env.start+grasp_offset+[0, 0, .105], steps=85)
    approach = len(probe.actions)
    approach_snapshot = env.carry_snapshot() if capture_approach else None
    probe.move(arm, env.start+grasp_offset+[0, 0, .002], steps=64)
    probe.move(arm, grip=-1., steps=45)
    prelift = len(probe.actions)
    for height in (.045, .10, .19):
        probe.move(arm, env.start+grasp_offset+[0, 0, height], steps=39)
    if not env.qualified:
        raise UnverifiedCase(f'pickup progress {env.pickup_progress}')
    warm = env.carry_snapshot()
    pickup = len(probe.actions)

    if kind == 'handoff':
        probe.phase = 'handoff'
        exchange = np.array([0., (env.start[1]+env.goal[1])/2, .625])
        for fraction in np.linspace(.2, 1., 5):
            position = (1-fraction)*env.start+fraction*exchange
            probe.move(arm, position+grasp_offset+[0, 0, .19], steps=34)
        for height in (.145, .055, .012):
            rotation = env.data.xmat[env.payload_id].reshape(3, 3)
            position = env.data.xpos[env.payload_id]-rotation@grasp_offset
            probe.move(receiver, position+[0, 0, height], steps=48, axis=rotation[:, 1])
        probe.move(receiver, grip=-1., steps=42)
        if not np.all(env.grasp_seconds >= .1-1e-9):
            raise UnverifiedCase('receiver did not sustain a two-pad grip')
        probe.move(arm, grip=1., steps=25)
        probe.move(arm, HOME[arm]+[0, 0, .05], steps=71)
        if not env.handoff_complete:
            raise UnverifiedCase('receiver did not take over in the air')
        arm = receiver
        grasp_offset = -grasp_offset
        for height in (.785, .845, .90):
            position = env.data.site_xpos[env.sites[arm]].copy()
            position[2] = height
            probe.move(arm, position, steps=44)

    probe.phase = 'transport'
    site = env.data.site_xpos[env.sites[arm]].copy()
    travel_height = .91 if kind in ('obstacle', 'handoff') else .825
    target = np.r_[env.goal[:2]+grasp_offset[:2], travel_height]
    for fraction in np.linspace(0., 1., 8)[1:]:
        point = (1-fraction)*site+fraction*target
        point[2] = travel_height
        probe.move(arm, point, steps=48)
    above_goal = len(probe.actions)

    probe.phase = 'placement'
    for height in (.23, .18, .145, .12, .095, .074, .055, .04, .025, .015, .007, .001):
        if height > env.data.site_xpos[env.sites[arm], 2]-.605:
            continue
        position = env.data.site_xpos[env.sites[arm]].copy()
        position[:2] += np.clip(env.goal[:2]-env.data.xpos[env.payload_id, :2], -.018, .018)
        position[2] = env.goal[2]+height
        probe.move(arm, position, steps=39)
        if env.release_ready and probe.info['goal_distance'] < .027:
            break
    if not env.release_ready:
        reason = 'no held table support in the goal'
        raise UnverifiedCase(f'{reason} ({probe.info["goal_distance"]:.3f} m)')
    before_release = len(probe.actions)
    probe.move(arm, grip=1., steps=25)
    # Wait with a raised, open palm while the object's independent hold clock runs.
    retreat = env.data.site_xpos[env.sites[arm]].copy()
    retreat[2] += .10
    probe.move(arm, retreat, steps=100)
    if not probe.score()['success']:
        raise UnverifiedCase(f'placement did not settle ({probe.info["goal_distance"]:.3f} m)')
    if kind in ('obstacle', 'solo') and env.collision_total:
        raise UnverifiedCase('obstacle or inter-arm contact along the reference path')
    return probe, warm, dict(approach=approach, prelift=prelift, pickup=pickup, above_goal=above_goal,
                             before_release=before_release, carry_arm=arm,
                             approach_snapshot=approach_snapshot)


def reward_trials(env, case, warm, reference, marks):
    offset = marks['pickup'] if warm else 0
    actions = reference.actions[offset:]
    arm = marks['carry_arm']
    result = {}
    for kind in ('complete', 'idle', 'hold', 'hold_over_goal', 'drop_above_goal', 'repeat', 'push'):
        env.reset(seed=case['seed'], options=dict(case=case, warm=warm))
        probe = PhysicalProbe(env)
        if kind == 'complete':
            probe.replay(actions)
        elif kind == 'hold':
            probe.replay(reference.actions[offset:marks['pickup']]).wait()
        elif kind == 'hold_over_goal':
            # End the reference path before the object touches the target table.
            # A closed gripper can lose contact on the table and still place it.
            probe.replay(reference.actions[offset:marks['above_goal']]).wait()
        elif kind == 'drop_above_goal':
            probe.replay(reference.actions[offset:marks['above_goal']])
            probe.target = env.target_action.copy()
            probe.move(arm, grip=1., steps=30)
            probe.wait()
        elif kind == 'repeat':
            positions = (env.data.site_xpos[env.sites[env.initial_side]].copy(), env.start+[0, 0, .12])
            if not warm:
                try:
                    for _ in range(2):
                        for pos in positions[::-1]:
                            probe.move(env.initial_side, pos, grip=1., steps=60)
                except UnverifiedCase:
                    pass
            probe.wait()
        elif kind == 'push':
            if not warm:
                direction = (env.goal-env.start)/np.linalg.norm(env.goal-env.start)
                try:
                    for point in (env.start-.12*direction+[0, 0, .08], env.start-.12*direction,
                                  env.start+.12*direction):
                        probe.move(env.initial_side, point, grip=1., steps=65)
                except UnverifiedCase:
                    pass
            probe.wait()
        else:
            probe.wait()
        result[kind] = probe.score()
    return result


def verify_group(kind, side, count, trial_limit):
    env = UnifiedTransportEnv(verification=True)
    group, trials, failures = [], {}, {}
    first_seed = 7451+10_000*(2*SCENARIOS.index(kind)+side)
    try:
        for seed in range(first_seed, first_seed+trial_limit):
            case = candidate(kind, side, seed)
            try:
                env.reset(seed=seed, options={'case': case})
                case['pose'] = env.target_action.tolist()
                env.reset(seed=seed, options={'case': case})
                if any(env.info()['grasped']):
                    raise UnverifiedCase('cold reset already touching')
                probe, case['warm'], marks = physical_path(env)
                cold_score = probe.score()
                env.reset(seed=seed, options={'case': case, 'warm': True})
                if not env.info()['grasped'][side] or env.info()['table_support']:
                    raise UnverifiedCase('restored lift had no airborne grip')
                warm_score = PhysicalProbe(env).replay(probe.actions[marks['pickup']:]).score()
                if not warm_score['success'] or (kind == 'handoff' and not warm_score['handoff']):
                    raise UnverifiedCase('warm reference trajectory did not complete')
                case['proof'] = {'cold': cold_score, 'warm': warm_score}
                if not group:
                    trials = {mode: reward_trials(env, case, mode == 'warm', probe, marks)
                              for mode in ('cold', 'warm')}
                group.append(case)
                if len(group) == count:
                    break
            except (UnverifiedCase, ValueError, RuntimeError) as error:
                reason = str(error).split(' (')[0]
                failures[reason] = failures.get(reason, 0)+1
        return kind, side, group, trials, failures
    finally:
        env.close()


def select_success_bonus(trials):
    for bonus in (120, 160, 200):
        passed = True
        for modes in trials.values():
            for scores in modes.values():
                complete = scores['complete']
                raw = complete['reward'] + bonus-120
                discounted = complete['discounted_reward'] + (bonus-120)*.999**(complete['steps']-1)
                passed &= complete['success'] and all(
                    not score['success'] and raw > score['reward'] and discounted > score['discounted_reward']
                    for name, score in scores.items() if name != 'complete')
        if passed:
            return bonus
    return None


def verify_near_case(case, bonus):
    env = UnifiedTransportEnv(verification=True)
    try:
        env.success_bonus = bonus
        env.reset(seed=case['seed'], options={'case': case})
        original_distance = env.reward_state(env.info()).hand_distances[case['side']]
        reference, _, marks = physical_path(env, capture_approach=True)
        updated = dict(case, near=marks['approach_snapshot'])
        _, info = env.reset(seed=case['seed'], options={'case': dict(updated, near_reset=True)})
        distance = env.reward_state(info).hand_distances[case['side']]
        fingers_open = np.all(env.data.qpos[env.finger_joints] >= .04)
        if (not .07 <= distance <= .13 or not info['table_support'] or info['payload_robot_contacts']
                or any(info['grasped']) or info['arm_contacts'] or info['obstacle_contacts']
                or not fingers_open):
            raise UnverifiedCase(f'Unsafe near reset for seed {case["seed"]}, distance {distance:.3f} m')
        proof = PhysicalProbe(env).replay(reference.actions[marks['approach']:]).score()
        if not proof['success'] or (case['kind'] == 'handoff' and not proof['handoff']):
            raise UnverifiedCase(f'Near reset did not complete the task for seed {case["seed"]}')
        updated['proof'] = dict(case['proof'], near=dict(proof, distance=distance, original_distance=original_distance))
        return updated
    finally:
        env.close()


def build_near_catalog(source, output, workers):
    if source.resolve() == output.resolve():
        raise ValueError('Write the near catalog to a separate path')
    catalog, digest = read_catalog(source)
    if catalog.get('near_pickup'):
        raise ValueError('Use the original approved catalog as the comparison baseline')
    cases = catalog['splits']['train']
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(verify_near_case, case, catalog['success_bonus']) for case in cases]
        verified = [job.result() for job in jobs]
    catalog['splits']['train'] = verified
    catalog['near_pickup'] = dict(source_sha256=digest, cold_fraction=.5)
    atomic_json(output, catalog)
    proofs = [case['proof']['near'] for case in verified]
    atomic_json(output.with_name(output.stem+'_report.json'), dict(
        status='approved', original_catalog_sha256=digest, verified=len(proofs),
        by_side={side:sum(case['side']==side for case in verified) for side in (0, 1)},
        near_distance_cm=[round(100*min(proof['distance'] for proof in proofs), 2),
                          round(100*max(proof['distance'] for proof in proofs), 2)],
        original_distance_cm=[round(100*min(proof['original_distance'] for proof in proofs), 2),
                              round(100*max(proof['original_distance'] for proof in proofs), 2)]))
    print(f'{len(proofs)} physically verified near starts saved.', flush=True)


def verify_assisted_case(case, bonus, capture_starts):
    env = UnifiedTransportEnv(verification=True, unified_milestones=True, verify_assisted=True)
    env.success_bonus = bonus
    seed = case['seed']
    updated = dict(case, proof=case['proof'].copy())
    try:
        env.reset(seed=seed, options={'case': case})
        reference, _, marks = physical_path(env)
        actions = reference.actions
        if case['kind'] == 'handoff':
            env.reset(seed=seed, options={'case': case, 'warm': True})
            result = PhysicalProbe(env).replay(actions[marks['pickup']:]).score()
            if not reference.score()['handoff'] or not (result['success'] and result['handoff']):
                raise UnverifiedCase(f'Strict handoff failed for seed {seed}')
            updated['proof']['strict_handoff'] = True
        if not capture_starts:
            return updated

        env.reset(seed=seed, options={'case': case})
        prefix = PhysicalProbe(env).replay(actions[:marks['prelift']])
        if env.qualified or not prefix.info['table_support'] or not np.any(env.grasp_seconds >= .1-1e-9):
            raise UnverifiedCase(f'No supported stable prelift grip for seed {seed}')
        updated['prelift'] = env.carry_snapshot()
        resume_at = {'prelift': marks['prelift']}
        prefix.replay(actions[marks['prelift']:marks['above_goal']])
        for index in range(marks['above_goal'], marks['before_release']):
            info = prefix.info
            position = info['payload_position']
            clearance = float(position[2]-info['vertical_half_extent']-.6)
            if (.02 <= clearance <= .05 and env.qualified and not info['table_support']
                    and np.any(env.grasp_seconds >= .1-1e-9)
                    and info['inside_goal']):
                updated['preplace'] = dict(env.carry_snapshot(), handoff=env.handoff_complete,
                                           carrier=marks['carry_arm'])
                resume_at['preplace'] = index
                break
            prefix.step(actions[index])
        else:
            raise UnverifiedCase(f'No gripped 2–5 cm lowering reset for seed {seed}')

        for mode, index in resume_at.items():
            env.reset(seed=seed, options={'case': dict(updated, assisted_reset=mode),
                                         'warm': mode == 'preplace'})
            score = PhysicalProbe(env).replay(actions[index:]).score()
            if not score['success'] or (case['kind'] == 'handoff' and not score['handoff']):
                raise UnverifiedCase(f'{mode} did not complete from restored physics for seed {seed}')
            updated['proof'][mode] = score
        updated['proof']['preplace']['clearance'] = clearance
        return updated
    finally:
        env.close()


def build_assisted_catalog(source, output, workers):
    if source.resolve() == output.resolve():
        raise ValueError('Write the assisted catalog to a separate path')
    catalog, digest = read_catalog(source)
    if not catalog.get('near_pickup') or catalog.get('assisted_start'):
        raise ValueError('Use an approved near-pickup catalog as the source')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [(split, index, pool.submit(verify_assisted_case, case, catalog['success_bonus'], split == 'train'))
                for split, cases in catalog['splits'].items() for index, case in enumerate(cases)
                if split == 'train' or case['kind'] == 'handoff']
        for split, index, job in jobs:
            catalog['splits'][split][index] = job.result()
    catalog['assisted_start'] = dict(source_sha256=digest, mix=ASSISTED_MIX)
    atomic_json(output, catalog)
    read_catalog(output)
    cases = catalog['splits']['train']
    clearance = [case['proof']['preplace']['clearance'] for case in cases]
    handoffs = sum(case['proof'].get('strict_handoff', False)
                   for cases_in_split in catalog['splits'].values() for case in cases_in_split)
    atomic_json(output.with_name(output.stem+'_report.json'), dict(
        status='approved', prelift=len(cases), preplace=len(cases), strict_handoffs=handoffs,
        clearance_cm=[100*min(clearance), 100*max(clearance)], mix=ASSISTED_MIX))
    print(f'{2*len(cases)} assisted starts and {handoffs} strict handoff layouts verified.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--trials-per-group', type=int, default=160)
    parser.add_argument('--probe', action='store_true', help='Verify one case per group without approving a training catalog')
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument('--near-from', type=Path, help='Verify near training states for an approved catalog')
    sources.add_argument('--assisted-from', type=Path, help='Verify assisted training states from a near catalog')
    args = parser.parse_args()
    if args.workers < 1 or args.trials_per_group < 1:
        parser.error('Worker and trial counts must be positive')
    if args.near_from or args.assisted_from:
        if args.probe:
            parser.error('--probe is a separate verification mode')
        if args.assisted_from:
            build_assisted_catalog(args.assisted_from, args.output, args.workers)
        else:
            build_near_catalog(args.near_from, args.output, args.workers)
        return 0
    counts = tuple(1 for _ in SCENARIOS) if args.probe else tuple(map(sum, zip(*SPLIT_COUNTS.values())))
    splits = {name: [] for name in SPLIT_COUNTS}
    physical, comparisons = {}, {}
    status_path = args.output.with_name(args.output.stem+'_report.json')
    cases_path = args.output.with_name(args.output.stem+'_verified_cases.json')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(verify_group, kind, side, count, args.trials_per_group)
                for kind, count in zip(SCENARIOS, counts) for side in range(2)]
        for job in as_completed(jobs):
            kind, side, cases, trials, failures = job.result()
            key = f'{kind}:{side}'
            physical[key] = dict(passed=len(cases), required=counts[SCENARIOS.index(kind)], failures=failures,
                                 examples=[case['proof'] for case in cases[:2]])
            comparisons[key] = trials
            if not args.probe:
                offset = 0
                for name, counts_for_split in SPLIT_COUNTS.items():
                    count = counts_for_split[SCENARIOS.index(kind)]
                    splits[name].extend(cases[offset:offset+count])
                    offset += count
                atomic_json(cases_path, dict(splits=splits, environment=catalog_environment()))
            atomic_json(status_path, dict(status='verifying', physical=physical))
            print(f'{key} {len(cases)}/{physical[key]["required"]}', flush=True)

    complete = all(record['passed'] == record['required'] for record in physical.values())
    bonus = select_success_bonus(comparisons) if complete else None
    approved = bool(bonus and not args.probe)
    status = 'approved' if approved else 'probe_passed' if bonus else 'blocked'
    report = dict(status=status, approved=approved, success_bonus=bonus, physical=physical,
                  comparisons=comparisons, environment=catalog_environment())
    atomic_json(status_path, report)
    if approved:
        for cases in splits.values():
            cases.sort(key=lambda case: case['seed'])
        atomic_json(args.output, dict(approved=True, success_bonus=bonus, splits=splits,
                                      environment=report['environment']))
        cases_path.unlink(missing_ok=True)
    return 0 if bonus else 1


if __name__ == '__main__':
    raise SystemExit(main())
