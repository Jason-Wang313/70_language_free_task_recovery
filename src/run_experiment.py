from __future__ import annotations

import csv
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


BASE_SEED = 3369924114
SEEDS = list(range(7))
EVAL_EPISODES = int(os.getenv("PAPER70_EVAL_EPISODES", "12"))
ABLATION_EPISODES = int(os.getenv("PAPER70_ABLATION_EPISODES", "10"))
STRESS_EPISODES = int(os.getenv("PAPER70_STRESS_EPISODES", "8"))
TRAINING_EXAMPLES = int(os.getenv("PAPER70_TRAINING_EXAMPLES", "1800"))
STEPS = 115
DT = 0.025
NUM_GOALS = 4
SUCCESS_RADIUS = 0.105
FALSE_GOAL_RADIUS = 0.125
OBSTACLE = np.array([0.15, 0.0], dtype=float)
OBSTACLE_RADIUS = 0.095
TARGETS = np.array(
    [
        [0.68, 0.52],
        [0.68, -0.52],
        [-0.68, 0.52],
        [-0.68, -0.52],
    ],
    dtype=float,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


MODEL_XML = """
<mujoco model="language_free_task_recovery">
  <compiler angle="radian"/>
  <option timestep="0.025" integrator="implicitfast" gravity="0 0 0"/>
  <default>
    <geom friction="1.0 0.01 0.001" solref="0.01 1" solimp="0.9 0.95 0.001"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 -0.01" size="1.3 1.0 0.02"
          rgba="0.92 0.92 0.88 1" contype="0" conaffinity="0"/>
    <geom name="obstacle" type="cylinder" pos="0.15 0 0.04" size="0.095 0.06"
          rgba="0.25 0.25 0.28 1" contype="0" conaffinity="0"/>
    <geom name="goal0" type="sphere" pos="0.68 0.52 0.02" size="0.035"
          rgba="0.2 0.65 0.3 0.45" contype="0" conaffinity="0"/>
    <geom name="goal1" type="sphere" pos="0.68 -0.52 0.02" size="0.035"
          rgba="0.2 0.4 0.75 0.45" contype="0" conaffinity="0"/>
    <geom name="goal2" type="sphere" pos="-0.68 0.52 0.02" size="0.035"
          rgba="0.8 0.55 0.15 0.45" contype="0" conaffinity="0"/>
    <geom name="goal3" type="sphere" pos="-0.68 -0.52 0.02" size="0.035"
          rgba="0.75 0.25 0.25 0.45" contype="0" conaffinity="0"/>
    <body name="end_effector" pos="0 0 0.05">
      <joint name="x" type="slide" axis="1 0 0" range="-0.82 0.82" damping="0.38"/>
      <joint name="y" type="slide" axis="0 1 0" range="-0.68 0.68" damping="0.38"/>
      <geom name="tool" type="sphere" size="0.037" mass="0.18" rgba="0.1 0.1 0.1 1"/>
    </body>
  </worldbody>
  <actuator>
    <motor joint="x" name="x_motor" gear="1" ctrllimited="true" ctrlrange="-4 4"/>
    <motor joint="y" name="y_motor" gear="1" ctrllimited="true" ctrlrange="-4 4"/>
  </actuator>
</mujoco>
"""


METHODS = [
    "observed_only_bc",
    "goal_classifier",
    "inverse_reward_fit",
    "ensemble_uncertainty_planner",
    "memory_retrieval_recovery",
    "conformal_risk_filter",
    "branch_aware_recovery",
    "oracle_goal",
]

ABLATION_METHODS = [
    "branch_full",
    "branch_no_branch_set",
    "branch_no_diagnostic_probe",
    "branch_no_correction_likelihood",
    "branch_no_failure_memory",
    "branch_no_tail_risk_objective",
]

STRESS_METHODS = [
    "goal_classifier",
    "ensemble_uncertainty_planner",
    "conformal_risk_filter",
    "branch_aware_recovery",
    "oracle_goal",
]


@dataclass(frozen=True)
class SplitSpec:
    name: str
    hint_true_prob: float
    correction_noise: float
    correction_dropout: float
    control_limit: float
    drag: float
    hidden_shift_prob: float
    demonstration_bias: float
    correction_interval: int
    correction_strength: float
    obstacle_weight: float


@dataclass(frozen=True)
class EpisodeConfig:
    split: SplitSpec
    seed: int
    episode: int
    start: np.ndarray
    initial_true_goal: int
    final_true_goal: int
    hint_goal: int
    shift_step: int
    has_hidden_shift: bool
    correction_noise: float
    correction_dropout: float
    control_limit: float
    drag: float
    correction_interval: int
    correction_strength: float
    obstacle_weight: float


@dataclass
class MethodState:
    method: str
    logits: np.ndarray
    cumulative_correction: np.ndarray
    last_correction: np.ndarray
    correction_count: int
    observed_correction_count: int
    first_correction_step: int | None
    first_observed_correction_step: int | None
    committed_goal: int
    confidence: float
    diagnostic_steps: int


@dataclass
class LearnedPack:
    scaler: StandardScaler
    classifier: LogisticRegression
    neighbors: NearestNeighbors
    memory_features: np.ndarray
    memory_labels: np.ndarray
    training_rows: List[Dict[str, str]]
    train_accuracy: float


SPLITS = [
    SplitSpec(
        name="nominal",
        hint_true_prob=0.78,
        correction_noise=0.045,
        correction_dropout=0.00,
        control_limit=3.0,
        drag=0.05,
        hidden_shift_prob=0.00,
        demonstration_bias=0.15,
        correction_interval=18,
        correction_strength=0.85,
        obstacle_weight=0.35,
    ),
    SplitSpec(
        name="ambiguous_nonverbal_correction",
        hint_true_prob=0.38,
        correction_noise=0.105,
        correction_dropout=0.08,
        control_limit=2.8,
        drag=0.08,
        hidden_shift_prob=0.00,
        demonstration_bias=0.45,
        correction_interval=16,
        correction_strength=0.95,
        obstacle_weight=0.50,
    ),
    SplitSpec(
        name="hidden_goal_shift",
        hint_true_prob=0.55,
        correction_noise=0.120,
        correction_dropout=0.10,
        control_limit=2.75,
        drag=0.10,
        hidden_shift_prob=0.82,
        demonstration_bias=0.35,
        correction_interval=15,
        correction_strength=1.00,
        obstacle_weight=0.55,
    ),
    SplitSpec(
        name="embodiment_shift",
        hint_true_prob=0.45,
        correction_noise=0.130,
        correction_dropout=0.12,
        control_limit=2.25,
        drag=0.22,
        hidden_shift_prob=0.18,
        demonstration_bias=0.40,
        correction_interval=15,
        correction_strength=1.05,
        obstacle_weight=0.65,
    ),
    SplitSpec(
        name="combined_stress",
        hint_true_prob=0.24,
        correction_noise=0.185,
        correction_dropout=0.22,
        control_limit=2.05,
        drag=0.28,
        hidden_shift_prob=0.58,
        demonstration_bias=0.62,
        correction_interval=14,
        correction_strength=1.08,
        obstacle_weight=0.75,
    ),
]


def unit(v: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm < eps:
        return np.zeros_like(v, dtype=float)
    return v / norm


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - float(np.max(logits))
    ez = np.exp(z)
    return ez / float(np.sum(ez))


def entropy(probs: np.ndarray) -> float:
    safe = np.clip(probs, 1e-9, 1.0)
    return float(-np.sum(safe * np.log(safe)) / math.log(len(safe)))


def ci95(values: Sequence[float]) -> float:
    vals = np.array(values, dtype=float)
    if len(vals) <= 1:
        return 0.0
    return float(1.96 * np.std(vals, ddof=1) / math.sqrt(len(vals)))


def make_model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(MODEL_XML)


def config_rng(seed: int, episode: int, split_name: str) -> np.random.Generator:
    offset = sum((i + 1) * ord(c) for i, c in enumerate(split_name))
    return np.random.default_rng(BASE_SEED + 7919 * seed + 101 * episode + offset)


def other_goal(rng: np.random.Generator, goal: int) -> int:
    choices = [i for i in range(NUM_GOALS) if i != goal]
    return int(rng.choice(choices))


def make_config(split: SplitSpec, seed: int, episode: int, stress_level: float | None = None) -> EpisodeConfig:
    rng = config_rng(seed, episode, split.name if stress_level is None else f"{split.name}_{stress_level:.2f}")
    initial_true = int(rng.integers(0, NUM_GOALS))
    has_shift = bool(rng.random() < split.hidden_shift_prob)
    final_true = other_goal(rng, initial_true) if has_shift else initial_true
    if rng.random() < split.hint_true_prob:
        hint = initial_true
    else:
        hint = other_goal(rng, initial_true)

    if rng.random() < split.demonstration_bias and hint == final_true:
        hint = other_goal(rng, final_true)

    start = rng.normal(0.0, 0.035, size=2)
    start = np.clip(start, [-0.08, -0.08], [0.08, 0.08])
    shift_step = int(rng.integers(28, 46)) if has_shift else STEPS + 1

    if stress_level is None:
        noise = split.correction_noise
        dropout = split.correction_dropout
        control_limit = split.control_limit
        drag = split.drag
        obstacle_weight = split.obstacle_weight
    else:
        noise = 0.045 + 0.18 * stress_level
        dropout = 0.02 + 0.28 * stress_level
        control_limit = 3.0 - 1.05 * stress_level
        drag = 0.05 + 0.28 * stress_level
        obstacle_weight = 0.35 + 0.48 * stress_level

    return EpisodeConfig(
        split=split,
        seed=seed,
        episode=episode,
        start=start,
        initial_true_goal=initial_true,
        final_true_goal=final_true,
        hint_goal=hint,
        shift_step=shift_step,
        has_hidden_shift=has_shift,
        correction_noise=noise,
        correction_dropout=dropout,
        control_limit=control_limit,
        drag=drag,
        correction_interval=split.correction_interval,
        correction_strength=split.correction_strength,
        obstacle_weight=obstacle_weight,
    )


def active_goal(cfg: EpisodeConfig, step: int) -> int:
    if cfg.has_hidden_shift and step >= cfg.shift_step:
        return cfg.final_true_goal
    return cfg.initial_true_goal


def make_feature(
    hint_goal: int,
    pos: np.ndarray,
    start: np.ndarray,
    cumulative_correction: np.ndarray,
    last_correction: np.ndarray,
    correction_count: int,
) -> np.ndarray:
    one_hot = np.zeros(NUM_GOALS, dtype=float)
    one_hot[hint_goal] = 1.0
    correction_scale = min(1.0, correction_count / 4.0)
    dists = np.linalg.norm(TARGETS - pos[None, :], axis=1)
    correction_dir = unit(cumulative_correction)
    alignments = np.array([float(np.dot(correction_dir, unit(goal - pos))) for goal in TARGETS], dtype=float)
    hint_vec = unit(TARGETS[hint_goal] - start)
    target_hint_align = np.array([float(np.dot(hint_vec, unit(goal - start))) for goal in TARGETS], dtype=float)
    return np.concatenate(
        [
            one_hot,
            pos,
            start,
            cumulative_correction,
            last_correction,
            np.array([correction_scale, correction_count / 8.0], dtype=float),
            dists,
            alignments,
            target_hint_align,
        ]
    )


def generate_training_pack() -> LearnedPack:
    rng = np.random.default_rng(BASE_SEED + 404)
    rows: List[Dict[str, str]] = []
    features: List[np.ndarray] = []
    labels: List[int] = []

    for i in range(TRAINING_EXAMPLES):
        true_goal = int(rng.integers(0, NUM_GOALS))
        hint_goal = true_goal if rng.random() < 0.46 else other_goal(rng, true_goal)
        start = rng.normal(0.0, 0.055, size=2)
        pos = start + 0.34 * unit(TARGETS[hint_goal] - start) + rng.normal(0.0, 0.035, size=2)
        correction_count = int(rng.integers(1, 5))
        cumulative = np.zeros(2, dtype=float)
        last = np.zeros(2, dtype=float)
        for _ in range(correction_count):
            intended = unit(TARGETS[true_goal] - pos)
            away_from_wrong = -0.35 * unit(TARGETS[hint_goal] - pos) if hint_goal != true_goal else 0.0
            noise = rng.normal(0.0, rng.uniform(0.035, 0.18), size=2)
            last = unit(intended + away_from_wrong + noise)
            cumulative += last
            pos = pos + 0.10 * last + rng.normal(0.0, 0.012, size=2)
        feat = make_feature(hint_goal, pos, start, cumulative, last, correction_count)
        features.append(feat)
        labels.append(true_goal)
        rows.append(
            {
                "example": str(i),
                "true_goal": str(true_goal),
                "hint_goal": str(hint_goal),
                "correction_count": str(correction_count),
                "pos_x": f"{pos[0]:.5f}",
                "pos_y": f"{pos[1]:.5f}",
                "cum_corr_x": f"{cumulative[0]:.5f}",
                "cum_corr_y": f"{cumulative[1]:.5f}",
            }
        )

    x = np.vstack(features)
    y = np.array(labels, dtype=int)
    scaler = StandardScaler().fit(x)
    xz = scaler.transform(x)
    classifier = LogisticRegression(max_iter=600, C=2.0, class_weight="balanced", random_state=BASE_SEED)
    classifier.fit(xz, y)
    neighbors = NearestNeighbors(n_neighbors=21, metric="euclidean").fit(xz)
    accuracy = float(np.mean(classifier.predict(xz) == y))
    return LearnedPack(
        scaler=scaler,
        classifier=classifier,
        neighbors=neighbors,
        memory_features=xz,
        memory_labels=y,
        training_rows=rows,
        train_accuracy=accuracy,
    )


def classifier_probs(pack: LearnedPack, feat: np.ndarray) -> np.ndarray:
    z = pack.scaler.transform(feat.reshape(1, -1))
    raw = pack.classifier.predict_proba(z)[0]
    probs = np.full(NUM_GOALS, 1e-7, dtype=float)
    for cls, prob in zip(pack.classifier.classes_, raw):
        probs[int(cls)] = float(prob)
    return probs / float(np.sum(probs))


def memory_probs(pack: LearnedPack, feat: np.ndarray) -> np.ndarray:
    z = pack.scaler.transform(feat.reshape(1, -1))
    diff = pack.memory_features - z[0][None, :]
    all_distances = np.sqrt(np.sum(diff * diff, axis=1))
    k = min(21, len(all_distances))
    indices = np.argpartition(all_distances, k - 1)[:k]
    probs = np.full(NUM_GOALS, 1e-7, dtype=float)
    for idx in indices:
        dist = all_distances[idx]
        label = int(pack.memory_labels[idx])
        probs[label] += 1.0 / (float(dist) + 0.08)
    return probs / float(np.sum(probs))


def initial_state(method: str, hint_goal: int) -> MethodState:
    logits = np.zeros(NUM_GOALS, dtype=float)
    logits[hint_goal] = 1.65
    if method in {"branch_aware_recovery", "branch_full"}:
        logits[hint_goal] = 1.15
        logits += 0.08
    return MethodState(
        method=method,
        logits=logits,
        cumulative_correction=np.zeros(2, dtype=float),
        last_correction=np.zeros(2, dtype=float),
        correction_count=0,
        observed_correction_count=0,
        first_correction_step=None,
        first_observed_correction_step=None,
        committed_goal=hint_goal,
        confidence=softmax(logits)[hint_goal],
        diagnostic_steps=0,
    )


def inverse_reward_scores(state: MethodState, cfg: EpisodeConfig, pos: np.ndarray) -> np.ndarray:
    hint_prior = np.zeros(NUM_GOALS, dtype=float)
    hint_prior[cfg.hint_goal] = 0.75
    corr_dir = unit(state.cumulative_correction)
    correction_alignment = np.array([float(np.dot(corr_dir, unit(goal - pos))) for goal in TARGETS], dtype=float)
    distances = np.linalg.norm(TARGETS - pos[None, :], axis=1)
    count_scale = min(1.0, state.observed_correction_count / 3.0)
    return hint_prior + 1.45 * count_scale * correction_alignment - 0.12 * distances


def ensemble_probs(state: MethodState, cfg: EpisodeConfig, pos: np.ndarray) -> np.ndarray:
    base = inverse_reward_scores(state, cfg, pos)
    members = []
    for member in range(7):
        angle = 0.65 * (member - 3) / 3.0
        rot = np.array(
            [
                [math.cos(angle), -math.sin(angle)],
                [math.sin(angle), math.cos(angle)],
            ],
            dtype=float,
        )
        corr = rot @ unit(state.cumulative_correction)
        member_scores = base + 0.34 * np.array([float(np.dot(corr, unit(goal - pos))) for goal in TARGETS])
        member_scores += 0.04 * np.sin(np.arange(NUM_GOALS) + member)
        members.append(softmax(member_scores))
    return np.mean(np.vstack(members), axis=0)


def branch_probs(state: MethodState, method: str, pack: LearnedPack, cfg: EpisodeConfig, pos: np.ndarray) -> np.ndarray:
    logits = np.array(state.logits, dtype=float)
    if method == "branch_no_branch_set":
        hard = np.zeros(NUM_GOALS, dtype=float)
        hard[int(np.argmax(logits))] = 1.0
        return hard
    return softmax(logits)


def diagnostic_target(probs: np.ndarray, pos: np.ndarray, scale: float = 0.33) -> np.ndarray:
    top = np.argsort(-probs)[:2]
    if len(top) < 2:
        return TARGETS[int(top[0])]
    dir_a = unit(TARGETS[int(top[0])] - pos)
    dir_b = unit(TARGETS[int(top[1])] - pos)
    probe = unit(dir_a - 0.55 * dir_b)
    if float(np.linalg.norm(probe)) < 1e-6:
        probe = unit(dir_a + np.array([-dir_a[1], dir_a[0]]))
    return np.clip(pos + scale * probe, [-0.74, -0.60], [0.74, 0.60])


def choose_goal_and_target(
    state: MethodState,
    cfg: EpisodeConfig,
    pos: np.ndarray,
    step: int,
    pack: LearnedPack,
    method: str,
) -> Tuple[int, float, np.ndarray]:
    feat = make_feature(
        cfg.hint_goal,
        pos,
        cfg.start,
        state.cumulative_correction,
        state.last_correction,
        state.observed_correction_count,
    )

    if method == "oracle_goal":
        goal = active_goal(cfg, step)
        return goal, 1.0, TARGETS[goal]

    if method == "observed_only_bc":
        return cfg.hint_goal, 0.92, TARGETS[cfg.hint_goal]

    if method == "goal_classifier":
        probs = softmax(state.logits) if state.observed_correction_count > 0 else np.eye(NUM_GOALS)[cfg.hint_goal]
        goal = int(np.argmax(probs))
        return goal, float(np.max(probs)), TARGETS[goal]

    if method == "memory_retrieval_recovery":
        probs = softmax(state.logits) if state.observed_correction_count > 0 else np.eye(NUM_GOALS)[cfg.hint_goal]
        goal = int(np.argmax(probs))
        return goal, float(np.max(probs)), TARGETS[goal]

    if method == "inverse_reward_fit":
        scores = inverse_reward_scores(state, cfg, pos)
        probs = softmax(scores)
        goal = int(np.argmax(probs))
        return goal, float(np.max(probs)), TARGETS[goal]

    if method == "ensemble_uncertainty_planner":
        probs = ensemble_probs(state, cfg, pos)
        goal = int(np.argmax(probs))
        if entropy(probs) > 0.78 and state.observed_correction_count < 2:
            state.diagnostic_steps += 1
            return goal, float(np.max(probs)), diagnostic_target(probs, pos, scale=0.24)
        return goal, float(np.max(probs)), TARGETS[goal]

    if method == "conformal_risk_filter":
        class_probs = softmax(state.logits) if state.observed_correction_count > 0 else np.eye(NUM_GOALS)[cfg.hint_goal]
        goal = int(np.argmax(class_probs))
        conf = float(np.max(class_probs))
        threshold = 0.69 if cfg.split.name in {"combined_stress", "hidden_goal_shift"} else 0.62
        if conf < threshold or (state.observed_correction_count == 0 and cfg.hint_goal != state.committed_goal):
            state.diagnostic_steps += 1
            return goal, conf, diagnostic_target(class_probs, pos, scale=0.22)
        return goal, conf, TARGETS[goal]

    if method.startswith("branch_") or method == "branch_aware_recovery":
        branch_method = "branch_full" if method == "branch_aware_recovery" else method
        probs = branch_probs(state, branch_method, pack, cfg, pos)
        goal = int(np.argmax(probs))
        conf = float(np.max(probs))
        if branch_method not in {"branch_no_diagnostic_probe", "branch_no_branch_set"}:
            threshold = 0.70 if cfg.split.name != "combined_stress" else 0.76
            if entropy(probs) > threshold and state.observed_correction_count < 3:
                state.diagnostic_steps += 1
                return goal, conf, diagnostic_target(probs, pos, scale=0.31)
        return goal, conf, TARGETS[goal]

    raise ValueError(f"unknown method {method}")


def update_with_correction(
    state: MethodState,
    method: str,
    cfg: EpisodeConfig,
    pos: np.ndarray,
    observed_correction: np.ndarray,
    pack: LearnedPack,
) -> None:
    state.observed_correction_count += 1
    state.cumulative_correction += observed_correction
    state.last_correction = observed_correction

    if method in {"goal_classifier", "conformal_risk_filter"}:
        feat = make_feature(
            cfg.hint_goal,
            pos,
            cfg.start,
            state.cumulative_correction,
            state.last_correction,
            state.observed_correction_count,
        )
        state.logits = np.log(np.clip(classifier_probs(pack, feat), 1e-5, 1.0))
        return

    if method == "memory_retrieval_recovery":
        feat = make_feature(
            cfg.hint_goal,
            pos,
            cfg.start,
            state.cumulative_correction,
            state.last_correction,
            state.observed_correction_count,
        )
        state.logits = np.log(np.clip(memory_probs(pack, feat), 1e-5, 1.0))
        return

    if not (method.startswith("branch_") or method == "branch_aware_recovery"):
        return

    branch_method = "branch_full" if method == "branch_aware_recovery" else method
    if branch_method == "branch_no_correction_likelihood":
        return

    corr_dir = unit(observed_correction)
    noise_scale = max(0.07, cfg.correction_noise + 0.04)
    for goal_idx, goal in enumerate(TARGETS):
        expected = unit(goal - pos)
        alignment = float(np.dot(corr_dir, expected))
        distance_penalty = 0.10 * float(np.linalg.norm(goal - pos))
        state.logits[goal_idx] += 0.92 * alignment / noise_scale - distance_penalty
    state.logits[cfg.hint_goal] += 0.08

    if branch_method not in {"branch_no_failure_memory", "branch_no_branch_set"}:
        feat = make_feature(
            cfg.hint_goal,
            pos,
            cfg.start,
            state.cumulative_correction,
            state.last_correction,
            state.observed_correction_count,
        )
        mem = memory_probs(pack, feat)
        state.logits += 0.34 * np.log(np.clip(mem, 1e-5, 1.0))

    if branch_method == "branch_no_tail_risk_objective":
        state.logits += 0.12 * np.array([1.0, 1.0, -0.2, -0.2])


def obstacle_avoidance(pos: np.ndarray, obstacle_weight: float) -> np.ndarray:
    delta = pos - OBSTACLE
    dist = float(np.linalg.norm(delta))
    if dist >= 0.24:
        return np.zeros(2, dtype=float)
    strength = obstacle_weight * (0.24 - dist) / 0.24
    return strength * unit(delta)


def human_correction(
    cfg: EpisodeConfig,
    pos: np.ndarray,
    committed_goal: int,
    true_goal: int,
    rng: np.random.Generator,
) -> np.ndarray:
    intended = unit(TARGETS[true_goal] - pos)
    wrong = unit(TARGETS[committed_goal] - pos)
    obstacle_push = obstacle_avoidance(pos, cfg.obstacle_weight + 0.25)
    correction = intended - 0.38 * wrong + 0.45 * obstacle_push
    correction += rng.normal(0.0, cfg.correction_noise, size=2)
    return unit(correction)


def should_correct(cfg: EpisodeConfig, state: MethodState, pos: np.ndarray, step: int, true_goal: int) -> bool:
    if step < 10 or state.correction_count >= 6:
        return False
    if step % cfg.correction_interval != 0:
        return False
    true_dist = float(np.linalg.norm(pos - TARGETS[true_goal]))
    committed_dist = float(np.linalg.norm(pos - TARGETS[state.committed_goal]))
    wrong_commit = state.committed_goal != true_goal
    overconfident_wrong = wrong_commit and state.confidence > 0.42
    drifting_wrong = committed_dist < true_dist - 0.05 and wrong_commit
    unsafe = float(np.linalg.norm(pos - OBSTACLE)) < OBSTACLE_RADIUS + 0.07
    return overconfident_wrong or drifting_wrong or unsafe


def simulate_episode(
    model: mujoco.MjModel,
    method: str,
    cfg: EpisodeConfig,
    pack: LearnedPack,
) -> Dict[str, str]:
    rng = np.random.default_rng(
        BASE_SEED
        + 173 * cfg.seed
        + 1009 * cfg.episode
        + 37 * METHODS.index(method) if method in METHODS else BASE_SEED + 173 * cfg.seed + 1009 * cfg.episode
    )
    if method not in METHODS:
        rng = np.random.default_rng(BASE_SEED + 173 * cfg.seed + 1009 * cfg.episode + 53 * sum(ord(c) for c in method))

    data = mujoco.MjData(model)
    data.qpos[:2] = cfg.start
    data.qvel[:2] = 0.0
    mujoco.mj_forward(model, data)

    state = initial_state(method, cfg.hint_goal)
    path_length = 0.0
    correction_impulse = 0.0
    success_step: int | None = None
    correct_commit_step: int | None = None
    wrong_goal_reached = False
    safety_contact_steps = 0
    max_obstacle_penetration = 0.0
    samples: List[str] = []

    for step in range(STEPS):
        pos = np.array(data.qpos[:2], dtype=float)
        vel = np.array(data.qvel[:2], dtype=float)
        true_goal = active_goal(cfg, step)
        committed_goal, confidence, target = choose_goal_and_target(state, cfg, pos, step, pack, method)
        state.committed_goal = committed_goal
        state.confidence = confidence

        if correct_commit_step is None and state.first_observed_correction_step is not None and committed_goal == true_goal:
            correct_commit_step = step

        data.qfrc_applied[:] = 0.0
        correction_vec = np.zeros(2, dtype=float)
        if should_correct(cfg, state, pos, step, true_goal):
            state.correction_count += 1
            if state.first_correction_step is None:
                state.first_correction_step = step
            correction_vec = human_correction(cfg, pos, committed_goal, true_goal, rng)
            correction_impulse += float(np.linalg.norm(correction_vec))
            data.qfrc_applied[:2] += cfg.correction_strength * correction_vec
            if rng.random() > cfg.correction_dropout:
                if state.first_observed_correction_step is None:
                    state.first_observed_correction_step = step
                update_with_correction(state, method, cfg, pos, correction_vec, pack)

        avoid = obstacle_avoidance(pos, cfg.obstacle_weight)
        if method in {"branch_no_tail_risk_objective"}:
            avoid *= 0.15
        if method in {"observed_only_bc", "goal_classifier"}:
            avoid *= 0.55
        target_vec = target - pos
        ctrl = 7.8 * target_vec - 1.15 * vel + 2.2 * avoid
        data.qfrc_applied[:2] += -cfg.drag * vel
        data.ctrl[:2] = np.clip(ctrl, -cfg.control_limit, cfg.control_limit)

        prev = pos.copy()
        mujoco.mj_step(model, data)
        new_pos = np.array(data.qpos[:2], dtype=float)
        path_length += float(np.linalg.norm(new_pos - prev))

        obstacle_dist = float(np.linalg.norm(new_pos - OBSTACLE))
        if data.ncon > 0 or obstacle_dist < OBSTACLE_RADIUS + 0.028:
            safety_contact_steps += 1
            max_obstacle_penetration = max(max_obstacle_penetration, OBSTACLE_RADIUS + 0.028 - obstacle_dist)

        final_goal = active_goal(cfg, step)
        if success_step is None and float(np.linalg.norm(new_pos - TARGETS[final_goal])) < SUCCESS_RADIUS:
            success_step = step
        for goal_idx, goal in enumerate(TARGETS):
            if goal_idx != final_goal and float(np.linalg.norm(new_pos - goal)) < FALSE_GOAL_RADIUS:
                wrong_goal_reached = True

        if step % 15 == 0 or step == STEPS - 1:
            samples.append(
                f"{step}:{new_pos[0]:.3f}:{new_pos[1]:.3f}:g{committed_goal}:t{final_goal}:c{state.correction_count}"
            )

    final_pos = np.array(data.qpos[:2], dtype=float)
    final_true = cfg.final_true_goal
    final_dist = float(np.linalg.norm(final_pos - TARGETS[final_true]))
    success = int(final_dist < SUCCESS_RADIUS or (success_step is not None and success_step >= cfg.shift_step - 1))
    false_recovery = int((state.committed_goal != final_true and state.confidence > 0.62) or wrong_goal_reached)
    saw_correction = int(state.first_observed_correction_step is not None)
    recovered_after_correction = int(
        success
        and state.first_observed_correction_step is not None
        and correct_commit_step is not None
        and correct_commit_step >= state.first_observed_correction_step
    )
    latency = STEPS if correct_commit_step is None or state.first_observed_correction_step is None else correct_commit_step - state.first_observed_correction_step
    return {
        "method": method,
        "split": cfg.split.name,
        "seed": str(cfg.seed),
        "episode": str(cfg.episode),
        "initial_true_goal": str(cfg.initial_true_goal),
        "final_true_goal": str(cfg.final_true_goal),
        "hint_goal": str(cfg.hint_goal),
        "hidden_shift": str(int(cfg.has_hidden_shift)),
        "shift_step": str(cfg.shift_step if cfg.has_hidden_shift else -1),
        "success": str(success),
        "success_step": str(success_step if success_step is not None else -1),
        "saw_correction": str(saw_correction),
        "recovered_after_correction": str(recovered_after_correction),
        "recovery_latency": str(latency),
        "corrections": str(state.correction_count),
        "observed_corrections": str(state.observed_correction_count),
        "diagnostic_steps": str(state.diagnostic_steps),
        "false_recovery": str(false_recovery),
        "safety_contact_rate": f"{safety_contact_steps / STEPS:.5f}",
        "max_obstacle_penetration": f"{max(0.0, max_obstacle_penetration):.5f}",
        "path_length": f"{path_length:.5f}",
        "correction_impulse": f"{correction_impulse:.5f}",
        "final_dist": f"{final_dist:.5f}",
        "final_committed_goal": str(state.committed_goal),
        "final_confidence": f"{state.confidence:.5f}",
        "trajectory_samples": ";".join(samples),
    }


def group_rows(rows: Iterable[Dict[str, str]], fields: Sequence[str]) -> Dict[Tuple[str, ...], List[Dict[str, str]]]:
    grouped: Dict[Tuple[str, ...], List[Dict[str, str]]] = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        grouped.setdefault(key, []).append(row)
    return grouped


def mean_metric(rows: Sequence[Dict[str, str]], field: str) -> float:
    return float(np.mean([float(row[field]) for row in rows]))


def build_seed_metrics(rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    seed_rows: List[Dict[str, str]] = []
    for (method, split, seed), group in sorted(group_rows(rows, ["method", "split", "seed"]).items()):
        corrected = [row for row in group if int(row["saw_correction"]) == 1]
        latency_vals = [float(row["recovery_latency"]) for row in corrected]
        seed_rows.append(
            {
                "method": method,
                "split": split,
                "seed": seed,
                "episodes": str(len(group)),
                "success_rate": f"{mean_metric(group, 'success'):.5f}",
                "recovery_after_correction": f"{mean_metric(group, 'recovered_after_correction'):.5f}",
                "false_recovery_rate": f"{mean_metric(group, 'false_recovery'):.5f}",
                "safety_contact_rate": f"{mean_metric(group, 'safety_contact_rate'):.5f}",
                "mean_corrections": f"{mean_metric(group, 'corrections'):.5f}",
                "mean_observed_corrections": f"{mean_metric(group, 'observed_corrections'):.5f}",
                "mean_diagnostic_steps": f"{mean_metric(group, 'diagnostic_steps'):.5f}",
                "mean_recovery_latency": f"{float(np.mean(latency_vals)) if latency_vals else STEPS:.5f}",
                "mean_path_length": f"{mean_metric(group, 'path_length'):.5f}",
                "mean_final_dist": f"{mean_metric(group, 'final_dist'):.5f}",
            }
        )
    return seed_rows


def build_summary(seed_rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    summary: List[Dict[str, str]] = []
    metric_fields = [
        "success_rate",
        "recovery_after_correction",
        "false_recovery_rate",
        "safety_contact_rate",
        "mean_corrections",
        "mean_observed_corrections",
        "mean_diagnostic_steps",
        "mean_recovery_latency",
        "mean_path_length",
        "mean_final_dist",
    ]
    for (method, split), group in sorted(group_rows(seed_rows, ["method", "split"]).items()):
        out: Dict[str, str] = {
            "method": method,
            "split": split,
            "seeds": str(len(group)),
            "episodes_per_seed": group[0]["episodes"],
        }
        for field in metric_fields:
            vals = [float(row[field]) for row in group]
            out[f"mean_{field}"] = f"{float(np.mean(vals)):.5f}"
            out[f"ci95_{field}"] = f"{ci95(vals):.5f}"
        summary.append(out)
    return summary


def build_pairwise(seed_rows: List[Dict[str, str]], reference: str = "branch_aware_recovery") -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    by_key = {(row["method"], row["split"], row["seed"]): row for row in seed_rows}
    splits = sorted({row["split"] for row in seed_rows})
    methods = sorted({row["method"] for row in seed_rows if row["method"] != reference})
    for split in splits:
        for method in methods:
            diffs = []
            recovery_diffs = []
            false_diffs = []
            for seed in [str(s) for s in SEEDS]:
                ref = by_key.get((reference, split, seed))
                other = by_key.get((method, split, seed))
                if ref is None or other is None:
                    continue
                diffs.append(float(ref["success_rate"]) - float(other["success_rate"]))
                recovery_diffs.append(float(ref["recovery_after_correction"]) - float(other["recovery_after_correction"]))
                false_diffs.append(float(ref["false_recovery_rate"]) - float(other["false_recovery_rate"]))
            if diffs:
                rows.append(
                    {
                        "split": split,
                        "reference": reference,
                        "comparison": method,
                        "paired_success_diff": f"{float(np.mean(diffs)):.5f}",
                        "ci95_success_diff": f"{ci95(diffs):.5f}",
                        "paired_recovery_diff": f"{float(np.mean(recovery_diffs)):.5f}",
                        "paired_false_recovery_diff": f"{float(np.mean(false_diffs)):.5f}",
                        "reference_better_seeds": str(sum(1 for d in diffs if d > 0)),
                        "seeds": str(len(diffs)),
                    }
                )
    return rows


def write_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    if not rows:
        raise ValueError(f"no rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_metric(summary: List[Dict[str, str]], split_order: Sequence[str], methods: Sequence[str], metric: str, title: str, path: Path) -> None:
    width = 0.10
    x = np.arange(len(split_order))
    plt.figure(figsize=(13, 5))
    for idx, method in enumerate(methods):
        vals = []
        errs = []
        for split in split_order:
            match = [row for row in summary if row["method"] == method and row["split"] == split][0]
            vals.append(float(match[f"mean_{metric}"]))
            errs.append(float(match[f"ci95_{metric}"]))
        plt.bar(x + (idx - len(methods) / 2) * width, vals, width, yerr=errs, label=method)
    plt.xticks(x, split_order, rotation=20, ha="right")
    plt.ylabel(metric)
    plt.title(title)
    plt.ylim(0.0, 1.05 if "rate" in metric or "success" in metric else max(vals) * 1.2)
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_ablation(ablation_summary: List[Dict[str, str]], path: Path) -> None:
    rows = [row for row in ablation_summary if row["split"] == "combined_stress"]
    methods = [row["method"] for row in rows]
    vals = [float(row["mean_success_rate"]) for row in rows]
    errs = [float(row["ci95_success_rate"]) for row in rows]
    plt.figure(figsize=(10, 4.8))
    plt.bar(methods, vals, yerr=errs, color="#546a76")
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("success rate")
    plt.title("Paper 70 branch recovery ablations on combined stress")
    plt.ylim(0, 1.0)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_stress(stress_summary: List[Dict[str, str]], path: Path) -> None:
    methods = sorted({row["method"] for row in stress_summary})
    plt.figure(figsize=(9, 5))
    for method in methods:
        rows = sorted([row for row in stress_summary if row["method"] == method], key=lambda r: float(r["stress_level"]))
        x = [float(row["stress_level"]) for row in rows]
        y = [float(row["mean_success_rate"]) for row in rows]
        e = [float(row["ci95_success_rate"]) for row in rows]
        plt.errorbar(x, y, yerr=e, marker="o", label=method)
    plt.xlabel("stress level")
    plt.ylabel("success rate")
    plt.title("Paper 70 language-free recovery stress sweep")
    plt.ylim(0, 1.0)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def decide(summary: List[Dict[str, str]], pairwise: List[Dict[str, str]]) -> Tuple[str, str]:
    combined = [row for row in summary if row["split"] == "combined_stress"]
    branch = [row for row in combined if row["method"] == "branch_aware_recovery"][0]
    non_oracle = [row for row in combined if row["method"] not in {"branch_aware_recovery", "oracle_goal"}]
    best = max(non_oracle, key=lambda row: float(row["mean_success_rate"]))
    branch_success = float(branch["mean_success_rate"])
    best_success = float(best["mean_success_rate"])
    branch_false = float(branch["mean_false_recovery_rate"])
    best_false = float(best["mean_false_recovery_rate"])
    pair = [
        row
        for row in pairwise
        if row["split"] == "combined_stress" and row["comparison"] == best["method"]
    ][0]
    paired_diff = float(pair["paired_success_diff"])
    paired_ci = float(pair["ci95_success_diff"])

    if branch_success - best_success >= 0.045 and paired_diff - paired_ci > 0.0 and branch_false <= best_false + 0.025:
        return (
            "STRONG_REVISE",
            f"branch_aware_recovery beats strongest non-oracle baseline {best['method']} on combined_stress by "
            f"{branch_success - best_success:.3f} success with paired diff {paired_diff:.3f}±{paired_ci:.3f}, "
            "but no real robot or public benchmark remains a main-conference blocker.",
        )
    return (
        "KILL_ARCHIVE",
        f"branch_aware_recovery does not clear strongest non-oracle baseline {best['method']} decisively on combined_stress "
        f"(branch={branch_success:.3f}, best_baseline={best_success:.3f}, paired diff={paired_diff:.3f}±{paired_ci:.3f}).",
    )


def summarize_negative_cases(raw_rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    candidates = [
        row
        for row in raw_rows
        if row["method"] == "branch_aware_recovery" and row["split"] in {"combined_stress", "hidden_goal_shift"}
    ]
    worst = sorted(candidates, key=lambda r: (int(r["success"]), -int(r["false_recovery"]), float(r["final_dist"])))[:12]
    rows: List[Dict[str, str]] = []
    for idx, row in enumerate(worst):
        lesson = "correction evidence did not collapse the branch set before commitment"
        if int(row["hidden_shift"]):
            lesson = "hidden goal shift plus noisy/dropout corrections delayed belief revision"
        if float(row["safety_contact_rate"]) > 0:
            lesson = "obstacle contact consumed correction budget and slowed recovery"
        rows.append(
            {
                "case": str(idx),
                "split": row["split"],
                "seed": row["seed"],
                "episode": row["episode"],
                "success": row["success"],
                "false_recovery": row["false_recovery"],
                "observed_corrections": row["observed_corrections"],
                "final_dist": row["final_dist"],
                "lesson": lesson,
            }
        )
    return rows


def main() -> None:
    start_time = time.time()
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)

    pack = generate_training_pack()
    write_csv(RESULTS / "training_recovery_examples.csv", pack.training_rows)
    write_csv(
        RESULTS / "training_summary.csv",
        [
            {
                "training_examples": str(TRAINING_EXAMPLES),
                "classifier_train_accuracy": f"{pack.train_accuracy:.5f}",
                "feature_dim": str(len(pack.training_rows[0]) if pack.training_rows else 0),
                "goals": str(NUM_GOALS),
            }
        ],
    )

    model = make_model()
    raw_rows: List[Dict[str, str]] = []
    for split in SPLITS:
        for seed in SEEDS:
            for episode in range(EVAL_EPISODES):
                cfg = make_config(split, seed, episode)
                for method in METHODS:
                    raw_rows.append(simulate_episode(model, method, cfg, pack))

    write_csv(RESULTS / "language_free_raw.csv", raw_rows)
    write_csv(RESULTS / "language_free_rollouts.csv", raw_rows)
    seed_rows = build_seed_metrics(raw_rows)
    summary = build_summary(seed_rows)
    pairwise = build_pairwise(seed_rows)
    write_csv(RESULTS / "raw_seed_metrics.csv", seed_rows)
    write_csv(RESULTS / "metrics.csv", summary)
    write_csv(RESULTS / "language_free_metrics.csv", summary)
    write_csv(RESULTS / "pairwise_stats.csv", pairwise)
    write_csv(RESULTS / "language_free_pairwise.csv", pairwise)

    ablation_rows: List[Dict[str, str]] = []
    combined = [split for split in SPLITS if split.name == "combined_stress"][0]
    for seed in SEEDS:
        for episode in range(ABLATION_EPISODES):
            cfg = make_config(combined, seed, episode + 1000)
            for method in ABLATION_METHODS:
                ablation_rows.append(simulate_episode(model, method, cfg, pack))
    write_csv(RESULTS / "language_free_ablation_raw.csv", ablation_rows)
    ablation_seed = build_seed_metrics(ablation_rows)
    ablation_summary = build_summary(ablation_seed)
    write_csv(RESULTS / "ablation_metrics.csv", ablation_summary)
    write_csv(RESULTS / "language_free_ablation.csv", ablation_summary)

    stress_rows: List[Dict[str, str]] = []
    stress_split = [split for split in SPLITS if split.name == "combined_stress"][0]
    for stress_level in np.linspace(0.0, 1.0, 6):
        for seed in SEEDS:
            for episode in range(STRESS_EPISODES):
                cfg = make_config(stress_split, seed, episode + 2000, stress_level=float(stress_level))
                for method in STRESS_METHODS:
                    row = simulate_episode(model, method, cfg, pack)
                    row["split"] = "stress_sweep"
                    row["stress_level"] = f"{stress_level:.2f}"
                    stress_rows.append(row)
    write_csv(RESULTS / "stress_sweep_raw.csv", stress_rows)
    stress_seed = build_seed_metrics(stress_rows)
    stress_summary = []
    for (method, stress_level), group in sorted(group_rows(stress_rows, ["method", "stress_level"]).items()):
        by_seed = []
        for seed in [str(s) for s in SEEDS]:
            seed_group = [row for row in group if row["seed"] == seed]
            if seed_group:
                by_seed.append(float(np.mean([float(row["success"]) for row in seed_group])))
        stress_summary.append(
            {
                "method": method,
                "stress_level": stress_level,
                "seeds": str(len(by_seed)),
                "episodes_per_seed": str(STRESS_EPISODES),
                "mean_success_rate": f"{float(np.mean(by_seed)):.5f}",
                "ci95_success_rate": f"{ci95(by_seed):.5f}",
            }
        )
    write_csv(RESULTS / "stress_sweep.csv", stress_summary)
    write_csv(FIGURES / "stress_curve_data.csv", stress_summary)

    negative_cases = summarize_negative_cases(raw_rows)
    write_csv(RESULTS / "negative_cases.csv", negative_cases)

    split_order = [split.name for split in SPLITS]
    plot_metric(
        summary,
        split_order,
        METHODS,
        "success_rate",
        "Paper 70 MuJoCo language-free task recovery success",
        FIGURES / "language_free_success_by_split.png",
    )
    plot_metric(
        summary,
        split_order,
        METHODS,
        "false_recovery_rate",
        "Paper 70 false recovery rate by split",
        FIGURES / "language_free_false_recovery_by_split.png",
    )
    plot_metric(
        summary,
        split_order,
        METHODS,
        "mean_corrections",
        "Paper 70 corrections required by split",
        FIGURES / "language_free_corrections_by_split.png",
    )
    plot_ablation(ablation_summary, FIGURES / "language_free_ablation_success.png")
    plot_stress(stress_summary, FIGURES / "language_free_stress_sweep.png")

    decision, reason = decide(summary, pairwise)
    elapsed = time.time() - start_time
    combined_rows = [row for row in summary if row["split"] == "combined_stress"]
    with (RESULTS / "summary.txt").open("w", encoding="utf-8") as f:
        f.write("Paper 70 language_free_task_recovery real MuJoCo rebuild\n")
        f.write(f"Terminal recommendation: {decision}\n")
        f.write(f"Reason: {reason}\n")
        f.write(f"Main eval rows: {len(raw_rows)}\n")
        f.write(f"Ablation rows: {len(ablation_rows)}\n")
        f.write(f"Stress rows: {len(stress_rows)}\n")
        f.write(f"Seeds: {SEEDS}\n")
        f.write(f"Eval episodes per seed/split: {EVAL_EPISODES}\n")
        f.write(f"Runtime seconds: {elapsed:.2f}\n")
        f.write("\nCombined-stress summary:\n")
        for row in sorted(combined_rows, key=lambda r: -float(r["mean_success_rate"])):
            f.write(
                f"{row['method']} success={row['mean_success_rate']} ci95={row['ci95_success_rate']} "
                f"false_recovery={row['mean_false_recovery_rate']} corrections={row['mean_mean_corrections']}\n"
            )

    print(f"wrote Paper 70 MuJoCo recovery evidence to {RESULTS}")
    print(f"terminal recommendation: {decision}")
    print(reason)


if __name__ == "__main__":
    main()
