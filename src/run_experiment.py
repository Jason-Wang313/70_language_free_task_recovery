from __future__ import annotations

import argparse
import csv
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


BASE_SEED = 3369924114
STEPS = 72
DT = 0.025
NUM_GOALS = 4
SUCCESS_RADIUS = 0.112
FALSE_GOAL_RADIUS = 0.130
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


MODEL_XML = """
<mujoco model="language_free_task_recovery_v5">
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
    "logistic_goal_classifier",
    "ridge_goal_classifier",
    "random_forest_goal_classifier",
    "hgb_goal_classifier",
    "inverse_reward_fit",
    "knn_memory_retrieval",
    "ensemble_uncertainty_planner",
    "conformal_risk_filter",
    "hmm_sequence_filter",
    "particle_belief_planner",
    "mpc_inferred_goal",
    "correction_bayes_filter",
    "branch_aware_recovery_v4",
    "branch_aware_recovery_v5",
    "oracle_goal",
]

ABLATION_METHODS = [
    "branch_full_v5",
    "branch_no_branch_set",
    "branch_no_diagnostic_probe",
    "branch_no_correction_likelihood",
    "branch_no_failure_memory",
    "branch_no_tail_risk_objective",
    "branch_no_obstacle_disambiguation",
    "branch_no_late_correction_guard",
    "branch_no_entropy_commit_penalty",
    "branch_no_conformal_budget",
    "branch_v4_replay",
    "classifier_only_branch",
]

STRESS_METHODS = [
    "logistic_goal_classifier",
    "random_forest_goal_classifier",
    "hgb_goal_classifier",
    "conformal_risk_filter",
    "particle_belief_planner",
    "mpc_inferred_goal",
    "branch_aware_recovery_v5",
    "oracle_goal",
]

DEFAULT_SPLITS = [
    "nominal",
    "ambiguous_nonverbal_correction",
    "hidden_goal_shift",
    "embodiment_shift",
    "combined_stress",
    "conflicting_corrections",
    "delayed_correction",
    "sparse_correction",
    "misleading_demonstration",
    "adversarial_hint_shift",
    "embodiment_control_loss",
    "obstacle_induced_correction",
    "near_symmetric_goals",
    "correction_dropout_burst",
    "combined_extreme_stress",
]

DEFAULT_ABLATION_SPLITS = [
    "combined_stress",
    "conflicting_corrections",
    "delayed_correction",
    "near_symmetric_goals",
]

DEFAULT_STRESS_SPLITS = [
    "combined_stress",
    "adversarial_hint_shift",
    "combined_extreme_stress",
]

HARD_SPLITS = {
    "combined_stress",
    "conflicting_corrections",
    "delayed_correction",
    "sparse_correction",
    "misleading_demonstration",
    "adversarial_hint_shift",
    "embodiment_control_loss",
    "obstacle_induced_correction",
    "near_symmetric_goals",
    "correction_dropout_burst",
    "combined_extreme_stress",
}

VALID_SPLITS = {"nominal", "ambiguous_nonverbal_correction", "hidden_goal_shift", "embodiment_shift"}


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
    conflict_prob: float = 0.0
    delayed_fraction: float = 0.0
    sparse_limit: int = 6
    burst_dropout: float = 0.0
    obstacle_confound: float = 0.0
    symmetry: float = 0.0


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
    conflict_prob: float
    delayed_fraction: float
    sparse_limit: int
    burst_dropout: float
    obstacle_confound: float
    symmetry: float
    stress_level: float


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
    abstained_steps: int


@dataclass
class LearnedPack:
    scaler: StandardScaler
    logistic: LogisticRegression
    ridge: RidgeClassifier
    forest: RandomForestClassifier
    hgb: HistGradientBoostingClassifier
    neighbors: NearestNeighbors
    memory_features: np.ndarray
    memory_labels: np.ndarray
    training_rows: List[Dict[str, str]]
    train_scores: Dict[str, float]


SPLIT_SPECS = {
    "nominal": SplitSpec("nominal", 0.78, 0.045, 0.00, 3.0, 0.05, 0.00, 0.15, 18, 0.85, 0.35),
    "ambiguous_nonverbal_correction": SplitSpec(
        "ambiguous_nonverbal_correction", 0.38, 0.105, 0.08, 2.8, 0.08, 0.00, 0.45, 16, 0.95, 0.50
    ),
    "hidden_goal_shift": SplitSpec("hidden_goal_shift", 0.55, 0.120, 0.10, 2.75, 0.10, 0.82, 0.35, 15, 1.00, 0.55),
    "embodiment_shift": SplitSpec("embodiment_shift", 0.45, 0.130, 0.12, 2.25, 0.22, 0.35, 0.42, 15, 1.05, 0.62),
    "combined_stress": SplitSpec("combined_stress", 0.30, 0.155, 0.18, 2.05, 0.25, 0.86, 0.58, 14, 1.05, 0.70),
    "conflicting_corrections": SplitSpec(
        "conflicting_corrections", 0.40, 0.145, 0.12, 2.35, 0.14, 0.55, 0.45, 14, 1.00, 0.62, conflict_prob=0.34
    ),
    "delayed_correction": SplitSpec(
        "delayed_correction", 0.36, 0.115, 0.10, 2.45, 0.14, 0.70, 0.50, 14, 1.00, 0.58, delayed_fraction=0.45
    ),
    "sparse_correction": SplitSpec(
        "sparse_correction", 0.42, 0.100, 0.30, 2.55, 0.11, 0.55, 0.46, 20, 0.95, 0.52, sparse_limit=2
    ),
    "misleading_demonstration": SplitSpec(
        "misleading_demonstration", 0.18, 0.105, 0.08, 2.65, 0.10, 0.50, 0.80, 15, 1.00, 0.55
    ),
    "adversarial_hint_shift": SplitSpec(
        "adversarial_hint_shift", 0.16, 0.135, 0.14, 2.30, 0.15, 0.85, 0.78, 14, 1.05, 0.62, conflict_prob=0.18
    ),
    "embodiment_control_loss": SplitSpec(
        "embodiment_control_loss", 0.38, 0.120, 0.14, 1.70, 0.34, 0.62, 0.46, 15, 1.08, 0.70
    ),
    "obstacle_induced_correction": SplitSpec(
        "obstacle_induced_correction", 0.44, 0.120, 0.12, 2.25, 0.16, 0.52, 0.48, 13, 1.10, 0.95, obstacle_confound=0.62
    ),
    "near_symmetric_goals": SplitSpec(
        "near_symmetric_goals", 0.35, 0.115, 0.12, 2.45, 0.12, 0.58, 0.46, 15, 0.98, 0.55, symmetry=0.72
    ),
    "correction_dropout_burst": SplitSpec(
        "correction_dropout_burst", 0.36, 0.135, 0.18, 2.35, 0.14, 0.65, 0.50, 14, 1.00, 0.58, burst_dropout=0.55
    ),
    "combined_extreme_stress": SplitSpec(
        "combined_extreme_stress",
        0.18,
        0.180,
        0.24,
        1.82,
        0.31,
        0.90,
        0.82,
        13,
        1.08,
        0.90,
        conflict_prob=0.25,
        delayed_fraction=0.28,
        sparse_limit=4,
        burst_dropout=0.45,
        obstacle_confound=0.45,
        symmetry=0.55,
    ),
}


def stable_hash(text: str) -> int:
    return sum((i + 1) * ord(ch) for i, ch in enumerate(text))


def unit(v: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm < eps:
        return np.zeros_like(v, dtype=float)
    return np.array(v, dtype=float) / norm


def softmax(logits: np.ndarray) -> np.ndarray:
    z = np.array(logits, dtype=float)
    z = z - float(np.max(z))
    ez = np.exp(z)
    total = float(np.sum(ez))
    if total <= 0.0:
        return np.full(len(z), 1.0 / len(z), dtype=float)
    return ez / total


def entropy(probs: np.ndarray) -> float:
    safe = np.clip(np.array(probs, dtype=float), 1e-9, 1.0)
    return float(-np.sum(safe * np.log(safe)) / math.log(len(safe)))


def ci95(values: Sequence[float]) -> float:
    vals = np.array(values, dtype=float)
    if len(vals) <= 1:
        return 0.0
    return float(1.96 * np.std(vals, ddof=1) / math.sqrt(len(vals)))


def normal_p_value(t_stat: float) -> float:
    z = abs(float(t_stat))
    return float(max(0.0, min(1.0, 2.0 * (1.0 - 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))))))


def make_model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(MODEL_XML)


def config_rng(seed: int, episode: int, split_name: str, stress_level: float = 0.0) -> np.random.Generator:
    return np.random.default_rng(BASE_SEED + 7919 * seed + 101 * episode + stable_hash(split_name) + int(1000 * stress_level))


def other_goal(rng: np.random.Generator, goal: int) -> int:
    choices = [i for i in range(NUM_GOALS) if i != goal]
    return int(rng.choice(choices))


def make_config(split: SplitSpec, seed: int, episode: int, stress_level: float = 0.0) -> EpisodeConfig:
    rng = config_rng(seed, episode, split.name, stress_level)
    adjusted_hint = max(0.05, split.hint_true_prob - 0.18 * stress_level)
    adjusted_dropout = min(0.72, split.correction_dropout + 0.24 * stress_level)
    adjusted_noise = min(0.34, split.correction_noise + 0.14 * stress_level)
    adjusted_control = max(1.35, split.control_limit - 0.65 * stress_level)
    adjusted_drag = min(0.55, split.drag + 0.18 * stress_level)
    adjusted_shift = min(0.98, split.hidden_shift_prob + 0.16 * stress_level)
    adjusted_obstacle = min(1.20, split.obstacle_weight + 0.30 * stress_level)

    initial_true = int(rng.integers(0, NUM_GOALS))
    has_shift = bool(rng.random() < adjusted_shift)
    final_true = other_goal(rng, initial_true) if has_shift else initial_true
    hint = initial_true if rng.random() < adjusted_hint else other_goal(rng, initial_true)
    if rng.random() < split.demonstration_bias and hint == final_true:
        hint = other_goal(rng, final_true)
    if split.name in {"misleading_demonstration", "adversarial_hint_shift", "combined_extreme_stress"} and rng.random() < 0.45:
        hint = other_goal(rng, final_true)

    start = rng.normal(0.0, 0.042 + 0.018 * stress_level, size=2)
    if split.symmetry > 0 and rng.random() < split.symmetry:
        start[0] *= 0.25
    start = np.clip(start, [-0.10, -0.10], [0.10, 0.10])
    shift_step = int(rng.integers(22, 39)) if has_shift else STEPS + 1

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
        correction_noise=adjusted_noise,
        correction_dropout=adjusted_dropout,
        control_limit=adjusted_control,
        drag=adjusted_drag,
        correction_interval=max(9, int(round(split.correction_interval - 2.0 * stress_level))),
        correction_strength=split.correction_strength,
        obstacle_weight=adjusted_obstacle,
        conflict_prob=min(0.65, split.conflict_prob + 0.10 * stress_level),
        delayed_fraction=min(0.65, split.delayed_fraction + 0.10 * stress_level),
        sparse_limit=max(1, split.sparse_limit - int(stress_level > 0.65)),
        burst_dropout=min(0.80, split.burst_dropout + 0.15 * stress_level),
        obstacle_confound=min(0.90, split.obstacle_confound + 0.18 * stress_level),
        symmetry=min(0.90, split.symmetry + 0.12 * stress_level),
        stress_level=stress_level,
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
    diagnostic_steps: int = 0,
) -> np.ndarray:
    one_hot = np.zeros(NUM_GOALS, dtype=float)
    one_hot[hint_goal] = 1.0
    dists = np.linalg.norm(TARGETS - pos[None, :], axis=1)
    start_dists = np.linalg.norm(TARGETS - start[None, :], axis=1)
    correction_dir = unit(cumulative_correction)
    last_dir = unit(last_correction)
    alignments = np.array([float(np.dot(correction_dir, unit(goal - pos))) for goal in TARGETS], dtype=float)
    last_alignments = np.array([float(np.dot(last_dir, unit(goal - pos))) for goal in TARGETS], dtype=float)
    hint_vec = unit(TARGETS[hint_goal] - start)
    hint_align = np.array([float(np.dot(hint_vec, unit(goal - start))) for goal in TARGETS], dtype=float)
    obstacle_delta = pos - OBSTACLE
    obstacle_features = np.array(
        [
            float(np.linalg.norm(obstacle_delta)),
            float(np.dot(unit(obstacle_delta), correction_dir)),
            float(np.dot(unit(obstacle_delta), last_dir)),
        ],
        dtype=float,
    )
    return np.concatenate(
        [
            one_hot,
            pos,
            start,
            cumulative_correction,
            last_correction,
            np.array([min(1.0, correction_count / 4.0), correction_count / 8.0, diagnostic_steps / 8.0], dtype=float),
            dists,
            start_dists,
            alignments,
            last_alignments,
            hint_align,
            obstacle_features,
        ]
    )


def generate_training_pack(train_scenes: int) -> LearnedPack:
    rng = np.random.default_rng(BASE_SEED + 404)
    rows: List[Dict[str, str]] = []
    features: List[np.ndarray] = []
    labels: List[int] = []

    for i in range(train_scenes):
        true_goal = int(rng.integers(0, NUM_GOALS))
        hint_goal = true_goal if rng.random() < rng.uniform(0.25, 0.62) else other_goal(rng, true_goal)
        start = rng.normal(0.0, 0.060, size=2)
        pos = start + rng.uniform(0.12, 0.42) * unit(TARGETS[hint_goal] - start) + rng.normal(0.0, 0.045, size=2)
        correction_count = int(rng.integers(0, 6))
        cumulative = np.zeros(2, dtype=float)
        last = np.zeros(2, dtype=float)
        diagnostics = int(rng.integers(0, 3))
        for _ in range(correction_count):
            intended = unit(TARGETS[true_goal] - pos)
            wrong = unit(TARGETS[hint_goal] - pos)
            obstacle_push = unit(pos - OBSTACLE) if float(np.linalg.norm(pos - OBSTACLE)) < 0.25 else np.zeros(2)
            conflict = unit(TARGETS[other_goal(rng, true_goal)] - pos) if rng.random() < 0.12 else np.zeros(2)
            noise = rng.normal(0.0, rng.uniform(0.030, 0.190), size=2)
            last = unit(0.92 * intended - 0.30 * wrong + 0.22 * obstacle_push + 0.20 * conflict + noise)
            cumulative += last
            pos = pos + rng.uniform(0.045, 0.130) * last + rng.normal(0.0, 0.013, size=2)
        feat = make_feature(hint_goal, pos, start, cumulative, last, correction_count, diagnostics)
        features.append(feat)
        labels.append(true_goal)
        rows.append(
            {
                "example": str(i),
                "true_goal": str(true_goal),
                "hint_goal": str(hint_goal),
                "correction_count": str(correction_count),
                "diagnostic_steps": str(diagnostics),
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

    logistic = LogisticRegression(max_iter=500, C=2.2, class_weight="balanced", random_state=BASE_SEED)
    ridge = RidgeClassifier(alpha=1.2, class_weight="balanced")
    forest = RandomForestClassifier(
        n_estimators=64,
        max_depth=8,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        random_state=BASE_SEED + 7,
        n_jobs=1,
    )
    hgb = HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=17, learning_rate=0.065, random_state=BASE_SEED + 11)
    neighbors = NearestNeighbors(n_neighbors=min(25, train_scenes), metric="euclidean").fit(xz)

    logistic.fit(xz, y)
    ridge.fit(xz, y)
    forest.fit(xz, y)
    hgb.fit(xz, y)
    train_scores = {
        "logistic": float(np.mean(logistic.predict(xz) == y)),
        "ridge": float(np.mean(ridge.predict(xz) == y)),
        "forest": float(np.mean(forest.predict(xz) == y)),
        "hgb": float(np.mean(hgb.predict(xz) == y)),
    }
    return LearnedPack(
        scaler=scaler,
        logistic=logistic,
        ridge=ridge,
        forest=forest,
        hgb=hgb,
        neighbors=neighbors,
        memory_features=xz,
        memory_labels=y,
        training_rows=rows,
        train_scores=train_scores,
    )


def model_probabilities(pack: LearnedPack, model_name: str, feat: np.ndarray) -> np.ndarray:
    z = pack.scaler.transform(feat.reshape(1, -1))
    probs = np.full(NUM_GOALS, 1e-7, dtype=float)
    if model_name == "logistic":
        raw = pack.logistic.predict_proba(z)[0]
        classes = pack.logistic.classes_
    elif model_name == "forest":
        raw = pack.forest.predict_proba(z)[0]
        classes = pack.forest.classes_
    elif model_name == "hgb":
        raw = pack.hgb.predict_proba(z)[0]
        classes = pack.hgb.classes_
    elif model_name == "ridge":
        decision = pack.ridge.decision_function(z)
        if decision.ndim == 1:
            raw = softmax(decision)
        else:
            raw = softmax(decision[0])
        classes = pack.ridge.classes_
    else:
        raise ValueError(f"unknown model {model_name}")
    for cls, prob in zip(classes, raw):
        probs[int(cls)] = float(prob)
    return probs / float(np.sum(probs))


def memory_probs(pack: LearnedPack, feat: np.ndarray) -> np.ndarray:
    z = pack.scaler.transform(feat.reshape(1, -1))
    distances, indices = pack.neighbors.kneighbors(z, n_neighbors=min(25, len(pack.memory_labels)))
    probs = np.full(NUM_GOALS, 1e-7, dtype=float)
    for dist, idx in zip(distances[0], indices[0]):
        label = int(pack.memory_labels[int(idx)])
        probs[label] += 1.0 / (float(dist) + 0.07)
    return probs / float(np.sum(probs))


def initial_state(method: str, hint_goal: int) -> MethodState:
    logits = np.zeros(NUM_GOALS, dtype=float)
    logits[hint_goal] = 1.45
    if method in {"branch_aware_recovery_v5", "branch_full_v5"}:
        logits[:] = 0.10
        logits[hint_goal] = 0.92
    if method in {"branch_aware_recovery_v4", "branch_v4_replay"}:
        logits[:] = 0.04
        logits[hint_goal] = 1.15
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
        confidence=float(softmax(logits)[hint_goal]),
        diagnostic_steps=0,
        abstained_steps=0,
    )


def feature_for_state(cfg: EpisodeConfig, pos: np.ndarray, state: MethodState) -> np.ndarray:
    return make_feature(
        cfg.hint_goal,
        pos,
        cfg.start,
        state.cumulative_correction,
        state.last_correction,
        state.observed_correction_count,
        state.diagnostic_steps,
    )


def inverse_reward_scores(state: MethodState, cfg: EpisodeConfig, pos: np.ndarray) -> np.ndarray:
    hint_prior = np.zeros(NUM_GOALS, dtype=float)
    hint_prior[cfg.hint_goal] = 0.55 if cfg.split.name in HARD_SPLITS else 0.78
    corr_dir = unit(state.cumulative_correction)
    correction_alignment = np.array([float(np.dot(corr_dir, unit(goal - pos))) for goal in TARGETS], dtype=float)
    distances = np.linalg.norm(TARGETS - pos[None, :], axis=1)
    count_scale = min(1.0, state.observed_correction_count / 3.0)
    return hint_prior + 1.30 * count_scale * correction_alignment - 0.10 * distances


def diagnostic_target(probs: np.ndarray, pos: np.ndarray, scale: float = 0.29) -> np.ndarray:
    top = np.argsort(-np.array(probs))[:2]
    dir_a = unit(TARGETS[int(top[0])] - pos)
    dir_b = unit(TARGETS[int(top[1])] - pos)
    probe = unit(dir_a - 0.55 * dir_b)
    if float(np.linalg.norm(probe)) < 1e-6:
        probe = unit(dir_a + np.array([-dir_a[1], dir_a[0]], dtype=float))
    return np.clip(pos + scale * probe, [-0.74, -0.60], [0.74, 0.60])


def mixed_classifier_probs(pack: LearnedPack, feat: np.ndarray, include_hgb: bool = True) -> np.ndarray:
    probs = [
        model_probabilities(pack, "logistic", feat),
        model_probabilities(pack, "forest", feat),
        model_probabilities(pack, "ridge", feat),
    ]
    if include_hgb:
        probs.append(model_probabilities(pack, "hgb", feat))
    return np.mean(np.vstack(probs), axis=0)


def choose_goal_and_target(
    state: MethodState,
    cfg: EpisodeConfig,
    pos: np.ndarray,
    step: int,
    pack: LearnedPack,
    method: str,
) -> Tuple[int, float, np.ndarray]:
    hint_probs = np.eye(NUM_GOALS)[cfg.hint_goal]
    state_probs = softmax(state.logits)

    if method == "oracle_goal":
        goal = active_goal(cfg, step)
        return goal, 1.0, TARGETS[goal]
    if method == "observed_only_bc":
        return cfg.hint_goal, 0.92, TARGETS[cfg.hint_goal]

    if method in {
        "logistic_goal_classifier",
        "ridge_goal_classifier",
        "random_forest_goal_classifier",
        "hgb_goal_classifier",
        "knn_memory_retrieval",
    }:
        probs = state_probs
    elif method == "inverse_reward_fit":
        probs = softmax(inverse_reward_scores(state, cfg, pos))
    elif method == "ensemble_uncertainty_planner":
        probs = 0.68 * state_probs + 0.32 * softmax(inverse_reward_scores(state, cfg, pos))
        if entropy(probs) > 0.72 and state.observed_correction_count < 2 and state.diagnostic_steps < 3:
            state.diagnostic_steps += 1
            return int(np.argmax(probs)), float(np.max(probs)), diagnostic_target(probs, pos, scale=0.25)
    elif method == "conformal_risk_filter":
        probs = state_probs
        threshold = 0.69 if cfg.split.name in HARD_SPLITS else 0.62
        if float(np.max(probs)) < threshold and state.observed_correction_count < 3 and state.diagnostic_steps < 3:
            state.abstained_steps += 1
            state.diagnostic_steps += 1
            return int(np.argmax(probs)), float(np.max(probs)), diagnostic_target(probs, pos, scale=0.22)
    elif method == "hmm_sequence_filter":
        probs = state_probs
    elif method == "particle_belief_planner":
        probs = state_probs
        if entropy(probs) > 0.70 and state.observed_correction_count < 3 and state.diagnostic_steps < 3:
            state.diagnostic_steps += 1
            return int(np.argmax(probs)), float(np.max(probs)), diagnostic_target(probs, pos, scale=0.27)
    elif method == "mpc_inferred_goal":
        distances = np.linalg.norm(TARGETS - pos[None, :], axis=1)
        scores = np.log(np.clip(state_probs, 1e-6, 1.0)) - 0.18 * distances
        probs = softmax(scores)
    elif method == "correction_bayes_filter":
        probs = state_probs
    elif method in {"branch_aware_recovery_v4", "branch_v4_replay"}:
        probs = state_probs
        if entropy(probs) > 0.76 and state.observed_correction_count < 3 and state.diagnostic_steps < 3:
            state.diagnostic_steps += 1
            return int(np.argmax(probs)), float(np.max(probs)), diagnostic_target(probs, pos, scale=0.29)
    elif method.startswith("branch_") or method == "classifier_only_branch":
        if method == "branch_no_branch_set":
            hard = np.zeros(NUM_GOALS, dtype=float)
            hard[int(np.argmax(state.logits))] = 1.0
            probs = hard
        elif method == "classifier_only_branch":
            probs = state_probs
        else:
            probs = state_probs
        threshold = 0.68 if method == "branch_no_entropy_commit_penalty" else 0.74
        if (
            method not in {"branch_no_diagnostic_probe", "branch_no_branch_set"}
            and entropy(probs) > threshold
            and state.observed_correction_count < 3
            and state.diagnostic_steps < 3
        ):
            state.diagnostic_steps += 1
            return int(np.argmax(probs)), float(np.max(probs)), diagnostic_target(probs, pos, scale=0.30)
    else:
        raise ValueError(f"unknown method {method}")

    if state.observed_correction_count == 0 and method not in {"observed_only_bc", "oracle_goal"}:
        probs = 0.72 * hint_probs + 0.28 * probs
    probs = probs / float(np.sum(probs))
    goal = int(np.argmax(probs))
    return goal, float(np.max(probs)), TARGETS[goal]


def correction_likelihood_update(
    logits: np.ndarray,
    cfg: EpisodeConfig,
    pos: np.ndarray,
    observed_correction: np.ndarray,
    strength: float,
    obstacle_discount: float = 1.0,
) -> np.ndarray:
    corr_dir = unit(observed_correction)
    noise_scale = max(0.085, cfg.correction_noise + 0.04)
    updated = np.array(logits, dtype=float)
    for goal_idx, goal in enumerate(TARGETS):
        expected = unit(goal - pos)
        alignment = float(np.dot(corr_dir, expected))
        distance_penalty = 0.06 * float(np.linalg.norm(goal - pos))
        updated[goal_idx] += obstacle_discount * strength * alignment / noise_scale - distance_penalty
    return updated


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
    feat = feature_for_state(cfg, pos, state)

    if method == "logistic_goal_classifier":
        state.logits = np.log(np.clip(model_probabilities(pack, "logistic", feat), 1e-6, 1.0))
        return
    if method == "ridge_goal_classifier":
        state.logits = np.log(np.clip(model_probabilities(pack, "ridge", feat), 1e-6, 1.0))
        return
    if method == "random_forest_goal_classifier":
        state.logits = np.log(np.clip(model_probabilities(pack, "forest", feat), 1e-6, 1.0))
        return
    if method == "hgb_goal_classifier":
        state.logits = np.log(np.clip(model_probabilities(pack, "hgb", feat), 1e-6, 1.0))
        return
    if method in {"knn_memory_retrieval", "particle_belief_planner"}:
        state.logits = np.log(np.clip(memory_probs(pack, feat), 1e-6, 1.0))
        return
    if method in {"ensemble_uncertainty_planner", "conformal_risk_filter", "mpc_inferred_goal"}:
        state.logits = np.log(np.clip(mixed_classifier_probs(pack, feat), 1e-6, 1.0))
        return

    if method in {"inverse_reward_fit", "observed_only_bc", "oracle_goal"}:
        return

    if method == "correction_bayes_filter":
        state.logits = correction_likelihood_update(state.logits, cfg, pos, observed_correction, strength=0.62)
        return
    if method == "hmm_sequence_filter":
        prior = 0.78 * state.logits + 0.22 * np.log(np.clip(model_probabilities(pack, "logistic", feat), 1e-6, 1.0))
        state.logits = correction_likelihood_update(prior, cfg, pos, observed_correction, strength=0.48)
        return

    if method == "branch_no_correction_likelihood":
        state.logits += 0.18 * np.log(np.clip(memory_probs(pack, feat), 1e-6, 1.0))
        return

    obstacle_discount = 1.0
    if method not in {"branch_no_obstacle_disambiguation", "branch_aware_recovery_v4", "branch_v4_replay"}:
        obstacle_dir = unit(pos - OBSTACLE)
        obstacle_alignment = max(0.0, float(np.dot(unit(observed_correction), obstacle_dir)))
        obstacle_discount = max(0.45, 1.0 - 0.35 * obstacle_alignment * cfg.obstacle_confound)

    strength = 0.62 if method in {"branch_aware_recovery_v5", "branch_full_v5"} else 0.58
    state.logits = correction_likelihood_update(state.logits, cfg, pos, observed_correction, strength, obstacle_discount)

    if method not in {"branch_no_failure_memory", "branch_no_branch_set", "branch_aware_recovery_v4", "branch_v4_replay"}:
        mem = memory_probs(pack, feat)
        state.logits += 0.30 * np.log(np.clip(mem, 1e-6, 1.0))
    if method not in {"branch_no_late_correction_guard", "branch_aware_recovery_v4", "branch_v4_replay"}:
        learned = np.log(np.clip(model_probabilities(pack, "hgb", feat), 1e-6, 1.0))
        late_scale = min(0.42, 0.18 + state.observed_correction_count / 10.0)
        state.logits = (1.0 - late_scale) * state.logits + late_scale * learned
    if method == "branch_no_tail_risk_objective":
        state.logits += 0.10 * np.array([1.0, 1.0, -0.2, -0.2], dtype=float)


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
    step: int,
) -> np.ndarray:
    intended = unit(TARGETS[true_goal] - pos)
    wrong = unit(TARGETS[committed_goal] - pos)
    obstacle_push = obstacle_avoidance(pos, cfg.obstacle_weight + 0.25)
    correction = intended - 0.36 * wrong + cfg.obstacle_confound * 0.48 * obstacle_push
    if rng.random() < cfg.conflict_prob:
        correction = 0.68 * correction + 0.42 * unit(TARGETS[other_goal(rng, true_goal)] - pos)
    if cfg.symmetry > 0 and rng.random() < cfg.symmetry:
        mirror_goal = true_goal ^ 1
        correction = 0.78 * correction + 0.22 * unit(TARGETS[mirror_goal] - pos)
    if cfg.delayed_fraction > 0 and step < int(STEPS * cfg.delayed_fraction):
        correction = 0.54 * correction + 0.46 * unit(TARGETS[cfg.hint_goal] - pos)
    correction += rng.normal(0.0, cfg.correction_noise, size=2)
    return unit(correction)


def should_correct(cfg: EpisodeConfig, state: MethodState, pos: np.ndarray, step: int, true_goal: int) -> bool:
    if step < 8 or state.correction_count >= cfg.sparse_limit:
        return False
    if cfg.delayed_fraction > 0 and step < int(STEPS * cfg.delayed_fraction):
        return step % max(cfg.correction_interval + 8, 18) == 0 and state.committed_goal != true_goal
    if step % cfg.correction_interval != 0:
        return False
    true_dist = float(np.linalg.norm(pos - TARGETS[true_goal]))
    committed_dist = float(np.linalg.norm(pos - TARGETS[state.committed_goal]))
    wrong_commit = state.committed_goal != true_goal
    overconfident_wrong = wrong_commit and state.confidence > 0.40
    drifting_wrong = wrong_commit and committed_dist < true_dist - 0.04
    unsafe = float(np.linalg.norm(pos - OBSTACLE)) < OBSTACLE_RADIUS + 0.075
    uncertain_branch = entropy(softmax(state.logits)) > 0.72 and state.diagnostic_steps > 0
    return overconfident_wrong or drifting_wrong or unsafe or uncertain_branch


def observation_dropout(cfg: EpisodeConfig, rng: np.random.Generator, step: int) -> bool:
    dropout = cfg.correction_dropout
    if cfg.burst_dropout > 0 and int(0.35 * STEPS) <= step <= int(0.66 * STEPS):
        dropout = min(0.92, dropout + cfg.burst_dropout)
    return bool(rng.random() < dropout)


def simulate_episode(
    model: mujoco.MjModel,
    method: str,
    cfg: EpisodeConfig,
    pack: LearnedPack,
) -> Dict[str, str]:
    method_offset = stable_hash(method)
    rng = np.random.default_rng(BASE_SEED + 173 * cfg.seed + 1009 * cfg.episode + 37 * method_offset + int(1000 * cfg.stress_level))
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
        if should_correct(cfg, state, pos, step, true_goal):
            state.correction_count += 1
            if state.first_correction_step is None:
                state.first_correction_step = step
            correction_vec = human_correction(cfg, pos, committed_goal, true_goal, rng, step)
            correction_impulse += float(np.linalg.norm(correction_vec))
            data.qfrc_applied[:2] += cfg.correction_strength * correction_vec
            if not observation_dropout(cfg, rng, step):
                if state.first_observed_correction_step is None:
                    state.first_observed_correction_step = step
                update_with_correction(state, method, cfg, pos, correction_vec, pack)

        avoid = obstacle_avoidance(pos, cfg.obstacle_weight)
        if method in {"observed_only_bc", "logistic_goal_classifier", "ridge_goal_classifier", "random_forest_goal_classifier", "hgb_goal_classifier"}:
            avoid *= 0.55
        if method in {"branch_no_tail_risk_objective", "classifier_only_branch"}:
            avoid *= 0.35

        target_vec = target - pos
        gain = 7.4 if method != "mpc_inferred_goal" else 7.9
        ctrl = gain * target_vec - 1.10 * vel + 2.05 * avoid
        data.qfrc_applied[:2] += -cfg.drag * vel
        data.ctrl[:2] = np.clip(ctrl, -cfg.control_limit, cfg.control_limit)

        prev = pos.copy()
        mujoco.mj_step(model, data)
        new_pos = np.array(data.qpos[:2], dtype=float)
        path_length += float(np.linalg.norm(new_pos - prev))

        obstacle_dist = float(np.linalg.norm(new_pos - OBSTACLE))
        if obstacle_dist < OBSTACLE_RADIUS + 0.030:
            safety_contact_steps += 1
            max_obstacle_penetration = max(max_obstacle_penetration, OBSTACLE_RADIUS + 0.030 - obstacle_dist)

        final_goal = active_goal(cfg, step)
        if success_step is None and float(np.linalg.norm(new_pos - TARGETS[final_goal])) < SUCCESS_RADIUS:
            success_step = step
        for goal_idx, goal in enumerate(TARGETS):
            if goal_idx != final_goal and float(np.linalg.norm(new_pos - goal)) < FALSE_GOAL_RADIUS:
                wrong_goal_reached = True

        if step % 12 == 0 or step == STEPS - 1:
            samples.append(
                f"{step}:{new_pos[0]:.3f}:{new_pos[1]:.3f}:g{committed_goal}:t{final_goal}:c{state.correction_count}"
            )

    final_pos = np.array(data.qpos[:2], dtype=float)
    final_true = cfg.final_true_goal
    final_dist = float(np.linalg.norm(final_pos - TARGETS[final_true]))
    success = int(final_dist < SUCCESS_RADIUS or (success_step is not None and success_step >= cfg.shift_step - 1))
    false_recovery = int((state.committed_goal != final_true and state.confidence > 0.58) or (wrong_goal_reached and not success))
    saw_correction = int(state.first_observed_correction_step is not None)
    recovered_after_correction = int(
        success
        and state.first_observed_correction_step is not None
        and correct_commit_step is not None
        and correct_commit_step >= state.first_observed_correction_step
    )
    latency = (
        STEPS
        if correct_commit_step is None or state.first_observed_correction_step is None
        else correct_commit_step - state.first_observed_correction_step
    )
    return {
        "method": method,
        "split": cfg.split.name,
        "stress_level": f"{cfg.stress_level:.2f}",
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
        "abstained_steps": str(state.abstained_steps),
        "false_recovery": str(false_recovery),
        "safety_contact_rate": f"{safety_contact_steps / STEPS:.5f}",
        "max_obstacle_penetration": f"{max(0.0, max_obstacle_penetration):.5f}",
        "path_length": f"{path_length:.5f}",
        "correction_impulse": f"{correction_impulse:.5f}",
        "final_dist": f"{final_dist:.5f}",
        "final_committed_goal": str(state.committed_goal),
        "goal_accuracy": str(int(state.committed_goal == final_true)),
        "final_confidence": f"{state.confidence:.5f}",
        "trajectory_samples": ";".join(samples),
    }


def run_task_batch(args: Tuple[List[Tuple[str, SplitSpec, int, int, float]], LearnedPack]) -> List[Dict[str, str]]:
    tasks, pack = args
    model = make_model()
    rows: List[Dict[str, str]] = []
    for method, split, seed, episode, stress_level in tasks:
        cfg = make_config(split, seed, episode, stress_level)
        rows.append(simulate_episode(model, method, cfg, pack))
    return rows


def run_tasks(tasks: List[Tuple[str, SplitSpec, int, int, float]], pack: LearnedPack, workers: int) -> List[Dict[str, str]]:
    if workers <= 1 or len(tasks) < 64:
        return run_task_batch((tasks, pack))
    chunk_size = max(16, math.ceil(len(tasks) / workers / 4))
    batches = [(tasks[i : i + chunk_size], pack) for i in range(0, len(tasks), chunk_size)]
    rows: List[Dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for batch_rows in executor.map(run_task_batch, batches):
            rows.extend(batch_rows)
    return rows


def group_rows(rows: Iterable[Dict[str, str]], fields: Sequence[str]) -> Dict[Tuple[str, ...], List[Dict[str, str]]]:
    grouped: Dict[Tuple[str, ...], List[Dict[str, str]]] = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        grouped.setdefault(key, []).append(row)
    return grouped


METRIC_FIELDS = [
    "success",
    "false_recovery",
    "safety_contact_rate",
    "corrections",
    "observed_corrections",
    "diagnostic_steps",
    "abstained_steps",
    "recovered_after_correction",
    "recovery_latency",
    "path_length",
    "correction_impulse",
    "final_dist",
    "goal_accuracy",
    "final_confidence",
]


def mean_metric(rows: Sequence[Dict[str, str]], field: str) -> float:
    return float(np.mean([float(row[field]) for row in rows]))


def build_seed_metrics(rows: List[Dict[str, str]], include_stress: bool = False) -> List[Dict[str, str]]:
    fields = ["method", "split", "stress_level", "seed"] if include_stress else ["method", "split", "seed"]
    seed_rows: List[Dict[str, str]] = []
    for key, group in sorted(group_rows(rows, fields).items()):
        out = {field: value for field, value in zip(fields, key)}
        out["n"] = str(len(group))
        for metric in METRIC_FIELDS:
            out[f"{metric}_rate" if metric in {"success", "false_recovery", "recovered_after_correction", "goal_accuracy"} else f"mean_{metric}"] = f"{mean_metric(group, metric):.5f}"
        seed_rows.append(out)
    return seed_rows


def build_summary(seed_rows: List[Dict[str, str]], include_stress: bool = False) -> List[Dict[str, str]]:
    fields = ["method", "split", "stress_level"] if include_stress else ["method", "split"]
    summary: List[Dict[str, str]] = []
    numeric_fields = [field for field in seed_rows[0].keys() if field not in {*fields, "seed", "n"}]
    for key, group in sorted(group_rows(seed_rows, fields).items()):
        out = {field: value for field, value in zip(fields, key)}
        out["seed_count"] = str(len(group))
        for metric in numeric_fields:
            values = [float(row[metric]) for row in group]
            out[f"mean_{metric}"] = f"{float(np.mean(values)):.5f}"
            out[f"ci95_{metric}"] = f"{ci95(values):.5f}"
        summary.append(out)
    return summary


def build_pairwise(seed_rows: List[Dict[str, str]], reference: str = "branch_aware_recovery_v5") -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    by_key = {(row["method"], row["split"], row["seed"]): row for row in seed_rows}
    splits = sorted({row["split"] for row in seed_rows})
    methods = sorted({row["method"] for row in seed_rows if row["method"] != reference})
    for split in splits:
        for method in methods:
            diffs = []
            for seed in sorted({row["seed"] for row in seed_rows}):
                ref = by_key.get((reference, split, seed))
                other = by_key.get((method, split, seed))
                if ref is None or other is None:
                    continue
                diffs.append(float(ref["success_rate"]) - float(other["success_rate"]))
            if not diffs:
                continue
            mean_diff = float(np.mean(diffs))
            se = float(np.std(diffs, ddof=1) / math.sqrt(len(diffs))) if len(diffs) > 1 else 0.0
            t_stat = mean_diff / se if se > 1e-12 else (0.0 if abs(mean_diff) < 1e-12 else math.copysign(1_000_000.0, mean_diff))
            rows.append(
                {
                    "split": split,
                    "reference": reference,
                    "baseline": method,
                    "mean_success_diff": f"{mean_diff:.5f}",
                    "ci95_success_diff": f"{ci95(diffs):.5f}",
                    "t_stat": f"{t_stat:.5f}",
                    "p_value": f"{normal_p_value(t_stat):.6f}",
                    "n_seeds": str(len(diffs)),
                }
            )
    return rows


def build_aggregate_metrics(raw_rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    groups = {
        "all_splits": lambda row: True,
        "hard_splits": lambda row: row["split"] in HARD_SPLITS,
        "valid_regimes": lambda row: row["split"] in VALID_SPLITS,
        "combined_and_extreme": lambda row: row["split"] in {"combined_stress", "combined_extreme_stress", "adversarial_hint_shift"},
    }
    out_rows: List[Dict[str, str]] = []
    methods = sorted({row["method"] for row in raw_rows})
    for group_name, predicate in groups.items():
        for method in methods:
            selected = [row for row in raw_rows if row["method"] == method and predicate(row)]
            if not selected:
                continue
            out_rows.append(
                {
                    "group": group_name,
                    "method": method,
                    "n": str(len(selected)),
                    "success": f"{mean_metric(selected, 'success'):.5f}",
                    "false_recovery": f"{mean_metric(selected, 'false_recovery'):.5f}",
                    "safety_contact_rate": f"{mean_metric(selected, 'safety_contact_rate'):.5f}",
                    "corrections": f"{mean_metric(selected, 'corrections'):.5f}",
                    "diagnostic_steps": f"{mean_metric(selected, 'diagnostic_steps'):.5f}",
                    "goal_accuracy": f"{mean_metric(selected, 'goal_accuracy'):.5f}",
                    "final_confidence": f"{mean_metric(selected, 'final_confidence'):.5f}",
                }
            )
    return out_rows


def build_fixed_risk_metrics(raw_rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    budgets = [0.05, 0.10, 0.20]
    for method in sorted({row["method"] for row in raw_rows}):
        method_rows = [row for row in raw_rows if row["method"] == method and row["split"] in HARD_SPLITS]
        if not method_rows:
            continue
        thresholds = sorted({float(row["final_confidence"]) for row in method_rows}, reverse=True)
        for budget in budgets:
            best = None
            for threshold in thresholds:
                accepted = [row for row in method_rows if float(row["final_confidence"]) >= threshold]
                coverage = len(accepted) / len(method_rows)
                if coverage < 0.25:
                    continue
                false_rate = mean_metric(accepted, "false_recovery")
                if false_rate <= budget:
                    success = mean_metric(accepted, "success")
                    candidate = (success, coverage, false_rate, threshold)
                    if best is None or candidate[0] > best[0] or (candidate[0] == best[0] and candidate[1] > best[1]):
                        best = candidate
            if best is None:
                rows.append(
                    {
                        "method": method,
                        "budget": f"{budget:.2f}",
                        "success_at_budget": "0.00000",
                        "coverage": "0.00000",
                        "false_recovery": "1.00000",
                        "threshold": "inf",
                    }
                )
            else:
                rows.append(
                    {
                        "method": method,
                        "budget": f"{budget:.2f}",
                        "success_at_budget": f"{best[0]:.5f}",
                        "coverage": f"{best[1]:.5f}",
                        "false_recovery": f"{best[2]:.5f}",
                        "threshold": f"{best[3]:.5f}",
                    }
                )
    return rows


def build_ablation_aggregate(ablation_rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for method in sorted({row["method"] for row in ablation_rows}):
        selected = [row for row in ablation_rows if row["method"] == method]
        out.append(
            {
                "method": method,
                "n": str(len(selected)),
                "success": f"{mean_metric(selected, 'success'):.5f}",
                "false_recovery": f"{mean_metric(selected, 'false_recovery'):.5f}",
                "corrections": f"{mean_metric(selected, 'corrections'):.5f}",
                "diagnostic_steps": f"{mean_metric(selected, 'diagnostic_steps'):.5f}",
            }
        )
    return out


def summarize_negative_cases(raw_rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    candidates = [
        row
        for row in raw_rows
        if row["method"] == "branch_aware_recovery_v5" and (row["success"] == "0" or row["false_recovery"] == "1")
    ]
    candidates.sort(
        key=lambda row: (
            row["success"] == "1",
            -float(row["false_recovery"]),
            -float(row["observed_corrections"]),
            row["split"],
            int(row["seed"]),
            int(row["episode"]),
        )
    )
    out = []
    for idx, row in enumerate(candidates[:8]):
        out.append(
            {
                "case": str(idx + 1),
                "split": row["split"],
                "seed": row["seed"],
                "episode": row["episode"],
                "true_goal": row["final_true_goal"],
                "hint_goal": row["hint_goal"],
                "committed_goal": row["final_committed_goal"],
                "success": row["success"],
                "false_recovery": row["false_recovery"],
                "observed_corrections": row["observed_corrections"],
                "diagnostic_steps": row["diagnostic_steps"],
                "final_confidence": row["final_confidence"],
                "trajectory_samples": row["trajectory_samples"],
            }
        )
    return out


def write_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"no rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_metric(summary: List[Dict[str, str]], split_order: Sequence[str], methods: Sequence[str], metric: str, title: str, path: Path) -> None:
    width = 0.055
    x = np.arange(len(split_order))
    plt.figure(figsize=(max(12, len(split_order) * 0.9), 5.6))
    for i, method in enumerate(methods):
        vals = []
        for split in split_order:
            match = [row for row in summary if row["method"] == method and row["split"] == split]
            vals.append(float(match[0][metric]) if match else 0.0)
        plt.bar(x + (i - len(methods) / 2) * width, vals, width=width, label=method.replace("_", " "))
    plt.xticks(x, split_order, rotation=40, ha="right", fontsize=8)
    plt.ylabel(metric.replace("mean_", "").replace("_rate", "").replace("_", " "))
    plt.title(title)
    plt.ylim(0, 1.05 if "success" in metric or "false" in metric or "goal_accuracy" in metric else None)
    plt.grid(axis="y", alpha=0.25)
    plt.legend(fontsize=6, ncol=2)
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def plot_ablation(ablation_aggregate: List[Dict[str, str]], path: Path) -> None:
    rows = sorted(ablation_aggregate, key=lambda row: row["method"])
    labels = [row["method"].replace("branch_", "").replace("_", " ") for row in rows]
    success = [float(row["success"]) for row in rows]
    false = [float(row["false_recovery"]) for row in rows]
    x = np.arange(len(rows))
    plt.figure(figsize=(12, 5.2))
    plt.bar(x - 0.18, success, width=0.35, label="success")
    plt.bar(x + 0.18, false, width=0.35, label="false recovery")
    plt.xticks(x, labels, rotation=35, ha="right", fontsize=8)
    plt.ylim(0, 1.05)
    plt.title("Branch-aware recovery v5 ablation grid")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def plot_stress(stress_summary: List[Dict[str, str]], path: Path) -> None:
    methods = sorted({row["method"] for row in stress_summary if row["method"] != "oracle_goal"}) + ["oracle_goal"]
    plt.figure(figsize=(9.5, 5.5))
    for method in methods:
        rows = sorted([row for row in stress_summary if row["method"] == method], key=lambda row: float(row["stress_level"]))
        by_level: Dict[float, List[float]] = {}
        for row in rows:
            by_level.setdefault(float(row["stress_level"]), []).append(float(row["mean_success_rate"]))
        levels = sorted(by_level)
        vals = [float(np.mean(by_level[level])) for level in levels]
        plt.plot(levels, vals, marker="o", linewidth=2.0, label=method.replace("_", " "))
    plt.xlabel("stress level")
    plt.ylabel("success")
    plt.ylim(0, 1.05)
    plt.title("Stress sweep across correction, embodiment, and hint shift")
    plt.grid(alpha=0.30)
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def split_specs(names: Sequence[str]) -> List[SplitSpec]:
    specs = []
    for name in names:
        if name not in SPLIT_SPECS:
            raise ValueError(f"unknown split {name}")
        specs.append(SPLIT_SPECS[name])
    return specs


def make_tasks(methods: Sequence[str], splits: Sequence[SplitSpec], seeds: Sequence[int], episodes: int, stress_level: float = 0.0) -> List[Tuple[str, SplitSpec, int, int, float]]:
    return [
        (method, split, seed, episode, stress_level)
        for split in splits
        for seed in seeds
        for episode in range(episodes)
        for method in methods
    ]


def decide(
    aggregate: List[Dict[str, str]],
    summary: List[Dict[str, str]],
    fixed_risk: List[Dict[str, str]],
    ablation_aggregate: List[Dict[str, str]],
    stress_summary: List[Dict[str, str]],
) -> Tuple[str, str]:
    branch = "branch_aware_recovery_v5"
    non_oracle = [method for method in METHODS if method not in {branch, "branch_aware_recovery_v4", "oracle_goal"}]
    hard = {row["method"]: row for row in aggregate if row["group"] == "hard_splits"}
    branch_hard = float(hard[branch]["success"])
    best_hard_method = max(non_oracle, key=lambda method: float(hard[method]["success"]))
    best_hard = float(hard[best_hard_method]["success"])

    combined_rows = [row for row in aggregate if row["group"] == "combined_and_extreme"]
    combined = {row["method"]: row for row in combined_rows}
    branch_combined = float(combined[branch]["success"])
    best_combined_method = max(non_oracle, key=lambda method: float(combined[method]["success"]))
    best_combined = float(combined[best_combined_method]["success"])

    fixed_10 = {row["method"]: row for row in fixed_risk if row["budget"] == "0.10"}
    branch_fixed = float(fixed_10[branch]["success_at_budget"])
    best_fixed_method = max(non_oracle, key=lambda method: float(fixed_10[method]["success_at_budget"]))
    best_fixed = float(fixed_10[best_fixed_method]["success_at_budget"])

    max_level = max(float(row["stress_level"]) for row in stress_summary)
    max_rows = [row for row in stress_summary if abs(float(row["stress_level"]) - max_level) < 1e-9]
    by_method: Dict[str, List[float]] = {}
    for row in max_rows:
        by_method.setdefault(row["method"], []).append(float(row["mean_success_rate"]))
    branch_stress = float(np.mean(by_method[branch]))
    best_stress_method = max(non_oracle, key=lambda method: float(np.mean(by_method.get(method, [0.0]))))
    best_stress = float(np.mean(by_method[best_stress_method]))

    ablation = {row["method"]: row for row in ablation_aggregate}
    full = float(ablation["branch_full_v5"]["success"])
    ablation_failures = [
        method
        for method, row in ablation.items()
        if method != "branch_full_v5" and float(row["success"]) >= full - 0.020
    ]

    branch_corrections = float(hard[branch]["corrections"])
    best_corrections = float(hard[best_hard_method]["corrections"])
    cost_failure = branch_corrections > best_corrections + 0.50 and branch_hard < best_hard + 0.030

    reasons = []
    if branch_hard < best_hard + 0.030:
        reasons.append(
            f"v5 does not beat strongest non-oracle hard-split baseline {best_hard_method} by 0.030 "
            f"(v5={branch_hard:.3f}, best={best_hard:.3f})"
        )
    if branch_combined < best_combined + 0.030:
        reasons.append(
            f"v5 does not beat strongest combined/extreme baseline {best_combined_method} by 0.030 "
            f"(v5={branch_combined:.3f}, best={best_combined:.3f})"
        )
    if branch_fixed < best_fixed - 0.030:
        reasons.append(
            f"v5 fixed-10%-false-recovery success trails {best_fixed_method} by more than 0.030 "
            f"(v5={branch_fixed:.3f}, best={best_fixed:.3f})"
        )
    if branch_stress < best_stress + 0.030:
        reasons.append(
            f"v5 loses maximum-stress gate to {best_stress_method} "
            f"(v5={branch_stress:.3f}, best={best_stress:.3f})"
        )
    if ablation_failures:
        reasons.append("ablation gate fails because " + ", ".join(ablation_failures) + " matches or beats full v5")
    if cost_failure:
        reasons.append(
            f"v5 uses more corrections than {best_hard_method} without a decisive success gain "
            f"(v5 corrections={branch_corrections:.2f}, baseline={best_corrections:.2f})"
        )

    if reasons:
        return "KILL_ARCHIVE", "; ".join(reasons)
    return "STRONG_REVISE", "all local frozen gates pass, but real-robot/public-benchmark validation is still missing"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paper 70 expanded MuJoCo language-free task recovery protocol")
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--ablation-episodes", type=int, default=6)
    parser.add_argument("--stress-episodes", type=int, default=5)
    parser.add_argument("--train-scenes", type=int, default=2200)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--splits", nargs="+", default=DEFAULT_SPLITS)
    parser.add_argument("--ablation-splits", nargs="+", default=DEFAULT_ABLATION_SPLITS)
    parser.add_argument("--stress-splits", nargs="+", default=DEFAULT_STRESS_SPLITS)
    parser.add_argument("--stress-levels", nargs="+", type=float, default=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start_time = time.time()
    results_dir = args.results_dir
    figures_dir = args.figures_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    seeds = list(range(args.seeds))
    main_splits = split_specs(args.splits)
    ablation_splits = split_specs(args.ablation_splits)
    stress_splits = split_specs(args.stress_splits)

    pack = generate_training_pack(args.train_scenes)
    write_csv(results_dir / "training_recovery_examples.csv", pack.training_rows)
    write_csv(
        results_dir / "training_summary.csv",
        [
            {
                "training_examples": str(args.train_scenes),
                "logistic_train_accuracy": f"{pack.train_scores['logistic']:.5f}",
                "ridge_train_accuracy": f"{pack.train_scores['ridge']:.5f}",
                "forest_train_accuracy": f"{pack.train_scores['forest']:.5f}",
                "hgb_train_accuracy": f"{pack.train_scores['hgb']:.5f}",
            }
        ],
    )

    main_tasks = make_tasks(METHODS, main_splits, seeds, args.episodes)
    raw_rows = run_tasks(main_tasks, pack, max(1, args.workers))
    write_csv(results_dir / "language_free_raw.csv", raw_rows)
    write_csv(results_dir / "language_free_rollouts.csv", raw_rows)
    seed_rows = build_seed_metrics(raw_rows)
    summary = build_summary(seed_rows)
    pairwise = build_pairwise(seed_rows)
    aggregate = build_aggregate_metrics(raw_rows)
    fixed_risk = build_fixed_risk_metrics(raw_rows)
    write_csv(results_dir / "raw_seed_metrics.csv", seed_rows)
    write_csv(results_dir / "metrics.csv", summary)
    write_csv(results_dir / "language_free_metrics.csv", summary)
    write_csv(results_dir / "pairwise_stats.csv", pairwise)
    write_csv(results_dir / "language_free_pairwise.csv", pairwise)
    write_csv(results_dir / "aggregate_metrics.csv", aggregate)
    write_csv(results_dir / "fixed_risk_metrics.csv", fixed_risk)

    ablation_tasks = make_tasks(ABLATION_METHODS, ablation_splits, seeds, args.ablation_episodes)
    ablation_rows = run_tasks(ablation_tasks, pack, max(1, args.workers))
    ablation_seed = build_seed_metrics(ablation_rows)
    ablation_summary = build_summary(ablation_seed)
    ablation_aggregate = build_ablation_aggregate(ablation_rows)
    write_csv(results_dir / "language_free_ablation_raw.csv", ablation_rows)
    write_csv(results_dir / "ablation_metrics.csv", ablation_summary)
    write_csv(results_dir / "language_free_ablation.csv", ablation_summary)
    write_csv(results_dir / "ablation_aggregate_metrics.csv", ablation_aggregate)

    stress_rows: List[Dict[str, str]] = []
    for level in args.stress_levels:
        stress_tasks = make_tasks(STRESS_METHODS, stress_splits, seeds, args.stress_episodes, stress_level=float(level))
        stress_rows.extend(run_tasks(stress_tasks, pack, max(1, args.workers)))
    stress_seed = build_seed_metrics(stress_rows, include_stress=True)
    stress_summary = build_summary(stress_seed, include_stress=True)
    write_csv(results_dir / "stress_sweep_raw.csv", stress_rows)
    write_csv(results_dir / "stress_sweep.csv", stress_summary)
    write_csv(figures_dir / "stress_curve_data.csv", stress_summary)

    negative_cases = summarize_negative_cases(raw_rows)
    write_csv(results_dir / "negative_cases.csv", negative_cases)

    plot_methods = [
        "logistic_goal_classifier",
        "hgb_goal_classifier",
        "conformal_risk_filter",
        "particle_belief_planner",
        "branch_aware_recovery_v5",
        "oracle_goal",
    ]
    split_order = [split.name for split in main_splits]
    plot_metric(
        summary,
        split_order,
        plot_methods,
        "mean_success_rate",
        "Language-free recovery success by split",
        figures_dir / "language_free_success_by_split.png",
    )
    plot_metric(
        summary,
        split_order,
        plot_methods,
        "mean_false_recovery_rate",
        "False recovery by split",
        figures_dir / "language_free_false_recovery_by_split.png",
    )
    plot_metric(
        summary,
        split_order,
        plot_methods,
        "mean_mean_corrections",
        "Correction burden by split",
        figures_dir / "language_free_corrections_by_split.png",
    )
    plot_ablation(ablation_aggregate, figures_dir / "language_free_ablation_success.png")
    plot_stress(stress_summary, figures_dir / "language_free_stress_sweep.png")

    decision, reason = decide(aggregate, summary, fixed_risk, ablation_aggregate, stress_summary)
    elapsed = time.time() - start_time
    combined_rows = [row for row in summary if row["split"] in {"combined_stress", "combined_extreme_stress"}]
    with (results_dir / "summary.txt").open("w", encoding="utf-8") as f:
        f.write("Paper 70 expanded MuJoCo language-free task recovery rebuild\n")
        f.write(f"Seeds: {seeds}; episodes per seed: {args.episodes}; workers: {args.workers}\n")
        f.write(f"Training scenes: {args.train_scenes}\n")
        f.write(
            f"Main eval rows: {len(raw_rows)}; ablation rows: {len(ablation_rows)}; "
            f"stress rows: {len(stress_rows)}\n"
        )
        f.write(f"Terminal decision: {decision}\n")
        f.write(f"Terminal reason: {reason}\n")
        f.write(f"Runtime seconds: {elapsed:.2f}\n\n")
        f.write("Combined/extreme summary:\n")
        for row in sorted(combined_rows, key=lambda r: (r["split"], -float(r["mean_success_rate"]))):
            f.write(
                f"- {row['split']} / {row['method']}: success={row['mean_success_rate']} "
                f"false_recovery={row['mean_false_recovery_rate']} "
                f"corrections={row['mean_mean_corrections']} confidence={row['mean_mean_final_confidence']}\n"
            )
        f.write("\nAggregate hard-split results:\n")
        for row in sorted([r for r in aggregate if r["group"] == "hard_splits"], key=lambda r: -float(r["success"])):
            f.write(
                f"- {row['method']}: success={row['success']} false_recovery={row['false_recovery']} "
                f"corrections={row['corrections']} diagnostics={row['diagnostic_steps']}\n"
            )
        f.write("\nFixed 10 percent false-recovery results:\n")
        for row in sorted([r for r in fixed_risk if r["budget"] == "0.10"], key=lambda r: -float(r["success_at_budget"])):
            f.write(
                f"- {row['method']}: success={row['success_at_budget']} coverage={row['coverage']} "
                f"false_recovery={row['false_recovery']} threshold={row['threshold']}\n"
            )
        f.write("\nAblations:\n")
        for row in sorted(ablation_aggregate, key=lambda r: -float(r["success"])):
            f.write(
                f"- {row['method']}: success={row['success']} false_recovery={row['false_recovery']} "
                f"corrections={row['corrections']}\n"
            )

    print(f"wrote Paper 70 expanded evidence to {results_dir}")
    print(f"terminal decision: {decision}")
    print(reason)


if __name__ == "__main__":
    main()
