"""Per-exercise rule engine for form error detection."""

import os
import yaml

from .angle_calculator import AngleCalculator


class ExerciseAnalyzer:
    """Analyzes exercise form and detects errors based on YAML configs."""

    def __init__(self, exercise_name, config_dir="exercises"):
        self.exercise_name = exercise_name
        self.angle_calc = AngleCalculator()
        self.config = self._load_config(exercise_name, config_dir)
        self.rep_count = 0
        self._phase = "up"
        self._prev_angles = {}

    def _load_config(self, exercise_name, config_dir):
        """Load exercise configuration from YAML file."""
        config_path = os.path.join(config_dir, f"{exercise_name}.yaml")
        if not os.path.exists(config_path):
            raise FileNotFoundError(
                f"No config found for exercise '{exercise_name}' at {config_path}"
            )
        with open(config_path, "r") as f:
            return yaml.safe_load(f)

    def analyze(self, landmarks):
        if landmarks is None:
            return [], {}, self.rep_count

        angles = self.angle_calc.compute_all_angles(landmarks)
        torso_lean = self.angle_calc.compute_torso_lean(landmarks)
        left_knee_disp, right_knee_disp = self.angle_calc.compute_knee_displacement(landmarks)

        errors = []
        rules = self.config.get("error_rules", [])

        for rule in rules:
            error = self._evaluate_rule(
                rule, angles, torso_lean, left_knee_disp, right_knee_disp, landmarks
            )
            if error:
                errors.append(error)

        self._update_rep_count(angles)
        self._prev_angles = angles

        return errors, angles, self.rep_count

    def _evaluate_rule(self, rule, angles, torso_lean, left_knee_disp,
                       right_knee_disp, landmarks):
        rule_type = rule["type"]

        if rule_type == "angle_threshold":
            return self._check_angle_threshold(rule, angles)
        elif rule_type == "knee_valgus":
            return self._check_knee_valgus(rule, left_knee_disp, right_knee_disp)
        elif rule_type == "torso_lean":
            return self._check_torso_lean(rule, torso_lean)
        elif rule_type == "depth_check":
            return self._check_depth(rule, angles)
        elif rule_type == "alignment":
            return self._check_alignment(rule, landmarks)
        return None

    def _check_angle_threshold(self, rule, angles):
        joint = rule["joint"]
        if joint not in angles:
            return None
        angle = angles[joint]
        direction = rule.get("direction", "below")
        threshold = rule["threshold"]
        triggered = False
        if direction == "below" and angle < threshold:
            triggered = True
        elif direction == "above" and angle > threshold:
            triggered = True
        if triggered:
            return {
                "type": rule.get("error_name", "angle_error"),
                "message": rule["message"],
                "severity": rule.get("severity", "warning"),
                "joint": joint, "value": angle,
            }
        return None

    def _check_knee_valgus(self, rule, left_disp, right_disp):
        threshold = rule.get("threshold", 20)
        if left_disp is not None and left_disp > threshold:
            return {"type": "knee_valgus", "message": rule["message"],
                    "severity": rule.get("severity", "danger"),
                    "joint": "left_knee", "value": left_disp}
        if right_disp is not None and right_disp > threshold:
            return {"type": "knee_valgus", "message": rule["message"],
                    "severity": rule.get("severity", "danger"),
                    "joint": "right_knee", "value": right_disp}
        return None

    def _check_torso_lean(self, rule, torso_lean):
        if torso_lean is None:
            return None
        threshold = rule.get("threshold", 45)
        if torso_lean > threshold:
            return {"type": "excessive_lean", "message": rule["message"],
                    "severity": rule.get("severity", "warning"),
                    "joint": "torso", "value": torso_lean}
        return None

    def _check_depth(self, rule, angles):
        joint = rule["joint"]
        if joint not in angles:
            return None
        min_angle = rule.get("min_angle", 90)
        if angles[joint] > min_angle:
            return {"type": "depth_insufficient", "message": rule["message"],
                    "severity": rule.get("severity", "info"),
                    "joint": joint, "value": angles[joint]}
        return None

    def _check_alignment(self, rule, landmarks):
        part_a = rule.get("part_a")
        part_b = rule.get("part_b")
        axis = rule.get("axis", "x")
        threshold = rule.get("threshold", 30)
        if part_a not in landmarks or part_b not in landmarks:
            return None
        idx = 0 if axis == "x" else 1
        offset = abs(landmarks[part_a][idx] - landmarks[part_b][idx])
        if offset > threshold:
            return {"type": "misalignment", "message": rule["message"],
                    "severity": rule.get("severity", "warning"),
                    "joint": part_a, "value": offset}
        return None

    def _update_rep_count(self, angles):
        tracking = self.config.get("rep_tracking")
        if not tracking:
            return
        joint = tracking["joint"]
        down_threshold = tracking.get("down_threshold", 100)
        up_threshold = tracking.get("up_threshold", 160)
        if joint not in angles:
            return
        angle = angles[joint]
        if self._phase == "up" and angle < down_threshold:
            self._phase = "down"
        elif self._phase == "down" and angle > up_threshold:
            self._phase = "up"
            self.rep_count += 1

    def reset(self):
        self.rep_count = 0
        self._phase = "up"
        self._prev_angles = {}
