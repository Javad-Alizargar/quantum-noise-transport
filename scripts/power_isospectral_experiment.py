"""Plan a four-arm hardware experiment for two signed capture contrasts."""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
import csv
import math


PROJECT = Path(__file__).resolve().parents[1]
WITNESS = PROJECT / "results/matched_spectral_transfer/witness/capture_witnesses.csv"
DESIGNED = PROJECT / "results/strong_witness/design/finite_noise_validation.csv"


@dataclass(frozen=True)
class Contrast:
    control: float
    test: float

    def __post_init__(self):
        if not (0 < self.control < 1 and 0 < self.test < 1 and self.control != self.test):
            raise ValueError("Capture probabilities must be distinct and strictly between zero and one.")

    @property
    def magnitude(self):
        return abs(self.test - self.control)

    @property
    def variance_sum(self):
        return self.control * (1 - self.control) + self.test * (1 - self.test)


NORMAL = NormalDist()


def critical_values(alpha, joint_power):
    """Guarantee the requested joint power using a union bound on failures."""
    if not (0 < alpha < 0.5 and 0.5 < joint_power < 1):
        raise ValueError("Expected one-sided alpha below one half and joint power above one half.")
    marginal_power = (1 + joint_power) / 2
    return NORMAL.inv_cdf(1 - alpha), NORMAL.inv_cdf(marginal_power), marginal_power


def per_arm_shots(contrast, alpha, joint_power, guard_fraction):
    """Large-sample score planning with the same allocation within each pair."""
    if not 0 <= guard_fraction < 1:
        raise ValueError("Expected a bias guard fraction in [0, 1).")
    z_alpha, z_power, _ = critical_values(alpha, joint_power)
    midpoint = (contrast.test + contrast.control) / 2
    guard = contrast.magnitude * guard_fraction
    null_sum = 2 * midpoint * (1 - midpoint) - guard ** 2 / 2
    numerator = (z_alpha * math.sqrt(null_sum) + z_power * math.sqrt(contrast.variance_sum)) ** 2
    return math.ceil(numerator / (contrast.magnitude - guard) ** 2)


def per_arm_cluster_plan(contrast, alpha, joint_power, shots_per_block, seed_sd, guard_fraction):
    """Conservative normal planning for independent, paired waveform blocks."""
    if shots_per_block < 2 or seed_sd < 0 or not 0 <= guard_fraction < 1:
        raise ValueError("Expected at least two outcomes per arm within a block, positive variance and a valid guard.")
    z_alpha, z_power, _ = critical_values(alpha, joint_power)
    guard = contrast.magnitude * guard_fraction
    # A bounded capture score has variance at most 1/4 in each arm.
    block_variance = seed_sd ** 2 + 0.5 / shots_per_block
    blocks = math.ceil((z_alpha + z_power) ** 2 * block_variance / (contrast.magnitude - guard) ** 2)
    return blocks, blocks * shots_per_block


def load_witness(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = {
            row["network"]: row
            for row in csv.DictReader(stream)
            if row["control"] == "centroid" and float(row["noise_rms"]) == 0.35
        }
    return tuple(
        Contrast(float(rows[network]["control_capture"]), float(rows[network]["fmo_capture"]))
        for network in ("original", "rotated")
    )


def load_designed(path):
    """Turn the locked numerical witness and its sampling bounds into scenarios."""
    by_rms = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            by_rms.setdefault(float(row["rms"]), {})[row["network"]] = row
    scenarios = {}
    for rms, rows in sorted(by_rms.items()):
        original, rotated = rows["original"], rows["rotated"]
        control = (float(original["control_capture"]), float(rotated["control_capture"]))
        point = (float(original["mean_pp"]), float(rotated["mean_pp"]))
        nearer_zero = (float(original["mc_lo_pp"]), float(rotated["mc_hi_pp"]))
        for name, effects in (("point", point), ("nearer_zero_mc_limits", nearer_zero)):
            if effects[0] > 0 > effects[1]:
                scenarios[f"designed_rms_{rms:g}_{name}"] = tuple(
                    Contrast(base, base + effect / 100) for base, effect in zip(control, effects)
                )
    return scenarios


def scenario_rows(witness_path, designed_path, alpha, joint_power, custom, controls):
    witness = load_witness(witness_path)
    scenarios = {"archived_fmo_witness": witness}
    for magnitude_pp in (0.10, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0):
        half = magnitude_pp / 200
        scenarios[f"balanced_{magnitude_pp:g}_pp"] = (
            Contrast(0.5 - half, 0.5 + half),
            Contrast(0.5 + half, 0.5 - half),
        )
    if designed_path.is_file():
        scenarios.update(load_designed(designed_path))
    if custom is not None:
        if custom[0] <= 0 or custom[1] >= 0:
            raise ValueError("Give a positive and a negative signed effect in percentage points.")
        scenarios["new_design"] = tuple(
            Contrast(control, control + delta / 100) for delta, control in zip(custom, controls)
        )

    rows, blocks = [], []
    _, _, marginal_power = critical_values(alpha, joint_power)
    for case, pair in scenarios.items():
        for guard in (0.0, 0.2):
            sizes = [per_arm_shots(c, alpha, joint_power, guard) for c in pair]
            rows.append({
                "scenario": case,
                "positive_contrast_pp": 100 * (pair[0].test - pair[0].control),
                "negative_contrast_pp": 100 * (pair[1].test - pair[1].control),
                "positive_control_capture_probability": pair[0].control,
                "negative_control_capture_probability": pair[1].control,
                "alpha_each_directional_test": alpha,
                "target_joint_power_lower_bound": joint_power,
                "target_power_per_contrast": marginal_power,
                "bias_guard_fraction_of_assumed_contrast": guard,
                "shots_each_positive_arm": sizes[0],
                "shots_each_negative_arm": sizes[1],
                "total_pair_specific_balanced_shots": 2 * sum(sizes),
                "total_if_all_four_arms_balanced": 4 * max(sizes),
            })

        for shots in (64, 256):
            for seed_sd in (0.0, 0.01, 0.03):
                for guard in (0.0, 0.2):
                    # Use common blocks across all arms and the larger
                    # contrast-specific requirement to keep balancing simple.
                    counts = [
                        per_arm_cluster_plan(c, alpha, joint_power, shots, seed_sd, guard)
                        for c in pair
                    ]
                    blocks.append({
                        "scenario": case,
                        "shots_per_arm_per_block": shots,
                        "waveform_block_contrast_sd_pp": 100 * seed_sd,
                        "bias_guard_fraction": guard,
                        "blocks_needed_by_positive_contrast": counts[0][0],
                        "blocks_needed_by_negative_contrast": counts[1][0],
                        "independent_blocks_all_four_arms": max(count[0] for count in counts),
                        "total_four_arm_shots": 4 * max(count[1] for count in counts),
                    })
    return rows, blocks


def self_checks():
    unit_effect = Contrast(0.495, 0.505)
    n = per_arm_shots(unit_effect, 0.05, 0.8, 0)
    assert n == 42818
    assert per_arm_shots(unit_effect, 0.05, 0.8, 0.2) > n
    assert per_arm_cluster_plan(unit_effect, 0.05, 0.8, 256, 0.03, 0)[0] > (
        per_arm_cluster_plan(unit_effect, 0.05, 0.8, 256, 0, 0)[0]
    )
    assert per_arm_shots(Contrast(0.505, 0.495), 0.05, 0.8, 0) == n


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--witness", type=Path, default=WITNESS)
    parser.add_argument("--designed-validation", type=Path, default=DESIGNED)
    parser.add_argument("--out", type=Path, default=PROJECT / "results/strong_witness/hardware")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--joint-power", type=float, default=0.8)
    parser.add_argument("--contrast-pp", type=float, nargs=2, metavar=("POSITIVE", "NEGATIVE"))
    parser.add_argument("--control-probability", type=float, nargs=2, default=[0.5, 0.5])
    args = parser.parse_args()
    self_checks()
    rows, blocks = scenario_rows(
        args.witness, args.designed_validation, args.alpha, args.joint_power,
        args.contrast_pp, args.control_probability
    )
    args.out.mkdir(parents=True, exist_ok=True)
    write_table(args.out / "independent_shot_budget.csv", rows)
    write_table(args.out / "interleaved_waveform_budget.csv", blocks)
    for row in rows:
        if row["bias_guard_fraction_of_assumed_contrast"] == 0:
            print(f"{row['scenario']}: {row['total_pair_specific_balanced_shots']:,} ideal shots")


if __name__ == "__main__":
    main()
