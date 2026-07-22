import csv
import json

from train.plot_training_results import plot_run


def test_plot_run_writes_svg_and_index(tmp_path):
    metrics_path = tmp_path / "metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "episode",
                "reward",
                "baseline",
                "validation_reward",
                "rate_avg_mean",
                "sensing_avg",
                "queue_mean",
                "queue_max",
                "arrivals_sum",
                "served_sum",
                "dropped_sum",
                "tau_sw",
                "e_sw",
                "duration",
                "candidate_kind",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "episode": 1,
                "reward": 0.1,
                "baseline": 0.0,
                "validation_reward": 0.2,
                "rate_avg_mean": 10.0,
                "sensing_avg": 0.01,
                "queue_mean": 2.0,
                "queue_max": 3.0,
                "arrivals_sum": 4.0,
                "served_sum": 1.0,
                "dropped_sum": 0.0,
                "tau_sw": 0.0,
                "e_sw": 0.0,
                "duration": 2,
                "candidate_kind": "greedy",
            }
        )
    (tmp_path / "summary.json").write_text(
        json.dumps({"episodes": 1, "best_validation_reward": 0.2}),
        encoding="utf-8",
    )

    outputs = plot_run(tmp_path, smooth_window=1)

    names = {path.name for path in outputs}
    assert "reward.svg" in names
    assert "queue.svg" in names
    assert "layer1_exploration.svg" in names
    assert "index.html" in names
    assert (tmp_path / "plots" / "index.html").exists()
