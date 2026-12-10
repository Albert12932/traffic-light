"""Кривые обучения, замеры времени и выбор чекпойнта для отчета."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

import traffic_light as model

QMAX = 5
VALIDATION_SEED = 91
CHECKPOINT_SEEDS = (44, 101, 202, 303, 404)


def make_arrivals(seed):
    return np.random.default_rng(seed).poisson(
        model.FLOW, (model.HORIZON, model.TEST_EPISODES, 2)
    )


def learning_curves(output, validation, red_limits):
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), layout="constrained")
    timer = model.evaluate(None, QMAX, validation)
    for ax, metric, value in zip(axes, ("Очередь, машин", "Ожидание, тактов"), timer):
        ax.axhline(value, label="Таймер", color="#64748b", linestyle="--")
        ax.set(xlabel="Эпизоды обучения", ylabel=metric)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    for neural, label, color in (
        (False, "Q-таблица", "#007f78"), (True, "Сеть с пределом красного", "#a94c1c")
    ):
        points = []
        limit = red_limits if neural else None

        def measure(episode, policy):
            points.append((episode, *model.evaluate(policy, QMAX, validation, max_red=limit)))

        model.train(QMAX, neural, model.TRAIN_SEED, on_batch_end=measure)
        episodes, queue, wait = np.asarray(points).T
        for ax, values in zip(axes, (queue, wait)):
            ax.plot(episodes, values, label=label, color=color, linewidth=1.8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(output / "learning_curves.png", dpi=180, facecolor="white")
    plt.close(fig)


def choose_checkpoint(output, validation, test, red_limits):
    scores = []
    with TemporaryDirectory() as temp_dir:
        for seed in CHECKPOINT_SEEDS:
            path = Path(temp_dir) / f"{seed}.npz"
            policy = model.train(QMAX, True, seed, checkpoint_path=path)
            metrics = model.evaluate(policy, QMAX, validation, max_red=red_limits)
            scores.append((seed, *metrics))
        best_seed = min(scores, key=lambda score: score[1])[0]
        checkpoint = output / "neural_qmax5.npz"
        shutil.copyfile(Path(temp_dir) / f"{best_seed}.npz", checkpoint)

    qmax, policy = model.load_neural_checkpoint(checkpoint)
    return {
        "validation": scores, "best_seed": best_seed, "size_bytes": checkpoint.stat().st_size,
        "test_guarded": model.evaluate(policy, qmax, test, max_red=red_limits),
        "test_raw": model.evaluate(policy, qmax, test),
    }


def benchmark(test, red_limits):
    results = {}
    for name, neural in (("timer", None), ("table", False), ("network", True)):
        policy, train_seconds = None, []
        if neural is not None:
            for _ in range(3):
                start = perf_counter()
                policy = model.train(QMAX, neural, model.TRAIN_SEED)
                train_seconds.append(perf_counter() - start)
        test_seconds = []
        for _ in range(5):
            start = perf_counter()
            model.evaluate(policy, QMAX, test, max_red=red_limits if neural else None)
            test_seconds.append(perf_counter() - start)
        if neural is True:
            network = model.NeuralAgent(QMAX, np.random.default_rng(0))
            learned_bytes = sum(weight.nbytes for weight in network.parameters)
        elif neural is False:
            learned_bytes = 2 * (QMAX + 1) ** 2 * 2 * np.dtype(float).itemsize
        else:
            learned_bytes = 0
        results[name] = {
            "train_seconds": float(np.median(train_seconds)) if train_seconds else None,
            "test_seconds": float(np.median(test_seconds)),
            "learned_bytes": learned_bytes,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    output = parser.parse_args().output_dir
    output.mkdir(parents=True, exist_ok=True)

    validation, test = make_arrivals(VALIDATION_SEED), make_arrivals(model.TEST_SEED)
    red_limits = model.max_red_for_flow(model.FLOW, model.CAPACITY)
    learning_curves(output, validation, red_limits)
    results = {
        "checkpoint": choose_checkpoint(output, validation, test, red_limits),
        "benchmark": benchmark(test, red_limits),
    }
    (output / "report_metrics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
