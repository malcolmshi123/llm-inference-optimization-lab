import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

from bench.aiperf_client import normalize_result
from bench.cache_metrics import interval_summary, parse_metrics
from bench.cache_workloads import manifest_digest
from bench.filing_analysis import (
    compare_runs,
    summarize_profiles,
    summarize_session,
    validate_interval,
)
from bench.hardware import require_same_container, validate_gpu_set
from bench.plot_style import BLUE, FIGURE_STYLE, ORANGE

CACHE_RUNS = ("r1-off-long", "r1-on-long", "r2-on-long", "r2-off-long")
SCHEDULING_RUNS = (
    "r1-budget2048-long",
    "r1-budget4096-long",
    "r2-budget4096-long",
    "r2-budget2048-long",
)
PROFILE_RUNS = ("profile-off", "profile-on")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_measurements(directory):
    directory = Path(directory)
    summarize_session(directory)
    runs, hashes = {}, {}
    previous_end = None
    for name in (*CACHE_RUNS, *SCHEDULING_RUNS, *PROFILE_RUNS):
        folder = directory / name
        run = read_json(folder / "run.json")
        workload = read_json(folder / "workload.json")
        if (
            workload["sha256"] != manifest_digest(workload)
            or run["workload_sha256"] != workload["sha256"]
            or normalize_result(folder / "aiperf", workload) != run["result"]
            or read_json(folder / "result.json") != run["result"]
        ):
            raise ValueError(f"Raw results or workload differ: {name}")
        before, after = (
            parse_metrics((folder / f"{phase}.prom").read_text(encoding="utf-8"))
            for phase in ("before", "after")
        )
        validate_interval(before, after, len(workload["requests"]))
        if interval_summary(before, after) != run["invocation_metrics"]:
            raise ValueError(f"Saved server counters differ: {name}")
        enabled = name in {"r1-on-long", "r2-on-long", "profile-on"}
        budget = 4096 if "budget4096" in name else 2048
        if (
            run["server"]["prefix_caching"] is not enabled
            or run["server"]["max_num_batched_tokens"] != budget
            or run["profile"] != name.startswith("profile-")
        ):
            raise ValueError(f"Figure treatment differs from recorded settings: {name}")
        started, ended = (
            datetime.fromisoformat(run[key]) for key in ("started_at", "ended_at")
        )
        if ended < started or (previous_end is not None and started < previous_end):
            raise ValueError("Figure inputs do not follow the declared study order")
        previous_end = ended
        runs[name] = run
        hashes[name] = hashlib.sha256((folder / "run.json").read_bytes()).hexdigest()
    validate_gpu_set(list(runs.values()))
    reference = runs[CACHE_RUNS[0]]
    for run in runs.values():
        require_same_container(
            reference["server"]["runtime_gpu"], run["server"]["runtime_gpu"]
        )
        for key in (
            "client_name",
            "client_version",
            "client_protocol",
            "request_rate",
            "concurrency",
            "measurement_path",
        ):
            if reference[key] != run[key]:
                raise ValueError(f"Figure controls differ: {key}")
        if run["result"]["completed"] != reference["result"]["completed"]:
            raise ValueError("Figures require the same request count per condition")
    if (
        len({run["server"]["process_start_time_seconds"] for run in runs.values()})
        != 10
    ):
        raise ValueError("Figures require ten fresh engine processes")
    for round_name in ("r1", "r2"):
        compare_runs(
            runs[f"{round_name}-budget2048-long"],
            runs[f"{round_name}-budget4096-long"],
            "scheduling",
        )
    return {
        "runs": runs,
        "profiles": summarize_profiles(directory),
        "source_sha256": hashes,
    }


def paired_bars(axis, first, second, title, unit, decimals):
    from matplotlib.ticker import StrMethodFormatter

    for offset, values, color in ((-0.18, first, BLUE), (0.18, second, ORANGE)):
        bars = axis.bar(
            [i + offset for i in range(len(values))], values, width=0.32, color=color
        )
        axis.bar_label(
            bars,
            labels=[f"{value:,.{decimals}f}" for value in values],
            padding=5,
            fontsize=10,
            fontweight="semibold",
        )
    axis.set(
        title=title,
        ylabel=unit,
        xticks=[0, 1],
        xticklabels=["Round 1", "Round 2"],
        ylim=(0, max(*first, *second) * 1.26),
    )
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axis.grid(axis="y")


def save_figure(figure, output, name, title, metadata):
    description = json.dumps(metadata, sort_keys=True)
    figure.savefig(
        output / f"{name}.svg",
        metadata={"Title": title, "Description": description, "Date": None},
    )
    svg = output / f"{name}.svg"
    svg.write_text(
        "\n".join(
            line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()
        )
        + "\n",
        encoding="utf-8",
    )
    figure.savefig(
        output / f"{name}.png",
        dpi=160,
        metadata={"Title": title, "Description": description},
    )


def generate_figures(directory, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    data = load_measurements(directory)
    runs = data["runs"]
    metadata = {
        "study": Path(directory).as_posix(),
        "source_sha256": data["source_sha256"],
        "measurements": {
            name: {
                key: run["result"][key]
                for key in (
                    "median_ttft_ms",
                    "median_e2el_ms",
                    "output_throughput",
                    "completed",
                    "total_output_tokens",
                )
            }
            for name, run in runs.items()
        },
        "profiling": data["profiles"],
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    def frame(title, labels):
        figure, axes = plt.subplots(1, 2, figsize=(12, 5.25))
        figure.suptitle(title, x=0.045, y=0.975, ha="left")
        figure.legend(
            handles=[
                Patch(color=color, label=label)
                for label, color in zip(labels, (BLUE, ORANGE))
            ],
            loc="upper left",
            bbox_to_anchor=(0.075, 0.92),
            ncol=2,
            fontsize=11,
        )
        figure.subplots_adjust(
            left=0.09, right=0.98, bottom=0.15, top=0.76, wspace=0.34
        )
        return figure, axes

    with plt.rc_context({**FIGURE_STYLE, "svg.hashsalt": "filing-study"}):
        for name, title, metrics in (
            (
                "01_cache_latency",
                "Prefix caching: first-token and full-response latency",
                (
                    ("median_ttft_ms", "Median time to first token", "Milliseconds", 1),
                    (
                        "median_e2el_ms",
                        "Median full-response latency",
                        "Milliseconds",
                        1,
                    ),
                ),
            ),
            (
                "02_cache_reuse",
                "Prefix caching: throughput and token reuse",
                (
                    ("output_throughput", "Output throughput", "Tokens / second", 2),
                    (
                        "new_prefill_tokens",
                        "Newly computed prefill tokens",
                        "Tokens",
                        0,
                    ),
                ),
            ),
            (
                "03_scheduling_budget",
                "Scheduling budget: latency and throughput",
                (
                    ("median_ttft_ms", "Median time to first token", "Milliseconds", 1),
                    ("output_throughput", "Output throughput", "Tokens / second", 2),
                ),
            ),
        ):
            scheduling = name == "03_scheduling_budget"
            labels = (
                ("2048-token budget", "4096-token budget")
                if scheduling
                else ("Cache off", "Cache on")
            )
            figure, axes = frame(title, labels)
            for axis, (metric, panel_title, unit, decimals) in zip(axes, metrics):
                first, second = [], []
                for round_name in ("r1", "r2"):
                    pair = (
                        (
                            f"{round_name}-budget2048-long",
                            f"{round_name}-budget4096-long",
                        )
                        if scheduling
                        else (f"{round_name}-off-long", f"{round_name}-on-long")
                    )
                    source = (
                        "invocation_metrics"
                        if metric == "new_prefill_tokens"
                        else "result"
                    )
                    first.append(runs[pair[0]][source][metric])
                    second.append(runs[pair[1]][source][metric])
                paired_bars(axis, first, second, panel_title, unit, decimals)
            save_figure(figure, output, name, title, metadata)
            plt.close(figure)

        title = "GPU diagnostic: kernel duration and call count"
        figure, axes = frame(title, ("Cache off", "Cache on"))
        captures = data["profiles"]["captures"]
        for axis, key, panel_title, unit, decimals in zip(
            axes,
            ("summed_kernel_ms", "kernel_count"),
            ("Summed GPU kernel duration", "GPU kernel calls"),
            ("Milliseconds", "Calls"),
            (1, 0),
        ):
            values = [captures[suffix][key] for suffix in ("off", "on")]
            bars = axis.bar([0, 1], values, width=0.52, color=[BLUE, ORANGE])
            axis.bar_label(
                bars,
                labels=[f"{v:,.{decimals}f}" for v in values],
                padding=5,
                fontsize=11,
                fontweight="semibold",
            )
            axis.set(
                title=panel_title,
                ylabel=unit,
                xticks=[0, 1],
                xticklabels=["Cache off", "Cache on"],
                ylim=(0, max(values) * 1.26),
            )
            axis.grid(axis="y")
        save_figure(figure, output, "04_gpu_diagnostic", title, metadata)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(
        description="Revalidate the A10 filing study and regenerate README figures without inference."
    )
    parser.add_argument(
        "--run-dir", type=Path, default=Path("inference-runs/filings/a10-study-01")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    generate_figures(args.run_dir, args.output_dir)


if __name__ == "__main__":
    main()
