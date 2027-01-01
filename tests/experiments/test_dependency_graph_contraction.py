from browsergym.experiments.benchmark import Benchmark, HighLevelActionSetArgs
from browsergym.experiments.benchmark.metadata.utils import (
    build_full_task_dependency_graph_from_metadata,
    extract_sparse_task_dependency_graph_from_subset,
    task_metadata,
)
from browsergym.experiments.benchmark.utils import make_env_args_list_from_fixed_seeds


def test_contraction_deduplicates_parallel_paths():
    parents = {
        "A": [],
        "B": ["A"],
        "C": ["A"],
        "D": ["B", "C", "A"],
    }

    sub_parents, sub_children = extract_sparse_task_dependency_graph_from_subset(
        task_subset=["A", "D"],
        parents=parents,
        return_children=True,
    )

    assert sub_parents == {"A": [], "D": ["A"]}
    assert sub_children == {"A": ["D"], "D": []}


def test_contraction_deduplicates_regardless_of_iteration_order():
    parents = {
        "D": ["B", "C", "A"],
        "C": ["A"],
        "B": ["A"],
        "A": [],
    }

    sub_parents, sub_children = extract_sparse_task_dependency_graph_from_subset(
        task_subset=["A", "D"],
        parents=parents,
        return_children=True,
    )

    assert sub_parents == {"A": [], "D": ["A"]}
    assert sub_children == {"A": ["D"], "D": []}


def test_webarena_subset_deduplicates_task_and_run_dependencies():
    subset = [
        "webarena.410",
        "webarena.533",
        "webarena.537",
        "webarena.552",
        "webarena.562",
    ]
    full_parents = build_full_task_dependency_graph_from_metadata(task_metadata("webarena"))

    sub_parents, sub_children = extract_sparse_task_dependency_graph_from_subset(
        task_subset=subset,
        parents=full_parents,
        return_children=True,
    )

    assert sub_parents["webarena.562"] == ["webarena.552"]
    assert sub_children["webarena.552"] == ["webarena.562"]

    # Single-seed run dependency graph should list webarena.552's run once
    benchmark = Benchmark(
        name="webarena_dep_test",
        high_level_action_set_args=HighLevelActionSetArgs(subsets=["webarena"]),
        is_multi_tab=True,
        supports_parallel_seeds=True,
        backends=["webarena"],
        env_args_list=make_env_args_list_from_fixed_seeds(
            task_list=subset,
            max_steps=30,
            fixed_seeds=[0],
        ),
        task_metadata=task_metadata("webarena"),
    )
    run_deps = benchmark.dependency_graphs_over_env_args()
    assert run_deps == [{0: [], 1: [], 2: [1], 3: [2, 0], 4: [3]}]

    # Multi-seed run dependency graph should not duplicate any parent run index
    multi_seed_benchmark = Benchmark(
        name="webarena_dep_test_multi",
        high_level_action_set_args=HighLevelActionSetArgs(subsets=["webarena"]),
        is_multi_tab=True,
        supports_parallel_seeds=True,
        backends=["webarena"],
        env_args_list=make_env_args_list_from_fixed_seeds(
            task_list=subset,
            max_steps=30,
            fixed_seeds=[0, 1],
        ),
        task_metadata=task_metadata("webarena"),
    )
    multi_run_deps = multi_seed_benchmark.dependency_graphs_over_env_args()
    for run_idx, parent_runs in multi_run_deps[0].items():
        assert len(parent_runs) == len(set(parent_runs)), (run_idx, parent_runs)
