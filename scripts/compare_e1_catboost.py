"""Fixed CatBoost replacement for the 165k branch of the 45/45/10 blend."""

CATBOOST_PARAMETERS = {
    "loss_function": "MultiClass",
    "iterations": 500,
    "learning_rate": 0.03,
    "depth": 5,
    "grow_policy": "SymmetricTree",
    "boosting_type": "Plain",
    "bootstrap_type": "No",
    "rsm": 0.8,
    "l2_leaf_reg": 1.0,
    "task_type": "CPU",
    "allow_writing_files": False,
    "verbose": False,
    "use_best_model": False,
}


def build_catboost_classifier(*, seed, threads):
    from catboost import CatBoostClassifier

    return CatBoostClassifier(**CATBOOST_PARAMETERS, random_seed=seed, thread_count=threads)
