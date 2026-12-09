"""Run the teaching notebook and refresh the lab's offline data.

From the repository root, run: python 5_nn/build_html_data.py
Use the same Python environment as 5_teach_nn.ipynb.
"""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from unittest.mock import patch

import matplotlib
import numpy as np
import pandas as pd

LESSON_DIR = Path(__file__).resolve().parent
NOTEBOOK = LESSON_DIR / "5_teach_nn.ipynb"
PAGE = LESSON_DIR / "nn_regression_lab.html"
DATA = LESSON_DIR / "html_data.json"
DATA_MARKER = '<script id="nn-data" type="application/json">'


def run_notebook():
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    scope = {"__name__": "__main__", "__file__": str(NOTEBOOK)}
    with redirect_stdout(io.StringIO()), patch("IPython.display.display"), patch.object(
        plt, "show", side_effect=lambda: plt.close("all")
    ):
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                exec(compile(source, f"{NOTEBOOK.name}:{cell['id']}", "exec"), scope)
    return scope


def scores_by_rating(scores, predictions):
    values = pd.Series(predictions.ravel()).groupby(scores.ravel()).mean()
    return {"rating": values.index.tolist(), "mean": values.tolist()}


def sample_rows(scope):
    wine, features = scope["wine"], scope["wine_features"]
    rows = scope["test_rows"]
    # The first sample matches the notebook; the rest span the held-out rows.
    positions = np.linspace(0, len(rows) - 1, 8, dtype=int)
    return [
        {
            "row": int(row) + 1,
            "features": wine.loc[row, features].to_dict(),
            "rating": int(wine.loc[row, "quality"]),
            "prediction": {
                name: values[position] for name, values in scope["test_predictions"].items()
            },
        }
        for position, row in zip(positions, rows[positions])
    ]


def wine_data(scope):
    splits = {"train": "train_rows", "val": "val_rows", "test": "test_rows"}
    rating = scope["wine_y_raw"].ravel().astype(int)
    return {
        "features": scope["wine_features"],
        "rating": sorted(set(rating.tolist())),
        "counts": {name: len(scope[key]) for name, key in splits.items()},
        "distribution": {
            name: np.bincount(rating[scope[key]], minlength=11).tolist()
            for name, key in splits.items()
        },
        "train": scope["x_train"].tolist(),
        "val": scope["x_val"].tolist(),
        "y_train": scope["y_train"].ravel().tolist(),
        "y_val": scope["y_val"].ravel().tolist(),
        "samples": sample_rows(scope),
    }


def grid_data(scope):
    width_candidates = scope["width_candidates"]
    rate_candidates = scope["rate_candidates"]
    rows = []
    for width in width_candidates:
        initial = scope["init_params"](
            width, input_dim=len(scope["wine_features"]), seed=scope["SEED"]
        )
        for rate in rate_candidates:
            params, _, _ = scope["fit_numpy"](
                scope["x_train"], scope["y_train"], initial,
                learning_rate=rate, steps=scope["TRAIN_STEPS"],
            )
            prediction, _ = scope["forward_numpy"](scope["x_val"], params)
            rows.append({
                "width": width,
                "rate": rate,
                "val_rmse": float(np.sqrt(2 * scope["half_mse"](prediction, scope["y_val"]))),
                "validation": scores_by_rating(scope["y_val"], prediction),
            })
    best = min(rows, key=lambda row: row["val_rmse"])
    assert best["width"] == scope["best_width"] and best["rate"] == scope["best_rate"]
    return {"widths": width_candidates, "rates": rate_candidates, "rows": rows, "best": best}


def final_data(scope):
    losses = scope["framework_histories"]
    steps = list(range(0, scope["TRAIN_STEPS"], 10))
    steps.append(scope["TRAIN_STEPS"] - 1)
    return {
        "width": scope["best_width"],
        "rate": scope["best_rate"],
        "steps": scope["TRAIN_STEPS"],
        "loss_steps": steps,
        "losses": {name: [values[i] for i in steps] for name, values in losses.items()},
        "scores": scope["test_results"].rename(columns={"R²": "R2"}).to_dict("index"),
        "parity": scope["parity_table"].to_dict("index"),
        "profile": {
            "alcohol": scope["alcohol_grid"].tolist(),
            "numpy": scope["profile_prediction"].tolist(),
            "linear": scope["profile_linear"].tolist(),
        },
    }


def concrete_data(scope):
    features = scope["feature_columns"]
    raw = scope["x_concrete"]
    train, test = scope["concrete_train_rows"], scope["concrete_test_rows"]
    frame = pd.DataFrame(raw[train], columns=features)
    numpy_model, linear = scope["concrete_numpy"], scope["concrete_linear"]
    model_names = {
        "Linear regression": "linear", "NumPy MLP": "NumPy",
        "scikit-learn MLP": "sklearn", "PyTorch MLP": "PyTorch",
    }
    predictions = {
        model_names[name]: values.tolist()
        for name, values in scope["concrete_predictions"].items()
    }
    results = scope["concrete_results"].rename(index=model_names, columns={"R²": "R2"})
    return {
        "features": features,
        "x_mean": scope["concrete_x_scaler"].mean_.tolist(),
        "x_std": scope["concrete_x_scaler"].scale_.tolist(),
        "y_mean": scope["concrete_y_scaler"].mean_.item(),
        "y_std": scope["concrete_y_scaler"].scale_.item(),
        "numpy": {"params": [value.ravel().tolist() for value in numpy_model.params_]},
        "linear": {"coef": linear.coef_.tolist(), "intercept": linear.intercept_},
        "test_y": scope["y_concrete_test"].tolist(),
        "pred": predictions,
        "scores": results.to_dict("index"),
        "max_gap": float(np.max(np.abs(
            scope["concrete_predictions"]["NumPy MLP"] - scope["concrete_predictions"]["scikit-learn MLP"]
        ))),
        "median_recipe": frame.median().to_dict(),
        "range": {name: frame[name].quantile([0.02, 0.98]).tolist() for name in features},
        "samples": [
            {"recipe": dict(zip(features, raw[row].tolist())), "measured": scope["y_concrete"][row].item()}
            for row in test[::max(1, len(test) // 6)][:6]
        ],
    }


def main():
    page = PAGE.read_text(encoding="utf-8")
    start = page.index(DATA_MARKER) + len(DATA_MARKER)
    end = page.index("</script>", start)
    scope = run_notebook()

    toy_params = scope["toy_params"]
    gradients, numeric = scope["toy_grads"], scope["toy_numerical_grads"]
    width = scope["DEMO_WIDTH"]
    payload = json.dumps({
        "data": wine_data(scope),
        "toy": {
            "x": scope["toy_x"].item(),
            "y": scope["toy_y"].item(),
            "pred": scope["toy_pred"].item(),
            "params": [value.ravel().tolist() for value in toy_params],
            "shapes": [value.shape for value in toy_params],
            "grads": [value.ravel().tolist() for value in gradients],
            "numeric": [value.ravel().tolist() for value in numeric],
            "max_abs_rel_error": float(max(
                np.abs(a - b).max() / max(np.abs(a).max(), 1e-12) for a, b in zip(gradients, numeric)
            )),
        },
        "inits": {
            str(w): [value.ravel().tolist() for value in scope["init_params"](
                w, input_dim=len(scope["wine_features"]), seed=scope["SEED"]
            )]
            for w in scope["width_candidates"]
        },
        "demo": {
            "width": width,
            "rate": scope["DEMO_RATE"],
            "validation": {name: values[2][1][-1] for name, values in scope["activation_runs"].items()},
        },
        "grid": grid_data(scope),
        "final": final_data(scope),
        "concrete": concrete_data(scope),
    }, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    DATA.write_text(payload, encoding="utf-8")
    PAGE.write_text(page[:start] + payload + page[end:], encoding="utf-8")
    print(f"Updated {PAGE.name} and {DATA.name} from {NOTEBOOK.name}.")


if __name__ == "__main__":
    main()
