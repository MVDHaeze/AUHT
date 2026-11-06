
import matplotlib.pyplot as plt
import numpy as np
from auht.simulate import Result


def plot_pe(result: Result):
    """Plot the prediction error and model selection criteria for a given simulation result."""
    TO_PLOT = [
        (r'$\mathrm{PE}(\widehat{\mathbf{v}}_{\mathrm{O}_\kappa})$',
         result.prediction_error["mse_on_oracle"], 'black'),
        (r'$\mathrm{PE}(\widehat{\mathbf{v}}_\kappa)$',
         result.prediction_error["mse_on_truth"], 'red'),
        (r'$\Lambda(\widehat{\mathbf{v}}_\kappa)$',
         result.info_criterion["cpnu"], 'green'),
        (r'$\mathrm{GCV}(\widehat{\mathbf{v}}_\kappa)$',
         result.info_criterion["gcv"] - np.ones(result.sim["n"] - 1), 'tab:purple'),
        ('Naive $C_p$', result.info_criterion["cpk"], 'black'),
        *([('CV', result.info_criterion["cv_half"], 'blue')] if result.sim["method"] == "c2f"
            else [('CV (mirror)', result.info_criterion["cv_half"] - np.ones(result.rt_sizes_kappa[-1]), 'blue')]),  # adjust the CV for c2f to be comparable to the other criteria
        *([('CV (refit)', result.info_criterion["cv_refit"] - np.ones(result.rt_sizes_kappa[-1]), 'lightblue')] if result.sim["method"] == "f2c"  # adjust the CV refit for f2c to be comparable to the other criteria
            else []  # don't exist for c2f
          ),
    ]

    plt.figure(figsize=(10, 8))
    seen = set()
    for label, values, color in TO_PLOT:
        if values is result.prediction_error["mse_on_oracle"]:
            plt.plot(
                result.rt_sizes_kappa, values,
                label=label,
                color=color,
                marker='o',
                markevery=int(result.sim["n"] / 50),
                markerfacecolor='white',
                markeredgecolor=color
            )
        else:
            plt.plot(result.rt_sizes_kappa, values, label=label, color=color)

    plt.legend()
    plt.xlabel("model size $\\kappa$")
    plt.ylim(bottom=-0.3, top=2)
    plt.show()
    return plt.gca()


def plot_selection(result: Result, criterion: str):
    """Plot the selected fit against the truth and observations for a given simulation result."""

    figure = plt.figure(figsize=(10, 4))
    plt.plot(
        result.sim["x"], result.sim["y"], color="0.7", linewidth=0.8, label="observations"
    )
    plt.plot(result.sim["x"], result.sim["mu"], "r", linewidth=2, label="truth")
    plt.plot(
        result.sim["x"],
        result.selected_fit[criterion],
        color="navy",
        linewidth=1.5,
        label=f"selected fit size: ({result.selected_size[criterion]} pieces)",
    )
    plt.title(f"{result.sim['method'].upper()} AUHT selection")
    plt.legend()
    plt.grid(alpha=0.2)

    plt.show()
    return plt.gca()
