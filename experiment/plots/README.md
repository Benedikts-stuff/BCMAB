# Thesis figures

Figures as used in the thesis, kept unchanged. Each shows the mean cumulative regret over the
normalized spent budget (left, with 95% error bars) and the distribution of the final regret per
run (right). The file names were assigned by hand and are not fully consistent; the table lists
what each file contains (algorithms taken from the figure legends). "Greedy (5)" stands for GP First,
Linear ε-First, Linear ε-Greedy, Linear b-Greedy and Neural b-Greedy; these figures predate GP
b-Greedy and EXP4 in the greedy family.

| File | Setting | Algorithms |
|---|---|---|
| `combined_plot_facebook_greedy.pdf` | Facebook | greedy (5); no matching log in `experiment/logs` |
| `combined_plot_facebook_thompson.pdf` | Facebook | Thompson-sampling family |
| `combined_plot_facebook_ucb.pdf`, `plot_facebook_ucb.pdf` | Facebook | UCB family |
| `combined_plot_linear_greedy.pdf` | linear | greedy (5) |
| `combined_plot_linear_greedy_ecp4.pdf` | linear | greedy (5) and EXP4 |
| `combined_plot_ucb_linear.pdf`, `plot_linear_ucb.pdf` | linear | UCB family |
| `combined_plot_thompson_linear.pdf` | linear | Thompson-sampling family |
| `combined_plot_linear_exp4.pdf` | linear | EXP4 with its experts and baselines (EXP4 family) |
| `combined_plot_linear_bernoulli_{greedy,thompson,ucb}.pdf`, `plot_linear_bernoulli_ucb.pdf` | linear, Bernoulli feedback | greedy (5) / Thompson-sampling / UCB family |
| `combined_plot_linear_beta_greedy.pdf` | linear, Beta(0.5, 0.5) weights | greedy (5) |
| `combined_plot_ucb_beta_linear.pdf`, `plot_linear_beta_ucb.pdf` | linear, Beta(0.5, 0.5) weights | UCB family |
| `combined_plot_thompson_beta_linear.pdf` | linear, Beta(0.5, 0.5) weights | Thompson-sampling family |
| `combined_plot_linear_beta_bernoulli_{greedy,thompson,ucb}.pdf`, `plot_linear_beta_bernoulli_ucb.pdf` | linear, Beta(0.5, 0.5) weights, Bernoulli feedback | greedy (5) / Thompson-sampling / UCB family |
| `combined_plot_ucb_non_linear.pdf`, `plot_non_linear_ucb.pdf` | non-linear | UCB family |
| `combined_plot_thompson_non_linear.pdf` | non-linear | Thompson-sampling family |
| `combined_plot_non_linear_exp4.pdf` | non-linear | EXP4 family |
| `combined_plot_non_linear_greedy.pdf` | non-linear (by name) | only Lin ω-UCB and m-LinUCB Xia |
| `combined_plot_linear_{greedy,thompson,ucb}_adversarial.pdf` | adversarial (by name) | greedy (5) / Thompson-sampling / UCB family |

New runs of `python -m experiment.run_experiments` write their figures to
`outputs/experiments/plots/combined_plot_<setting>_<family>.pdf` instead of this folder.
