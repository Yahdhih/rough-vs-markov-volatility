# Rough or Markov?

What a wrong volatility model costs in calibration and in extrapolation.

- A two-factor Markov model fits four synthetic markets within **0.29** volatility points.
- When the market is rough, it misses unseen one- and two-week smiles by **0.89** points, against 0.21 for the right model: a good fit does not identify the model.
- **Limits**: All markets are synthetic. The study does not say which model real markets follow.
- Paper: [`paper/paper.pdf`](paper/paper.pdf)

## Run
Measured on a MacBook Air M2 (8 GB), December 2026. Python 3.12, `pip install numpy matplotlib scipy mlx`.
```bash
cd src
python check.py         # noise and grid errors
python study.py rough   # one market: rough, path, one or two
python figs.py          # figures and tables, from results/
```
Raw measurements are in `results/`.
