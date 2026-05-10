# gp-kepler-from-scratch

A quasi-periodic Gaussian Process built **from scratch** — no `sklearn.gaussian_process`, no `gpytorch`, no `george` — and fit to a real Kepler stellar light curve to recover a candidate rotation period.

The target is **KIC 5809890**. The notebook fetches the Kepler long-cadence FITS file directly from the [STScI archive](https://archive.stsci.edu/missions/kepler/) at runtime, so there is nothing to download manually.

## What's implemented

1. **Hand-written quasi-periodic kernel** — the standard astrophysics workhorse for stellar rotation:

   $$k(t, t') = A^2 \exp\!\left(-\frac{(t-t')^2}{2\lambda^2} \;-\; \Gamma\,\sin^2\!\frac{\pi(t-t')}{P}\right) + \sigma^2\,\delta_{tt'}$$

   where $A$ is the amplitude of correlated variability, $\lambda$ the evolutionary timescale, $P$ the recurrence period, $\Gamma$ the strength of periodicity, and $\sigma$ a white-noise jitter.
2. **Gaussian-process log marginal likelihood**, computed via Cholesky factorisation (`scipy.linalg.cho_factor` / `cho_solve`) — no library inversion of $K$, no shortcuts.
3. **Hyperparameter optimisation** with `scipy.optimize.minimize`. Initial `P` is seeded from a Lomb–Scargle periodogram (`astropy.timeseries.LombScargle`).
4. **Posterior predictive** mean and 1σ band from the standard GP equations.
5. **Physical interpretation** — what each fitted hyperparameter means in terms of stellar activity and rotation.

The whole pipeline lives in a single notebook, `kepler_quasi_periodic_gp.ipynb`, with worked-through markdown explaining each step.

## Why "from scratch"

It's easy to call `GaussianProcessRegressor.fit(X, y)` and get a curve. It's much harder — and a lot more useful — to know exactly what's happening at each step: which kernel matrix, which factorisation, which derivative, and why the hyperparameters mean what they mean. Building it from scratch makes the GP machinery transparent and makes the choice of a *quasi-periodic* kernel (rather than a generic RBF) something the reader can interrogate rather than accept as a black box.

## Running it

### Prerequisites

```bash
pip install numpy scipy matplotlib pandas astropy
```

Tested with Python 3.11+. The first cell of the notebook also lists the dependencies.

### Open and run

```bash
jupyter lab kepler_quasi_periodic_gp.ipynb
```

The Kepler FITS file is fetched from STScI on the first run; nothing is cached locally beyond what `astropy.io.fits` does internally.

## References

- Aigrain, Pont & Zucker, *A simple method to estimate radial velocity variations due to stellar activity using photometry*, MNRAS 419 (2012) — the original quasi-periodic-kernel paper for stellar variability.
- Rasmussen & Williams, *Gaussian Processes for Machine Learning*, MIT Press 2006 — the canonical reference for the GP machinery used here.
- Kepler mission archive: https://archive.stsci.edu/missions/kepler/

## License

MIT — see `LICENSE`.
