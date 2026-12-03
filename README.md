# Straightforward Updating of Lagrange Multipliers (SULM)

This repository contains Python code for physics-informed polynomial chaos expansion (PC²), based on the open-source [UQpy](https://uqpyproject.readthedocs.io/) library. The implementation provides straightforward updating of Lagrange multipliers (SULM) as an alternative to the conventional Karush–Kuhn–Tucker (KKT) solver and supports D-optimal selection of virtual points.

## Contents

- `constrained_pce_modified.py`: constrained PCE implementation with KKT and SULM solvers and optional D-optimal sampling.
- `2D_Heat_Equation.ipynb`: a two-dimensional heat equation example with uncertain thermal diffusivity and Neumann boundary conditions. The notebook compares KKT, KKT-D, SULM, and SULM-D, including computational time, predicted fields, and absolute errors.

## Requirements and usage

The code requires Python 3.10 or later, UQpy, NumPy, SciPy, scikit-learn, beartype, Matplotlib, and Jupyter Notebook.

Keep the notebook and `constrained_pce_modified.py` in the same directory. From the repository directory, start the notebook:

```sh
jupyter notebook 2D_Heat_Equation.ipynb
```

Run the cells in order. The polynomial degree and sample sizes can be adjusted in the parameter cell near the beginning of the notebook.

## Citation

If you use this software in your research, please cite the following paper:

Lu, Q., Sharma, H., Shields, M. D., & Novák, L. (2026).
*Physics-informed polynomial chaos expansion with enhanced constrained optimization solver and D-optimal sampling.*
Probabilistic Engineering Mechanics, 85, 104001.
[https://doi.org/10.1016/j.probengmech.2026.104001](https://doi.org/10.1016/j.probengmech.2026.104001)

## License

This project is distributed under the [MIT License](LICENSE).

