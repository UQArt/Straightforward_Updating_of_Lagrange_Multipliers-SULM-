import copy
import logging
import math

import numpy as np
import scipy.linalg as la
from beartype import beartype
from sklearn import linear_model as regression

from UQpy.surrogates.polynomial_chaos.PolynomialChaosExpansion import PolynomialChaosExpansion
from UQpy.surrogates.polynomial_chaos.physics_informed.PdeData import PdeData
from UQpy.surrogates.polynomial_chaos.physics_informed.PdePCE import PdePCE
from UQpy.surrogates.polynomial_chaos.physics_informed.Utilities import derivative_basis, ortho_grid
from UQpy.surrogates.polynomial_chaos.polynomials.baseclass.Polynomials import Polynomials


def D_OptimalSample(polynomialbasis, nsim):
    if nsim <= 0:
        return np.array([], dtype=int)

    if polynomialbasis.shape[0] <= nsim:
        return np.arange(polynomialbasis.shape[0])

    _, _, vh = la.svd(polynomialbasis.T, full_matrices=True)
    _, _, perm = la.qr(vh[:nsim, :], pivoting=True)
    return perm[:nsim]


class ConstrainedPCE:
    @beartype
    def __init__(
        self,
        pde_data: PdeData,
        pde_pce: PdePCE,
        pce: PolynomialChaosExpansion,
    ):
        self.pde_data = pde_data
        self.pde_pce = pde_pce
        self.initial_pce = pce

        self.dirichlet_bc = self.pde_data.extract_dirichlet()
        self.virtual_s = None
        self.virtual_x = None
        self.virtual_candidates_s = None
        self.virtual_candidates_x = None
        self.basis_extended = None
        self.y_extended = None
        self.kkt = None

    @beartype
    def estimate_error(self, pce: PolynomialChaosExpansion, standardized_sample: np.ndarray):
        ypce = pce.predict(pce.experimental_design_input)
        err_data = np.sum((pce.experimental_design_output - ypce) ** 2) / len(ypce)

        err_pde = np.abs(
            self.pde_pce.evaluate_pde(standardized_sample, pce, coefficients=pce.coefficients)
            - self.pde_pce.evaluate_pde_source(
                standardized_sample,
                multindex=pce.multi_index_set,
                coefficients=pce.coefficients,
            )
        )
        err_pde = np.mean(err_pde**2)

        err_bc = self.pde_pce.evaluate_boundary_conditions(len(standardized_sample), pce)
        err_bc = np.mean(err_bc**2)

        return err_data + err_pde + err_bc

    @beartype
    def lar(
        self,
        n_error_points: int = 50,
        virtual_niters: bool = False,
        max_iterations: int = None,
        no_iterations: bool = False,
        min_basis_functions: int = 1,
        nvirtual: int = -1,
        target_error: float = 0,
        SULM: bool = False,
        D_optimal: int | float = 0,
    ):
        self.ols(
            calculate_coefficients=False,
            nvirtual=nvirtual,
            SULM=SULM,
            D_optimal=D_optimal,
        )

        logger = logging.getLogger(__name__)
        pce = copy.deepcopy(self.initial_pce)

        if self.pde_pce.virtual_points_sampling is None:
            virtual_samples = ortho_grid(n_error_points, pce.inputs_number, -1.0, 1.0)
        else:
            virtual_x = self.pde_pce.virtual_points_sampling(n_error_points)
            virtual_samples = Polynomials.standardize_sample(
                virtual_x,
                pce.polynomial_basis.distributions,
            )

        if max_iterations is None:
            max_iterations = self.pde_data.nconstraints + 200

        lar_path = regression.lars_path(
            self.basis_extended,
            self.y_extended,
            max_iter=max_iterations,
        )[1]

        steps = len(lar_path)
        logger.info("Cardinality of the identified sparse basis set: {}".format(int(steps)))

        multindex = self.initial_pce.multi_index_set

        if steps < 3:
            raise Exception("LAR identified constant function! Check your data.")

        best_error = np.inf
        lar_basis = []
        lar_index = []
        lar_error = []

        if virtual_niters is True and min_basis_functions == 1:
            min_basis_functions = self.pde_data.nconstraints + 1

        if min_basis_functions > steps - 2 or no_iterations is True:
            min_basis_functions = steps - 3

        for i in range(min_basis_functions, steps - 2):
            mask = lar_path[:i]
            mask = np.concatenate([[0], mask])

            multindex_step = multindex[mask, :]
            basis_step = list(np.array(self.initial_pce.polynomial_basis.polynomials)[mask])

            lar_index.append(multindex_step)
            lar_basis.append(basis_step)

            pce.polynomial_basis.polynomials_number = len(basis_step)
            pce.polynomial_basis.polynomials = basis_step
            pce.multi_index_set = multindex_step
            pce.set_data(pce.experimental_design_input, pce.experimental_design_output)

            pce.coefficients = self.ols(
                pce,
                nvirtual=nvirtual,
                SULM=SULM,
                D_optimal=D_optimal,
            )

            err = self.estimate_error(pce, virtual_samples)
            lar_error.append(err)

            if err < best_error:
                best_error = err
                best_basis = basis_step
                best_index = multindex_step

            if best_error < target_error:
                break

        if len(lar_error) > 1:
            pce.polynomial_basis.polynomials_number = len(best_basis)
            pce.polynomial_basis.polynomials = best_basis
            pce.multi_index_set = best_index
            pce.set_data(pce.experimental_design_input, pce.experimental_design_output)
            pce.coefficients = self.ols(
                pce,
                nvirtual=nvirtual,
                SULM=SULM,
                D_optimal=D_optimal,
            )
            err = self.estimate_error(pce, virtual_samples)

        logger.info("Final PCE error {}".format(err))

        self.lar_pce = pce
        self.lar_basis = best_basis
        self.lar_multindex = best_index
        self.lar_error = best_error
        self.lar_error_path = lar_error

    @beartype
    def ols(
        self,
        pce: PolynomialChaosExpansion = None,
        nvirtual: int = -1,
        calculate_coefficients: bool = True,
        return_coefficients: bool = True,
        n_error_points: int = 100,
        SULM: bool = False,
        D_optimal: int | float = 0,
    ):
        if pce is None:
            pce = self.initial_pce
            return_coefficients = False

        polynomialbasis = pce.design_matrix
        y = pce.experimental_design_output
        multindex = pce.multi_index_set

        if multindex.ndim == 1:
            multindex = np.array(multindex).reshape(-1, 1)

        n_constraints = self.pde_data.nconstraints
        card_basis, nvar = multindex.shape

        if nvirtual == -1:
            nvirtual = card_basis - n_constraints
            if nvirtual < 0:
                nvirtual = 0

        if nvirtual == 0:
            a = np.zeros((n_constraints, len(multindex)))
            b = np.zeros((n_constraints, 1))
            kkt = np.zeros((card_basis + n_constraints, card_basis + n_constraints))
            right_vector = np.zeros((card_basis + n_constraints, 1))
        else:
            a = np.zeros((n_constraints + nvirtual, len(multindex)))
            b = np.zeros((n_constraints + nvirtual, 1))
            kkt = np.zeros((card_basis + n_constraints + nvirtual, card_basis + n_constraints + nvirtual))
            right_vector = np.zeros((card_basis + n_constraints + nvirtual, 1))

            candidate_nvirtual = self._candidate_count(nvirtual, D_optimal)

            if self.pde_pce.virtual_points_sampling is None:
                virtual_candidates_x = pce.polynomial_basis.distributions.rvs(candidate_nvirtual)
            else:
                virtual_candidates_x = self.pde_pce.virtual_points_sampling(candidate_nvirtual)

            virtual_candidates_s = Polynomials.standardize_sample(
                virtual_candidates_x,
                pce.polynomial_basis.distributions,
            )

            a_pde_candidates = self.pde_pce.evaluate_pde(virtual_candidates_s, pce)

            if D_optimal == 0:
                selected = np.arange(nvirtual)
            else:
                selected = D_OptimalSample(a_pde_candidates, nvirtual)

            self.virtual_candidates_s = virtual_candidates_s
            self.virtual_candidates_x = virtual_candidates_x
            self.virtual_s = virtual_candidates_s[selected]
            self.virtual_x = virtual_candidates_x[selected]

            a[-nvirtual:, :] = a_pde_candidates[selected, :]
            b[-nvirtual:, 0] = self.pde_pce.evaluate_pde_source(virtual_candidates_s)[selected]

        if n_constraints > 0:
            a_const, b_const = self._boundary_constraint_matrices(pce, nvar)
            a[:n_constraints, :] = a_const
            b[:n_constraints, 0] = b_const.reshape(-1)

        kkt[:card_basis, :card_basis] = np.dot(polynomialbasis.T, polynomialbasis)
        kkt[:card_basis, card_basis:] = a.T
        kkt[card_basis:, :card_basis] = a

        self.kkt = kkt
        self.basis_extended = np.r_[polynomialbasis, a]
        self.y_extended = np.r_[y, b.reshape(-1)]

        if calculate_coefficients:
            if SULM:
                a_opt_c = self._solve_sulm(polynomialbasis, y, a, b)
            else:
                right_vector[:card_basis, 0] = np.dot(polynomialbasis.T, y).reshape(-1)
                right_vector[card_basis:, 0] = b.reshape(-1)
                a_opt_c_lambda = np.linalg.pinv(kkt) @ right_vector
                a_opt_c = a_opt_c_lambda[:card_basis, 0]

            if not return_coefficients:
                self.initial_pce.coefficients = a_opt_c

                if self.pde_pce.virtual_points_sampling is None:
                    standardized_sample = ortho_grid(n_error_points, pce.inputs_number, -1.0, 1.0)
                else:
                    virtual_x = self.pde_pce.virtual_points_sampling(n_error_points)
                    standardized_sample = Polynomials.standardize_sample(
                        virtual_x,
                        pce.polynomial_basis.distributions,
                    )

                self.ols_err = self.estimate_error(self.initial_pce, standardized_sample)
            else:
                return a_opt_c

    @staticmethod
    def _candidate_count(nvirtual, D_optimal):
        if D_optimal == 0:
            return nvirtual
        if D_optimal < 0:
            raise ValueError("D_optimal must be 0 or a non-negative candidate multiplier.")
        return max(nvirtual, int(math.ceil(D_optimal * nvirtual)))

    def _boundary_constraint_matrices(self, pce, nvar):
        a_const = []
        b_const = []

        for i in range(len(self.pde_data.der_orders)):
            leadvariable = self.pde_data.bc_normals[i] if nvar > 1 else 0

            if self.pde_data.der_orders[i] > 0:
                coord_x = np.asarray(self.pde_data.bc_x[i])
                bc_res = np.asarray(self.pde_data.bc_y[i]).reshape(-1)

                coord_s = Polynomials.standardize_sample(
                    coord_x,
                    pce.polynomial_basis.distributions,
                )

                ac = derivative_basis(
                    coord_s,
                    pce,
                    derivative_order=self.pde_data.der_orders[i],
                    leading_variable=int(leadvariable),
                )

                a_const.append(ac)
                b_const.append(bc_res.reshape(-1, 1))

        if len(a_const) == 0:
            return np.empty((0, len(pce.multi_index_set))), np.empty((0, 1))

        a_const = np.vstack(a_const)
        b_const = np.vstack(b_const)

        if a_const.shape[0] != self.pde_data.nconstraints:
            raise ValueError(
                f"Boundary constraint count mismatch: "
                f"{a_const.shape[0]} assembled, "
                f"{self.pde_data.nconstraints} expected."
            )

        if b_const.shape[0] != self.pde_data.nconstraints:
            raise ValueError(
                f"Boundary value count mismatch: "
                f"{b_const.shape[0]} assembled, "
                f"{self.pde_data.nconstraints} expected."
            )

        return a_const, b_const

    @staticmethod
    def _solve_sulm(polynomialbasis, y, a, b):
        H = polynomialbasis.T @ polynomialbasis

        nonconstraint_result = np.linalg.lstsq(
            polynomialbasis,
            y,
            rcond=None,
        )[0]

        J = np.linalg.inv(H) @ (-a.T)
        YY = a @ J

        Lambda = np.linalg.pinv(YY) @ (
            b.reshape(-1) - a @ nonconstraint_result.reshape(-1)
        )

        XX = nonconstraint_result.reshape(-1) + J @ Lambda

        return XX