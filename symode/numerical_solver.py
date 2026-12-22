"""Numerical solvers and utilities for initial value problems."""

from collections.abc import Callable, Sequence
from typing import Any

import numba as nb
import sympy as sy
from numpy.typing import NDArray
from scipy.integrate import cumulative_trapezoid, solve_ivp, trapezoid
from sympy.utilities.lambdify import lambdify


class NumericalInitialValueProblemSolver:
    """Numerically integrate an initial value problem."""

    def __init__(
        self,
        dynamical_equations: dict[sy.Symbol, sy.Expr],
        variables: list[sy.Symbol],
        parameters: list[sy.Symbol],
    ) -> None:
        self._variables = variables
        self._parameters = parameters
        self._f_odeint = self._compile_integrator(dynamical_equations)

    def _compile_integrator(
        self, dynamical_equations: dict[sy.Symbol, sy.Expr]
    ) -> Callable:
        f_auto = nb.jit(
            lambdify(
                tuple(self._variables + self._parameters),
                tuple(dynamical_equations.values()),
                cse=True,
            ),
            nopython=True,
        )

        def f_odeint(_: float, state: NDArray, parameters: Sequence[float]) -> NDArray:
            arguments = list(state) + list(parameters)
            return f_auto(*arguments)

        return f_odeint

    def solve(
        self,
        t_span: tuple[float, float],
        state0: NDArray,
        parameter_values: dict[sy.Symbol, float],
        max_step: float = 0.01,
        **kwargs: Any,
    ) -> Any:
        """Integrate the system from ``state0`` over ``t_span``."""
        parameter_values_list = [parameter_values[p] for p in self._parameters]
        return solve_ivp(
            self._f_odeint,
            t_span,
            state0,
            args=(parameter_values_list,),
            max_step=max_step,
            **kwargs,
        )


class NumericsAdapter:
    """Adapter exposing numerical utilities as static methods."""

    @staticmethod
    def create_initial_value_problem_solver(
        dynamical_equations: dict[sy.Symbol, sy.Expr],
        variables: list[sy.Symbol],
        parameters: list[sy.Symbol],
    ) -> NumericalInitialValueProblemSolver:
        """Create a solver for the given dynamical equations."""
        return NumericalInitialValueProblemSolver(
            dynamical_equations,
            variables,
            parameters,
        )

    @staticmethod
    def integrate_trapezoid(values: NDArray, time: NDArray) -> float:
        """Integrate ``values`` over ``time`` with the trapezoidal rule."""
        return trapezoid(values, time)

    @staticmethod
    def integrate_cumulative_trapezoid(values: NDArray, time: NDArray) -> NDArray:
        """Return the cumulative trapezoidal integral of ``values`` over ``time``."""
        return cumulative_trapezoid(values, time, initial=0)
