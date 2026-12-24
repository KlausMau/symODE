"""
This module provides a class to describe a vector field F(x,t) symbolically.
"""

from typing import NewType

import sympy as sy

SymbolicSubstitution = NewType("SymbolicSubstitution", dict[sy.Symbol, sy.Expr])


class VectorField:
    """
    A symbolic vector field F(x,t) given by a dictionary of dynamical equations.

    Keys are the state variables, values are the right-hand sides of the ODEs.
    """

    def __init__(self, dynamical_equations: SymbolicSubstitution) -> None:
        self._dynamical_equations = SymbolicSubstitution(dict(dynamical_equations))
        self._set_attributes_from_dynamical_equations()

    def _set_attributes_from_dynamical_equations(self) -> None:
        """sets the attributes of the vector field based on the dynamical equations"""
        self._variables = list(self._dynamical_equations.keys())
        self._variables.sort(key=str)

        self._dimension = len(self._variables)

        all_symbols = sy.Matrix(list(self._dynamical_equations.values())).free_symbols
        self._parameters = list(set(all_symbols) - set(self._variables))
        self._parameters.sort(key=str)

    def get_variables(self) -> list[sy.Symbol]:
        """returns variables of the vector field"""
        return self._variables

    def get_parameters(self) -> list[sy.Symbol]:
        """returns parameters of the vector field"""
        return self._parameters
