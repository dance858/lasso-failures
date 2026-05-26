import numpy as np
from pyomo.environ import *

# Load data
A = np.load('lasso_data.npz')['A']
b = np.load('lasso_data.npz')['b']
m, n = A.shape

# Create model
model = ConcreteModel()
model.n = RangeSet(0, n-1)
model.m = RangeSet(0, m-1)

# Variables
model.x = Var(model.n, domain=Reals)


# Objective: 0.5*||Ax-b||_2^2 + lambda*||x||_1
def objective_rule(model):
    Ax_minus_b = [sum(A[i, j] * model.x[j] for j in range(n)) - b[i] for i in range(m)]
    l2_term = sum(Ax_minus_b[i]**2 for i in range(m))
    l1_term = sum(abs(model.x[j]) for j in range(n))
    return l2_term + l1_term
model.obj = Objective(rule=objective_rule, sense=minimize)

# Solver
solver = SolverFactory('ipopt', solver_io='python') 
results = solver.solve(model, tee=True)
