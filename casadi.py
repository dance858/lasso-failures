import casadi as ca
import numpy as np
import scipy.sparse as sp

# ----------------------------
# Define CasADi variables
# ----------------------------
m = 10
n = 20
np.random.seed(0)
A = sp.rand(m, n, density=0.1).toarray()
b = np.random.randn(m)
#np.savez("lasso_data.npz", A=A, b=b)

# ----------------------------
# Define NLP problem
# ----------------------------
x = ca.SX.sym('x', n)
f = ca.norm_2(ca.mtimes(A, x) - b) + ca.norm_1(x)
nlp = {'x': x, 'f': f}

# ----------------------------
# Create solver
# ----------------------------
solver = ca.nlpsol('solver', 'ipopt', nlp)
sol = solver()

