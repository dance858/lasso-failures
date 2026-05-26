from amplpy import AMPL
import numpy as np

# -----------------------------
# Load data
# -----------------------------
A = np.load('lasso_data.npz')['A']  # shape m x n
b = np.load('lasso_data.npz')['b']  # shape m
m, n = A.shape

# -----------------------------
# Create AMPL instance
# -----------------------------
ampl = AMPL()

# -----------------------------
# Define sets in AMPL
# -----------------------------
ampl.eval("set N; set M;")
N = ampl.get_set("N")
M = ampl.get_set("M")
N.set_values(range(1, n+1))
M.set_values(range(1, m+1))

# -----------------------------
# Define parameters in AMPL
# -----------------------------
ampl.eval("param A {M,N}; param b {M};")
A_param = ampl.get_parameter("A")
b_param = ampl.get_parameter("b")
A_param.set_values(A)
b_param.set_values(b)

# -----------------------------
# Define variables and objective
# -----------------------------
ampl.eval("""
var x {N};
minimize obj: sum {i in M} (sum {j in N} A[i,j]*x[j] - b[i])^2 + sum {j in N} abs(x[j]);
""")

# -----------------------------
# Solve 
# -----------------------------
ampl.solve(solver="ipopt") 
