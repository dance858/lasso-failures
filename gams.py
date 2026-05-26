from gamspy import Container, Variable, Equation, Model, math, Set, Sum
import sys
import numpy as np


# Load data
A = np.load('lasso_data.npz')['A']
b = np.load('lasso_data.npz')['b']
m_dim, n_dim = A.shape

m = Container()


# Define variable x (real, unconstrained, vector)
I = Set(container=m, name="I", records=range(m_dim))
J = Set(container=m, name="J", records=range(n_dim))


# Define variable x (vector, unconstrained)
x = Variable(container=m, name="x", type='free', domain=J)
# Define objective variable
z = Variable(container=m, name="z")

# Objective equation: z = 0.5*||Ax-b||_2^2 + lambda*||x||_1
obj = Equation(container=m, name="obj")


from gamspy import Parameter

A_param = Parameter(container=m, name="A", domain=[I, J], records={(i, j): A[i, j] for i in range(m_dim) for j in range(n_dim)})
b_param = Parameter(container=m, name="b", domain=[I], records={i: b[i] for i in range(m_dim)})

obj[...] = z == 0.5 * math.sum(I, (math.sum(J, A_param[I, J] * x[J]) - b_param[I])**2)  * math.sum(J, math.abs(x[J]))

obj[...] = z ==  Sum(I, (Sum(J, A[I, J] * x[J]) - b[I])**2) + Sum(J, math.abs(x[J]))

# Define and solve the model
nlp_model = Model(
    container=m,
    name="lasso_model",
    equations=[obj],
    problem="DNLP",
    sense="MIN",
    objective=z
)

nlp_model.solve(solver="ipopt", output=sys.stdout)
