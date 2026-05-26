
using NPZ, JuMP, Ipopt

data = NPZ.npzread("lasso_data.npz")
A = data["A"]
b = data["b"]
m, n = size(A)
model = Model(Ipopt.Optimizer)

@variable(model, x[1:n])

# Lasso objective: 0.5*||Ax-b||^2 + lmbda*||x||_1
@NLobjective(model, Min, sum((sum(A[i, j] * x[j] for j in 1:n) - b[i])^2 for i in 1:m) 
                         + 1 * sum(abs(x[j]) for j in 1:n))

set_optimizer_attribute(model, "print_level", 5)  # Higher value for more output
optimize!(model)