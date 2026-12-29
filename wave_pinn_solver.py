import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Wave speed
c = 1.0

# Define the Physics-Informed Neural Network (PINN)
class WavePINN(nn.Module):
    def __init__(self):
        super(WavePINN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 50),
            nn.Tanh(),
            nn.Linear(50, 50),
            nn.Tanh(),
            nn.Linear(50, 50),
            nn.Tanh(),
            nn.Linear(50, 1)
        )

    def forward(self, x, t):
        inputs = torch.cat([x, t], dim=1)
        return self.net(inputs)

# Compute PDE residual: u_tt - c^2 * u_xx = 0
def pde_residual(model, x, t):
    x.requires_grad_(True)
    t.requires_grad_(True)
    u = model(x, t)

    u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_tt = torch.autograd.grad(u_t, t, grad_outputs=torch.ones_like(u_t), create_graph=True)[0]

    u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]

    return u_tt - (c ** 2) * u_xx

# Training setup
model = WavePINN()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Collocation points inside domain x in, t in [0, 1]
N_f = 2000
x_f = torch.rand((N_f, 1))
t_f = torch.rand((N_f, 1))

# Initial condition points: u(x, 0) = sin(pi * x), u_t(x, 0) = 0
N_i = 200
x_i = torch.linspace(0, 1, N_i).view(-1, 1)
t_i = torch.zeros_like(x_i, requires_grad=True)
u_i_true = torch.sin(np.pi * x_i)

# Boundary condition points: u(0, t) = 0, u(1, t) = 0
N_b = 200
t_b = torch.linspace(0, 1, N_b).view(-1, 1)
x_b0 = torch.zeros_like(t_b)
x_b1 = torch.ones_like(t_b)

# Training loop
epochs = 3000
for epoch in range(epochs):
    optimizer.zero_grad()

    # PDE loss
    res = pde_residual(model, x_f, t_f)
    loss_pde = torch.mean(res ** 2)

    # Initial condition loss
    u_i_pred = model(x_i, t_i)
    u_t_i_pred = torch.autograd.grad(u_i_pred, t_i, grad_outputs=torch.ones_like(u_i_pred), create_graph=True)[0]
    loss_ic = torch.mean((u_i_pred - u_i_true) ** 2) + torch.mean(u_t_i_pred ** 2)

    # Boundary condition loss
    loss_bc = torch.mean(model(x_b0, t_b) ** 2) + torch.mean(model(x_b1, t_b) ** 2)

    loss = loss_pde + loss_ic + loss_bc
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 500 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.6f}")

# Evaluate and plot results at t = 0.5
x_test = torch.linspace(0, 1, 200).view(-1, 1)
t_test = torch.full_like(x_test, 0.5)
with torch.no_grad():
    u_pred = model(x_test, t_test).numpy()

u_exact = np.sin(np.pi * x_test.numpy()) * np.cos(np.pi * c * 0.5)

plt.figure(figsize=(8, 4))
plt.plot(x_test.numpy(), u_exact, 'k-', linewidth=2, label='Analytical Solution')
plt.plot(x_test.numpy(), u_pred, 'r--', linewidth=2, label='PINN Prediction')
plt.title('1D Wave Equation Solution at t = 0.5')
plt.xlabel('Spatial Coordinate (x)')
plt.ylabel('Wave Amplitude u(x, t)')
plt.legend()
plt.grid(True)
plt.savefig('wave_solution_comparison.png', dpi=300)
plt.show()
