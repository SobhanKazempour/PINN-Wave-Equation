# PINN-Wave-Equation
# Physics-Informed Neural Network (PINN) for the 1D Wave Equation

This repository demonstrates a hybrid physics–machine learning approach using **PyTorch** to solve the classical 1D wave partial differential equation (PDE):

$$\frac{\partial^2 u}{\partial t^2} = c^2 \frac{\partial^2 u}{\partial x^2}, \quad x \in, \quad t \in [0, 1]$$

### Overview
Instead of relying solely on labeled training datasets, the neural network embeds the governing differential equation, initial conditions ($u(x,0) = \sin(\pi x)$, $u_t(x,0) = 0$), and Dirichlet boundary conditions ($u(0,t) = u(1,t) = 0$) directly into the loss function via automatic differentiation (`torch.autograd`).

### Files
- `wave_pinn_solver.py`: PyTorch implementation of the deep neural network, automatic differentiation residual solver, training loop, and comparison plot against the exact analytical solution.

### Requirements
```bash
pip install torch numpy matplotlib
```
### Results
![Wave Equation PINN Results](wave_solution_comparison.png)
