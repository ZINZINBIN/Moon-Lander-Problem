"""
    Moon Lander Problem: The objective of this problem is to land a spacecraft from vertical descent
    to the surface of the Moon with an initial altitude and velocity.

        inf {J(u; X0) = ∫_0^{t_f} u(s) ds | 0 < u(s) < 3.0}

    and the dynamics of the system is

        Ẍ_t = -g + u_t

    with gravitational parameter and boundary conditions.
    
        g = 1.5, (X_0, Ẋ_0) = (10, -2), (X_{t_f}, Ẋ_{t_f}) = (0, 0)     
"""

import numpy as np
from numpy.polynomial.legendre import leggauss
import os
from typing import Callable, List, Optional
import matplotlib.pyplot as plt
from scipy.optimize import minimize, Bounds
from scipy.interpolate import interp1d

def get_leggauss(n:int):
    return leggauss(n)

def RK4(eta:np.array, func:Callable, t:float, dt:float) -> np.array:
    grad_eta_1 = func(eta, t)
    grad_eta_2 = func(eta + 0.5 * dt * grad_eta_1, t + 0.5 * dt)
    grad_eta_3 = func(eta + 0.5 * dt * grad_eta_2, t + 0.5 * dt)
    grad_eta_4 = func(eta + dt * grad_eta_3, t + dt)
    return eta + 1 / 6 * dt * (grad_eta_1 + grad_eta_2 * 2 + grad_eta_3 * 2 + grad_eta_4)

def flow_map(eta:np.array, u_func:Callable, t:float, g:float):
    return np.array([eta[1], (-1) * g + u_func(t)])    

def simulate(
    tf:float,
    Nt:int, 
    u_func:Callable,
    xi:float = 10.0,
    vi:float = -2.0,
    g:float = 1.5
):
    
    ts = np.linspace(0, tf, Nt, endpoint = True)
    dt = ts[1] - ts[0]

    def fx(x:np.array, t:float):
        return flow_map(x, u_func, t, g)
    
    x0 = np.array([xi, vi])
    x = x0.copy()

    traj = [x0]

    for t in ts:
        x = RK4(x, fx, t, dt)
        traj.append(x.copy())

    return x, traj

def compute_J(
    ts:np.array,
    u_func:Callable,
    n_deg:int
):
    
    (xgs, wgs) = get_leggauss(n_deg)
    
    J = 0
    dt = ts[1] - ts[0]

    for i in range(len(ts)-1):
        ti = ts[i]
        J += np.sum([u_func(ti + (0.5 + 0.5 * xg) * dt) * wg * 0.5 for xg, wg in zip(xgs, wgs)]) * dt

    return J

def compute_grad_J(tf:float, p:np.array):
    
    Np = len(p)
    gradJ = np.zeros((Np + 1))
    
    gradJ[0] = p[-1]
    
    for j in range(Np):
        gradJ[j+1] = 0
        
    return gradJ


def optimize_fixed_terminal_time(
    tf: float,
    Np: int,
    n_deg: int,
    umin: float = 0,
    umax: float = 3.0,
    xi: float = 10.0,
    vi: float = -2.0,
    xf: float = 0.0,
    vf: float = 0.0,
    g: float = 1.5,
    disp: bool = False,
):

    ts = np.linspace(0, tf, Np, endpoint=True)
    p0 = np.ones(Np) * g  

    def _objective(p:np.array):
        u_params = p
        u_func = interp1d(ts, u_params, kind='linear', bounds_error=False, fill_value=(u_params[0], u_params[-1]))

        return compute_J(ts, u_func, n_deg)

    def _constraint_eq(p:np.array):        
        u_params = p
        u_func = interp1d(ts, u_params, kind='linear', bounds_error=False, fill_value=(u_params[0], u_params[-1]))

        x, _  = simulate(tf, Np, u_func, xi, vi, g)
        c = np.array([x[0] - xf, x[1] - vf])
        return c

    lower_bounds = np.array([umin for _ in range(Np)])
    upper_bounds = np.array([umax for _ in range(Np)])
    bounds = Bounds(lower_bounds, upper_bounds)

    result = minimize(
        _objective,
        p0,
        method="SLSQP",
        bounds=bounds,
        constraints=[
            {"type": "eq", "fun": _constraint_eq},
        ],
        options={"disp": disp, "maxiter": 500, "ftol": 1e-9},
    )

    po = result.x    
    u_func = interp1d(ts, po, kind='linear', bounds_error=False, fill_value="extrapolate") # (po[0], po[-1])
    return po, u_func

def optimize(
    tf_init:float,
    Np:int,
    n_deg:int,
    umin: float = 0,
    umax: float = 3.0,
    xi: float = 10.0,
    vi: float = -2.0,
    xf: float = 0.0,
    vf: float = 0.0,
    g: float = 1.5,
    disp:bool=False,
):
    
    p0 = np.ones(Np) * g  
    p0 = np.append(p0, tf_init)

    def _objective(p:np.array):
        u_params = p[:-1]
        ts = np.linspace(0, p[-1], Np, endpoint=True)
        u_func = interp1d(ts, u_params, kind='linear', bounds_error=False, fill_value=(u_params[0], u_params[-1]))
        return compute_J(ts, u_func, n_deg)

    def _constraint_eq(p:np.array):  

        u_params = p[:-1]
        ts = np.linspace(0, p[-1], Np, endpoint=True)
        u_func = interp1d(ts, u_params, kind='linear', bounds_error=False, fill_value=(u_params[0], u_params[-1]))

        x, _  = simulate(p[-1], Np, u_func, xi, vi, g)
        c = np.array([x[0] - xf, x[1] - vf])
        return c

    lower_bounds = np.array([umin for _ in range(Np)] + [0.0])
    upper_bounds = np.array([umax for _ in range(Np)] + [10.0])
    bounds = Bounds(lower_bounds, upper_bounds)

    result = minimize(
        _objective,
        p0,
        method="SLSQP",
        bounds=bounds,
        constraints=[
            {"type": "eq", "fun": _constraint_eq},
        ],
        options={"disp": disp, "maxiter": 500, "ftol":1e-9},
    )

    po = result.x[:-1]    
    tf = result.x[-1]
    ts = np.linspace(0, tf, Np, endpoint=True)

    u_func = interp1d(ts, po, kind='linear', bounds_error=False, fill_value="extrapolate") # (po[0], po[-1])
    return po, u_func, tf

def optimize_collocation(
    tf_init:float,
    N:int,
    umin: float = 0,
    umax: float = 3.0,
    xi: float = 10.0,
    vi: float = -2.0,
    xf: float = 0.0,
    vf: float = 0.0,
    g: float = 1.5,
    disp:bool=False,
):

    p0 = np.zeros((3 * N + 1))
    p0[-1] = tf_init

    def _flow_map_collocation(eta: np.array, u:float, g: float):
        return np.array([eta[1], (-1) * g + u])

    def _objective(p:np.array):
        u_col = p[2*N:-1]
        tf = p[-1]
        ts = np.linspace(0, tf, N, endpoint=True)
        u_func = interp1d(ts, u_col, kind='linear', bounds_error=False, fill_value="extrapolate") # (u_col[0], u_col[-1])
        return compute_J(ts, u_func, n_deg)

    def _constraint_eq(p:np.array):  
        x_col = p[:N]
        v_col = p[N:2*N]
        s_col = [np.array([x_col[idx], v_col[idx]]) for idx in range(N)]

        u_col = p[2*N:-1]
        tf = p[-1]
        ts = np.linspace(0, tf, N, endpoint=True)

        f_col_x = np.array([_flow_map_collocation(s, u, g)[0] for s, u, in zip(s_col, u_col)])
        f_col_v = np.array([_flow_map_collocation(s, u, g)[1] for s, u, in zip(s_col, u_col)])

        dt = ts[1:] - ts[:-1]
        c_x = x_col[1:] - x_col[:-1] - 0.5 * dt * (f_col_x[1:] + f_col_x[:-1])
        c_v = v_col[1:] - v_col[:-1] - 0.5 * dt * (f_col_v[1:] + f_col_v[:-1])

        c_x0 = x_col[0] - xi
        c_v0 = v_col[0] - vi

        c_xf = x_col[-1] - xf
        c_vf = v_col[-1] - vf

        c = np.concatenate([np.array([c_x0, c_xf, c_v0, c_vf]), c_x, c_v])
        return c

    lower_bounds = np.array([(-1) * 30.0 for _ in range(2 * N)] + [umin for _ in range(N)] + [0])
    upper_bounds = np.array([(+1) * 30.0 for _ in range(2 * N)] + [umax for _ in range(N)] + [10.0])
    bounds = Bounds(lower_bounds, upper_bounds)

    result = minimize(
        _objective,
        p0,
        method="SLSQP",
        bounds=bounds,
        constraints=[
            {"type": "eq", "fun": _constraint_eq},
        ],
        options={"disp": disp, "maxiter": 500, "ftol":1e-9},
    )

    x_col = result.x[:N]
    v_col = result.x[N:2*N]
    u_col = result.x[2*N:-1]

    col_pts = [np.array([x_col[idx], v_col[idx], u_col[idx]]) for idx in range(N)]

    tf = result.x[-1]
    ts = np.linspace(0, tf, N, endpoint=True)
    u_func = interp1d(ts, u_col, kind='linear', bounds_error=False, fill_value=(u_col[0], u_col[-1]))

    return col_pts, tf, u_func

def plot_phase_space_over_time(
    filename:str,
    dirname:str,
    traj:List,
    init_state:List,
    final_state:List,
    collocation_points:Optional[List] = None,
):
    # check directory
    filepath = os.path.join(dirname, filename)

    if not os.path.exists(dirname):
        os.makedirs(dirname)

    # Create plots
    fig, ax = plt.subplots(1, 1, figsize=(4, 4))

    x_traj = np.array([traj[idx][0] for idx in range(len(traj))])
    v_traj = np.array([traj[idx][1] for idx in range(len(traj))])

    x_i = init_state[0]
    v_i = init_state[1]

    x_f = final_state[0]
    v_f = final_state[1]

    ax.plot(x_traj, v_traj, "r--", label = "Trajectory")
    ax.plot(x_traj[-1], v_traj[-1], "r^", label=r"$(x(t=t_f),\dot{x}(t=t_f))$")
    ax.plot(x_i, v_i, 'b^', label = r"Initial")
    ax.plot(x_f, v_f, "k^", label = r"Terminal")

    if collocation_points is not None:
        x_col = np.array([collocation_points[idx][0] for idx in range(len(collocation_points))])
        v_col = np.array([collocation_points[idx][1] for idx in range(len(collocation_points))])        
        ax.plot(x_col, v_col, 'go', label = "collocation")

    ax.set_xlabel(r"$x_t$")
    ax.set_ylabel(r"$\dot{x}_t$")
    ax.legend()
    ax.grid(True)

    fig.tight_layout()
    plt.savefig(filepath, dpi = 120)
    return fig, ax

def plot_state_over_time(
    filename:str,
    dirname:str,
    tf:float,
    Nt:int,
    u_func:Callable,
    xi:float,
    vi:float,
    xf:float,
    vf:float,
    g:float,
    collocation_points:Optional[List] = None,
):
    # check directory
    filepath = os.path.join(dirname, filename)

    if not os.path.exists(dirname):
        os.makedirs(dirname)

    ts = np.linspace(0, tf, Nt+1, endpoint=True)
    Xf, traj = simulate(tf, Nt, u_func, xi, vi, g)    

    xt = np.array([traj[idx][0] for idx in range(len(traj))])
    vt = np.array([traj[idx][1] for idx in range(len(traj))])
    ut = u_func(ts)

    # Create plots
    fig, axes = plt.subplots(3, 1, figsize=(5, 6), sharex=True)
    axes = axes.ravel()

    axes[0].plot(ts, xt)
    axes[0].axhline(y=xf, color="r", linestyle="--", label=r"$x_t = 0$")
    axes[0].set_ylabel(r"$x_t$")
    axes[0].grid(True)

    axes[1].plot(ts, vt)
    axes[1].axhline(y=vf, color="r", linestyle="--", label=r"$\dot{x}_t = 0$")
    axes[1].set_ylabel(r"$\dot{x}_t$")
    axes[1].grid(True)

    axes[2].plot(ts, ut)
    axes[2].set_xlabel(r"$t$")
    axes[2].set_ylabel(r"$u_t$")
    axes[2].grid(True)

    if collocation_points is not None:
        t_col = np.linspace(0, tf, len(collocation_points))
        x_col = np.array([collocation_points[idx][0] for idx in range(len(collocation_points))])
        v_col = np.array([collocation_points[idx][1] for idx in range(len(collocation_points))]) 
        u_col = np.array([collocation_points[idx][2] for idx in range(len(collocation_points))])    
            
        axes[0].plot(t_col, x_col, 'go', markersize = 0.75)
        axes[1].plot(t_col, v_col, 'go', markersize = 0.75)
        axes[2].plot(t_col, u_col, "go", markersize = 0.75)

    fig.tight_layout()
    plt.savefig(filepath, dpi=120)
    return fig, axes

if __name__ == "__main__":

    # Check and create the directory
    savepath = os.path.join("./result/")

    if not os.path.exists(savepath):
        os.makedirs(savepath)

    # Initial condition
    umin = 0        # input lower bound
    umax = 3.0      # input upper bound
    g = 1.5         # parameter: gravity
    xi = 10.0       # initial position
    vi = -2.0       # initial velocity
    xf = 0.0        # terminal position
    vf = 0.0        # terminal velocity
    Nt = 100        # Number of temporal data point

    # Parameters for numerical computation
    n_deg = 4       # Gauss-legendre collocation degree
    Np = 50         # Number of input parameter
    disp = False    # display status on / off

    # Case 01. terminal time as a parameter (not a decision variable case)
    tf = 5.0
    po, u_func_01 = optimize_fixed_terminal_time(tf, Np, n_deg, umin, umax, xi, vi, xf, vf, g, disp)

    # plot the optimial trajectory for case 01
    Xf, traj_01 = simulate(tf, Nt, u_func_01, xi, vi, g)
    J_01 = compute_J(np.linspace(0,tf,Nt,endpoint=True), u_func_01, n_deg)

    # plot the time evolution of the state in a phase space
    plot_phase_space_over_time("phase_space_01.png", "./result/shooting/", traj_01, [xi,vi], [xf,vf])

    # plot the time evolution of xt, vt, and ut
    plot_state_over_time("state_01.png", "./result/shooting/", tf, Nt, u_func_01, xi, vi, xf, vf, g)

    print(r"| J:{:.3f} | tf:{:.3f} fixed".format(J_01, tf))

    # Case 02. terminal time as a decision variable case
    # In this case, like a general direct method, z = (tf, p) are now decision variables
    # We will find out the optimal terminal time tf corresponding to optimal solution
    po, u_func_02, tf_op = optimize(tf, Np, n_deg, umin, umax, xi, vi, xf, vf, g, disp)

    # optimial trajectory for case 02
    Xf, traj = simulate(tf_op, Nt, u_func_02, xi, vi, g)
    J_02 = compute_J(np.linspace(0, tf_op, Nt, endpoint=True), u_func_02, n_deg)

    # plot the time evolution of the state in a phase space
    plot_phase_space_over_time("phase_space_02.png", "./result/shooting/", traj, [xi,vi], [xf,vf])

    # plot the time evolution of xt, vt, and ut
    plot_state_over_time("state_02.png", "./result/shooting/", tf_op, Nt, u_func_02, xi, vi, xf, vf, g)

    print(r"| J:{:.3f} | tf:{:.3f}".format(J_02, tf_op))

    # Case 03. tf < tf_op
    tf = 3.0
    po, u_func_03 = optimize_fixed_terminal_time(tf, Np, n_deg, umin, umax, xi, vi, xf, vf, g, disp)
    Xf, traj = simulate(tf, Nt, u_func_03, xi, vi, g)
    J_03 = compute_J(np.linspace(0, tf, Nt, endpoint=True), u_func_03, n_deg)

    # plot the time evolution of the state in a phase space
    plot_phase_space_over_time("phase_space_03.png", "./result/shooting/", traj, [xi,vi], [xf,vf])

    # plot the time evolution of xt, vt, and ut
    plot_state_over_time("state_03.png", "./result/shooting/", tf, Nt, u_func_03, xi, vi, xf, vf, g)

    print(r"| J:{:.3f} | tf:{:.3f} fixed".format(J_03, tf))

    # Case 04. Collocation approach
    tf = 5.0
    N_col = 32

    col_pts, tf_col, u_func_col = optimize_collocation(tf, N_col, umin, umax, xi, vi, xf, vf, g, disp)
    Xf, traj = simulate(tf_col, Nt, u_func_col, xi, vi, g)

    J_col = compute_J(np.linspace(0, tf_col, N_col, endpoint=True), u_func_col, n_deg)

    # plot the time evolution of the state in a phase space
    plot_phase_space_over_time("phase_space.png", "./result/collocation/", traj, [xi,vi], [xf,vf], col_pts)

    # plot the time evolution of xt, vt, and ut
    plot_state_over_time("state.png", "./result/collocation/", tf_col, Nt, u_func_col, xi, vi, xf, vf, g, col_pts)

    print(r"| J:{:.3f} | tf:{:.3f} collocation".format(J_col, tf_col))

    # Repeat the solution with different parameters
    tf_init = 4.0
    g_sets = [1.2, 1.5, 1.8]
    clr = ["r^-", "g^-", "b^-"]
    umax_sets = [2.0, 3.0, 4.0]

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes = axes.ravel()

    for g, c in zip(g_sets, clr):

        tf_op_list = []
        J_list = []

        for umax in umax_sets:

            po, u_func, tf_op = optimize(tf_init, Np, n_deg, umin, umax, xi, vi, xf, vf, g, disp)

            Xf, traj = simulate(tf_op, Nt, u_func, xi, vi, g)
            J = compute_J(np.linspace(0, tf_op, Nt, endpoint=True), u_func, n_deg)

            tf_op_list.append(tf_op)
            J_list.append(J)

        axes[0].plot(umax_sets, tf_op_list, c, label = r"$g={}$".format(g))
        axes[1].plot(umax_sets, J_list, c, label=r"$g={}$".format(g))

    axes[0].set_xlabel(r"$u_{max}$")
    axes[0].set_ylabel(r"$t_f$")
    axes[0].grid()
    axes[0].legend()

    axes[1].set_xlabel(r"$u_{max}$")
    axes[1].set_ylabel(r"$J(u)$")
    axes[1].grid()
    axes[1].legend()

    fig.tight_layout()
    plt.savefig("./result/umax_curve.png", dpi = 120)
