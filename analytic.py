import numpy as np
from numpy.polynomial.legendre import leggauss
import os
from typing import Callable, List, Optional
import matplotlib.pyplot as plt
from scipy.optimize import minimize, Bounds
from scipy.interpolate import interp1d

def RK4(eta:np.array, func:Callable, t:float, dt:float) -> np.array:
    grad_eta_1 = func(eta, t)
    grad_eta_2 = func(eta + 0.5 * dt * grad_eta_1, t + 0.5 * dt)
    grad_eta_3 = func(eta + 0.5 * dt * grad_eta_2, t + 0.5 * dt)
    grad_eta_4 = func(eta + dt * grad_eta_3, t + dt)
    return eta + 1 / 6 * dt * (grad_eta_1 + grad_eta_2 * 2 + grad_eta_3 * 2 + grad_eta_4)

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

def flow_map(eta:np.array, u_func:Callable, t:float, g:float):
    return np.array([eta[1], (-1) * g + u_func(t)])    

def get_leggauss(n:int):
    return leggauss(n)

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
    tc:Optional[float] = None,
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

    if tc is not None:
        axes[2].axvline(x=tc, color="r", linestyle="--", label=r"$t = t_c$")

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

# Direct method (Single-shooting)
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
        options={"disp": disp, "maxiter": 500, "ftol":1e-12},
    )

    po = result.x[:-1]    
    tf = result.x[-1]
    ts = np.linspace(0, tf, Np, endpoint=True)

    u_func = interp1d(ts, po, kind='linear', bounds_error=False, fill_value="extrapolate") # (po[0], po[-1])
    return po, u_func, tf

# Collocation method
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
        options={"disp": disp, "maxiter": 500, "ftol":1e-12},
    )

    x_col = result.x[:N]
    v_col = result.x[N:2*N]
    u_col = result.x[2*N:-1]

    col_pts = [np.array([x_col[idx], v_col[idx], u_col[idx]]) for idx in range(N)]

    tf = result.x[-1]
    ts = np.linspace(0, tf, N, endpoint=True)
    u_func = interp1d(ts, u_col, kind='linear', bounds_error=False, fill_value=(u_col[0], u_col[-1]))

    return col_pts, tf, u_func

if __name__ == "__main__":

    # Initial condition
    umin = 0  # input lower bound
    umax = 3.0  # input upper bound
    g = 1.5  # parameter: gravity
    xi = 10.0  # initial position
    vi = -2.0  # initial velocity
    xf = 0.0  # terminal position
    vf = 0.0  # terminal velocity

    # setup
    n_deg = 4

    p1_0 = (-1) * ((0.5 * (umax * g) / (umax - g)) / (xi + 0.5 * vi ** 2 / g)) ** 0.5
    p2_0 = p1_0 * vi / g

    tc = vi / g - 1 / p1_0
    tf = vi / g - umax / (umax - g) / p1_0

    print("p1_0:{:.3f}".format(p1_0))
    print("p2_0:{:.3f}".format(p2_0))
    print("tc:{:.3f}".format(tc))
    print("tf:{:.3f}".format(tf))

    def u_optimal(t:float):
        t = np.asarray(t)
        res = umax * np.heaviside(t - tc, 1.0)
        return float(res) if res.shape == () else res

    # Analytic solution
    Nt = 1000
    Xf, traj = simulate(tf, Nt, u_optimal, xi, vi, g)
    J_optimal = compute_J(np.linspace(0, tf, Nt, endpoint=True), u_optimal, n_deg)

    print(r"(Analytic) | J:{:.3f} | tf:{:.3f}".format(J_optimal, tf))
    print(r"(Analytic) | Xf:{:.3f} | Vf:{:.3f}".format(traj[-1][0], traj[-1][1]))

    # plot the time evolution of the state in a phase space
    plot_phase_space_over_time("phase_space.png", "./result/analytic/", traj, [xi,vi], [xf,vf])

    # plot the time evolution of xt, vt, and ut
    plot_state_over_time("state.png", "./result/analytic/", tf, Nt, u_optimal, xi, vi, xf, vf, g, None, tc)

    # Direct method
    Np = 40
    po_d, u_func_d, tf_op_d = optimize(5.0, Np, n_deg, umin, umax, xi, vi, xf, vf, g, False)
    Xf, traj = simulate(tf_op_d, Nt, u_func_d, xi, vi, g)
    J_d = compute_J(np.linspace(0, tf_op_d, Nt, endpoint=True), u_func_d, n_deg)

    print(r"(Single shooting) | J:{:.3f} | tf:{:.3f}".format(J_d, tf_op_d))
    print(r"(Single shooting) | Xf:{:.3f} | Vf:{:.3f}".format(traj[-1][0], traj[-1][1]))

    # plot the time evolution of the state in a phase space
    plot_phase_space_over_time("phase_space_direct.png", "./result/analytic/", traj, [xi,vi], [xf,vf])

    # plot the time evolution of xt, vt, and ut
    plot_state_over_time("state_direct.png", "./result/analytic/", tf_op_d, Nt, u_func_d, xi, vi, xf, vf, g, None, tc)

    # Collocation method
    N_col = 40

    col_pts, tf_col, u_func_col = optimize_collocation(5.0, N_col, umin, umax, xi, vi, xf, vf, g, False)
    Xf, traj = simulate(tf_col, Nt, u_func_col, xi, vi, g)

    J_col = compute_J(np.linspace(0, tf_col, N_col, endpoint=True), u_func_col, n_deg)

    print(r"(Collocation) | J:{:.3f} | tf:{:.3f}".format(J_col, tf_col))
    print(r"(Collocation) | Xf:{:.3f} | Vf:{:.3f}".format(traj[-1][0], traj[-1][1]))

    # plot the time evolution of the state in a phase space
    plot_phase_space_over_time("phase_space_collocation.png", "./result/analytic/", traj, [xi,vi], [xf,vf])

    # plot the time evolution of xt, vt, and ut
    plot_state_over_time("state_collocation.png", "./result/analytic/", tf_col, Nt, u_func_col, xi, vi, xf, vf, g, None, tc)
