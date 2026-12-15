"""Streamlit web app: interactive drum-skin wave simulator.

Run locally:  streamlit run app.py
"""

import os
import tempfile

import matplotlib

matplotlib.use("Agg")

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import simulate
from solver import WaveSolver

st.set_page_config(page_title="Drum Skin Wave Simulator", page_icon="🥁", layout="wide")

BG = "#0e1117"
COLORS = ["#0b2a6f", "#2563eb", "#60a5fa", "#7d8ea3", "#fbbf24", "#f97316", "#b91c1c"]
COLORSCALE = [[i / (len(COLORS) - 1), c] for i, c in enumerate(COLORS)]

# ---------------------------------------------------------------- controls
with st.sidebar:
    st.header("Drum settings")
    shape = st.radio("Shape", ["circle", "square"], horizontal=True)
    gamma = st.slider("Damping γ", 0.0, 1.5, 0.3, 0.05,
                      help="0 = rings forever; higher = dies out faster")
    c = st.slider("Wave speed c", 0.5, 2.0, 1.0, 0.1)
    st.subheader("Strike")
    sx = st.slider("x position", -0.35, 0.35, 0.15, 0.05)
    sy = st.slider("y position", -0.35, 0.35, 0.10, 0.05)
    width = st.slider("width", 0.03, 0.12, 0.07, 0.01)
    duration = st.slider("Simulated time", 2.0, 10.0, 6.0, 0.5)

params = dict(shape=shape, gamma=gamma, c=c, sx=sx, sy=sy, width=width, duration=duration)


# ---------------------------------------------------------------- solver
def _bilinear(u, xp, yp, dx):
    """Sample grid values u (rows = y, cols = x, domain -0.5..0.5) at points (xp, yp)."""
    fx, fy = (xp + 0.5) / dx, (yp + 0.5) / dx
    j0 = np.clip(np.floor(fx).astype(int), 0, u.shape[1] - 2)
    i0 = np.clip(np.floor(fy).astype(int), 0, u.shape[0] - 2)
    tx, ty = fx - j0, fy - i0
    return ((1 - ty) * ((1 - tx) * u[i0, j0] + tx * u[i0, j0 + 1])
            + ty * ((1 - tx) * u[i0 + 1, j0] + tx * u[i0 + 1, j0 + 1]))


@st.cache_data(show_spinner=False, max_entries=32)
def run_solver(shape, gamma, c, sx, sy, width, duration, n=121, frames=90):
    sim = WaveSolver(n=n, c=c, gamma=gamma, shape=shape)
    sim.strike(sx, sy, width=width)
    steps = max(1, round(duration / frames / sim.dt))

    # Display mesh: polar for the round drum (smooth rim), square grid otherwise.
    if shape == "circle":
        r = np.linspace(0, 0.5, 40)
        th = np.linspace(0, 2 * np.pi, 121)
        R, TH = np.meshgrid(r, th)
        XP, YP = R * np.cos(TH), R * np.sin(TH)
    else:
        XP, YP = np.meshgrid(np.linspace(-0.5, 0.5, 61), np.linspace(-0.5, 0.5, 61))

    zmax = 0.3 * np.abs(sim.u).max()
    e0 = sim.energy()
    zs, ts, es = [], [], []
    for f in range(frames):
        if f:
            sim.step(steps)
        u = _bilinear(sim.u, XP, YP, sim.dx)
        zs.append(np.round(zmax * np.tanh(u / zmax), 4))  # same soft height limit as HD render
        ts.append(sim.t)
        es.append(sim.energy() / e0)
    return XP, YP, zs, np.array(ts), np.array(es), zmax


def drum_figure(x, y, zs, ts, zmax, shape):
    grid = dict(show=True, start=-0.5, end=0.5, size=0.05, color="rgba(10,15,25,0.22)", width=1)

    def surface(z):
        return go.Surface(
            x=x, y=y, z=z, colorscale=COLORSCALE, cmin=-zmax, cmax=zmax, showscale=False,
            hoverinfo="skip",
            lighting=dict(ambient=0.35, diffuse=0.7, specular=0.12, roughness=0.7, fresnel=0.05),
            lightposition=dict(x=-10000, y=-10000, z=20000),
            contours=dict(x=grid, y=grid,
                          z=dict(show=False, project=dict(z=True), usecolormap=True,
                                 start=-zmax, end=zmax, size=zmax / 10)),
        )

    if shape == "circle":
        a = np.linspace(0, 2 * np.pi, 200)
        rx, ry = 0.5 * np.cos(a), 0.5 * np.sin(a)
    else:
        rx, ry = np.array([-.5, .5, .5, -.5, -.5]), np.array([-.5, -.5, .5, .5, -.5])
    rim = go.Scatter3d(x=rx, y=ry, z=np.zeros_like(rx), mode="lines", hoverinfo="skip",
                       line=dict(color="#c9d1d9", width=6), showlegend=False)

    frames = [go.Frame(data=[surface(z)], traces=[0], name=str(i)) for i, z in enumerate(zs)]
    fig = go.Figure(data=[surface(zs[0]), rim], frames=frames)

    play = dict(frame=dict(duration=40, redraw=True), transition=dict(duration=0),
                fromcurrent=True, mode="immediate")
    fig.update_layout(
        height=600, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor=BG,
        font=dict(color="#e6edf3"),
        scene=dict(
            xaxis=dict(visible=False), yaxis=dict(visible=False),
            zaxis=dict(visible=False, range=[-1.4 * zmax, zmax]),
            aspectmode="manual", aspectratio=dict(x=1, y=1, z=0.55),
            camera=dict(eye=dict(x=-0.75, y=-0.95, z=0.6) if shape == "circle"
                        else dict(x=-0.95, y=-1.2, z=0.85)), bgcolor=BG,
        ),
        updatemenus=[dict(
            type="buttons", direction="left", showactive=False, x=0.02, y=0.06, xanchor="left", yanchor="bottom",
            bgcolor="#21262d", bordercolor="#30363d", font=dict(color="#e6edf3"),
            buttons=[dict(label="▶ Play", method="animate", args=[None, play]),
                     dict(label="⏸ Pause", method="animate",
                          args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])],
        )],
        sliders=[dict(
            x=0.2, y=0.06, len=0.78, yanchor="bottom", pad=dict(t=0, b=0),
            currentvalue=dict(prefix="t = ", font=dict(color="#e6edf3")),
            font=dict(color="rgba(0,0,0,0)"), ticklen=0, bgcolor="#21262d", activebgcolor="#f97316",
            steps=[dict(method="animate", label=f"{t:.2f}",
                        args=[[str(i)], dict(frame=dict(duration=0, redraw=True), mode="immediate")])
                   for i, t in enumerate(ts)],
        )],
    )
    return fig


def energy_figure(ts, es, gamma, duration):
    tr = np.linspace(0, duration, 200)
    fig = go.Figure([
        go.Scatter(x=tr, y=np.exp(-2 * gamma * tr), name="theory e<sup>−2γt</sup>",
                   line=dict(color="#8b949e", dash="dash")),
        go.Scatter(x=ts, y=es, name="simulation", line=dict(color="#ff7b72", width=3)),
    ])
    fig.update_layout(
        height=300, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor=BG, plot_bgcolor="#161b22",
        font=dict(color="#e6edf3"), title="Energy decay",
        xaxis=dict(title="time", gridcolor="#30363d"),
        yaxis=dict(title="energy / initial", range=[0, 1.05], gridcolor="#30363d"),
        legend=dict(x=0.98, y=0.98, xanchor="right", bgcolor="rgba(0,0,0,0)"),
    )
    return fig


# ---------------------------------------------------------------- HD renders
def _render_args(p, extra):
    return simulate.build_parser().parse_args([
        "--shape", p["shape"], "--gamma", str(p["gamma"]), "--c", str(p["c"]),
        "--strike", str(p["sx"]), str(p["sy"]), "--width", str(p["width"]),
        "--duration", str(p["duration"]), *extra,
    ])


@st.cache_data(show_spinner=False, max_entries=32)
def hd_still(p, t):
    path = os.path.join(tempfile.mkdtemp(), "still.png")
    simulate.run(_render_args(p, ["--still", str(t), "--save", path]))
    with open(path, "rb") as f:
        return f.read()


@st.cache_data(show_spinner=False, max_entries=8)
def hd_video(p):
    path = os.path.join(tempfile.mkdtemp(), "drum.mp4")
    simulate.run(_render_args(p, ["--frames", "120", "--fps", "24", "--plot-res", "110",
                                  "--dpi", "90", "--save", path]))
    with open(path, "rb") as f:
        return f.read()


# ---------------------------------------------------------------- page
st.title("🥁 Vibrating Drum Skin")
st.markdown(
    "The damped 2D wave equation $u_{tt} + 2\\gamma u_t = c^2 \\nabla^2 u$, solved with "
    "finite differences in NumPy. Change the settings in the sidebar, then press **Play**. "
    "Drag to rotate, scroll to zoom."
)

tab_live, tab_hd, tab_math = st.tabs(["Interactive 3D", "HD render", "How it works"])

with tab_live:
    with st.spinner("Solving…"):
        x, y, zs, ts, es, zmax = run_solver(**params)
    st.plotly_chart(drum_figure(x, y, zs, ts, zmax, shape), width="stretch",
                    config={"displaylogo": False})
    st.plotly_chart(energy_figure(ts, es, gamma, duration), width="stretch",
                    config={"displaylogo": False})

with tab_hd:
    st.caption("Rendered with Matplotlib: lit surface, woven membrane texture, contour shadow.")
    t = st.slider("Time", 0.0, float(duration), min(1.0, duration), 0.05)
    with st.spinner("Rendering frame…"):
        st.image(hd_still(params, t), width="stretch")
    st.divider()
    if st.button("🎬 Render HD video (about a minute)"):
        with st.spinner("Rendering video… this runs on a small CPU, please wait"):
            video = hd_video(params)
        st.video(video)
        st.download_button("Download MP4", video, file_name="drum.mp4", mime="video/mp4")

with tab_math:
    st.markdown(r"""
**Equation.** Displacement $u(x,y,t)$ of a membrane clamped at its rim:
$$u_{tt} + 2\gamma\,u_t = c^2\,(u_{xx} + u_{yy})$$

**Discretisation.** Central differences in time, 5-point Laplacian in space:
$$u^{n+1} = \frac{2u^n - (1-\gamma\Delta t)\,u^{n-1} + (c\,\Delta t)^2\,\nabla_h^2 u^n}{1+\gamma\Delta t}$$

**Stability.** Explicit schemes blow up unless the Courant number $c\,\Delta t/\Delta x \le 1/\sqrt{2}$.
The solver uses 0.5.

**Validation.** Unit tests compare the square drum's (1,1) mode with the exact solution
$e^{-\gamma t}(\cos\omega_d t + \tfrac{\gamma}{\omega_d}\sin\omega_d t)$ (max error < 0.005), check energy
conservation with no damping, and confirm the $e^{-2\gamma t}$ energy decay shown in the chart.
""")
