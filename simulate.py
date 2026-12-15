"""Animate a vibrating drum skin in 3D.

Examples
    python simulate.py                                  # live window, circular drum
    python simulate.py --shape square --gamma 0.1
    python simulate.py --save drum.mp4                  # crisp video (needs ffmpeg)
    python simulate.py --save drum.gif
    python simulate.py --still 1.0 --save frame.png     # single high-res image
"""

import argparse
import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.colors import LightSource, LinearSegmentedColormap

from solver import WaveSolver

# NaN cells outside the round rim trigger a harmless projection warning in mplot3d.
warnings.filterwarnings("ignore", category=RuntimeWarning, module="mpl_toolkits")

THEMES = {
    "dark": dict(bg="#0e1117", panel="#161b22", fg="#e6edf3", grid="#30363d",
                 rim="#c9d1d9", sim="#ff7b72", ref="#8b949e"),
    "light": dict(bg="#ffffff", panel="#ffffff", fg="#1f2328", grid="#d0d7de",
                  rim="#57606a", sim="#cf222e", ref="#8c959f"),
}

# Deep blue (trough) -> slate membrane at rest -> amber (crest).
DRUM_CMAP = LinearSegmentedColormap.from_list(
    "drum", ["#0b2a6f", "#2563eb", "#60a5fa", "#7d8ea3", "#fbbf24", "#f97316", "#b91c1c"])


def build_parser():
    p = argparse.ArgumentParser(description="2D damped wave equation on a drum skin")
    p.add_argument("--shape", choices=["circle", "square"], default="circle")
    p.add_argument("--n", type=int, default=161, help="grid points per side")
    p.add_argument("--c", type=float, default=1.0, help="wave speed")
    p.add_argument("--gamma", type=float, default=0.3, help="damping rate")
    p.add_argument("--strike", type=float, nargs=2, default=[0.15, 0.1], metavar=("X", "Y"),
                   help="where the drum is hit (domain spans -0.5..0.5)")
    p.add_argument("--width", type=float, default=0.07, help="width of the strike")
    p.add_argument("--duration", type=float, default=6.0, help="simulated time")
    p.add_argument("--frames", type=int, default=180)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--zscale", type=float, default=0.3,
                   help="display height as a fraction of the strike (smaller = taller waves)")
    p.add_argument("--plot-res", type=int, default=160, help="max surface cells per side")
    p.add_argument("--theme", choices=THEMES, default="dark")
    p.add_argument("--dpi", type=int, default=110)
    p.add_argument("--still", type=float, metavar="T", help="render one frame at time T")
    p.add_argument("--save", help="output .mp4, .gif or (with --still) .png; omit to show a window")
    return p


def run(args):
    """Render according to parsed arguments (also used by the web app)."""
    th = THEMES[args.theme]
    sim = WaveSolver(n=args.n, c=args.c, gamma=args.gamma, shape=args.shape)
    sim.strike(*args.strike, width=args.width)
    steps_per_frame = max(1, round(args.duration / args.frames / sim.dt))

    # Surface grid (subsampled only if the solver grid is finer than --plot-res).
    k = max(1, int(np.ceil((args.n - 1) / args.plot_res)))
    Xs, Ys = sim.X[::k, ::k], sim.Y[::k, ::k]
    R = sim.length / 2
    inside = (Xs**2 + Ys**2 <= R**2) if args.shape == "circle" else np.ones_like(Xs, bool)
    zmax = args.zscale * np.abs(sim.u).max()
    floor = -1.4 * zmax
    light = LightSource(azdeg=225, altdeg=40)
    spacing = Xs[0, 1] - Xs[0, 0]
    step = max(2, Xs.shape[0] // 24)
    idx = np.arange(Xs.shape[0])
    weave = (idx[:, None] % step == 0) | (idx[None, :] % step == 0)

    # ------------------------------------------------------------ figure setup
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": th["fg"],
                         "axes.labelcolor": th["fg"], "xtick.color": th["fg"],
                         "ytick.color": th["fg"], "axes.edgecolor": th["grid"]})
    fig = plt.figure(figsize=(13, 6), facecolor=th["bg"])
    gs = fig.add_gridspec(1, 2, width_ratios=[1.7, 1], left=0.0, right=0.96,
                          bottom=0.12, top=0.9, wspace=0.02)
    ax3d = fig.add_subplot(gs[0], projection="3d", facecolor=th["bg"])
    axe = fig.add_subplot(gs[1], facecolor=th["panel"])

    ax3d.set(xlim=(-R, R), ylim=(-R, R), zlim=(floor, zmax))
    ax3d.set_box_aspect((1, 1, 0.6), zoom=1.3 if args.shape == "circle" else 1.0)
    ax3d.view_init(elev=30, azim=-58)
    ax3d.set_axis_off()

    # Static scenery: the rim (and a faint copy on the floor under it).
    if args.shape == "circle":
        a = np.linspace(0, 2 * np.pi, 300)
        rx, ry = R * np.cos(a), R * np.sin(a)
    else:
        rx = np.array([-R, R, R, -R, -R])
        ry = np.array([-R, -R, R, R, -R])
    ax3d.plot(rx, ry, np.full_like(rx, floor), color=th["grid"], lw=1)
    ax3d.plot(rx, ry, np.zeros_like(rx), color=th["rim"], lw=3, zorder=10)

    title = fig.text(0.31, 0.93, "", ha="center", fontsize=13, color=th["fg"])

    # Energy panel: measured energy against the e^(-2 gamma t) envelope.
    times, energies = [sim.t], [sim.energy()]
    e0 = energies[0]
    t_ref = np.linspace(0, args.duration, 300)
    axe.plot(t_ref, np.exp(-2 * args.gamma * t_ref), "--", color=th["ref"], lw=1.5,
             label=r"theory  $e^{-2\gamma t}$")
    (line,) = axe.plot([], [], color=th["sim"], lw=2.5, label="simulation")
    (dot,) = axe.plot([], [], "o", color=th["sim"], ms=7)
    axe.set(xlim=(0, args.duration), ylim=(0, 1.05), xlabel="time",
            ylabel="energy / initial energy")
    axe.set_title("Energy decay", color=th["fg"], fontsize=13)
    axe.grid(color=th["grid"], lw=0.6)
    for s in axe.spines.values():
        s.set_color(th["grid"])
    leg = axe.legend(loc="upper right", frameon=False)
    for t in leg.get_texts():
        t.set_color(th["fg"])

    dynamic = []

    def draw(frame):
        if frame > 0:
            sim.step(steps_per_frame)
            times.append(sim.t)
            energies.append(sim.energy())
        for art in dynamic:
            art.remove()
        dynamic.clear()

        # Soft-limit the height so big peaks are rounded rather than flat-topped.
        u = sim.u[::k, ::k]
        Zf = zmax * np.tanh(u / zmax)
        Zf[~inside] = 0.0
        rgb = light.shade(Zf, cmap=DRUM_CMAP, vmin=-zmax, vmax=zmax, blend_mode="soft",
                          vert_exag=0.35, dx=spacing, dy=spacing)
        rgb[weave, :3] *= 0.8  # woven-membrane texture baked into the colours
        Z = np.where(inside, Zf, np.nan)

        levels = np.linspace(-zmax, zmax, 22)
        dynamic.append(ax3d.contour(Xs, Ys, Z, zdir="z", offset=floor, levels=levels,
                                    cmap=DRUM_CMAP, vmin=-zmax, vmax=zmax, linewidths=1.0))
        dynamic.append(ax3d.plot_surface(Xs, Ys, Z, facecolors=rgb, rstride=1, cstride=1,
                                         linewidth=0, antialiased=False, shade=False))

        title.set_text(f"{args.shape} drum    t = {sim.t:4.2f}    "
                       f"c = {args.c:g}    $\\gamma$ = {args.gamma:g}")
        line.set_data(times, np.array(energies) / e0)
        dot.set_data([times[-1]], [energies[-1] / e0])
        return dynamic + [line, dot, title]

    if args.still is not None:
        frames_needed = int(round(args.still / (steps_per_frame * sim.dt)))
        for f in range(frames_needed + 1):
            if f > 0:
                sim.step(steps_per_frame)
                times.append(sim.t)
                energies.append(sim.energy())
        draw(0)
        out = args.save or "still.png"
        fig.savefig(out, dpi=args.dpi * 1.5, facecolor=th["bg"])
        plt.close(fig)
        print(f"saved {out}")
        return out

    anim = FuncAnimation(fig, draw, frames=args.frames, interval=1000 / args.fps, blit=False)

    if args.save:
        if args.save.endswith(".gif"):
            writer = PillowWriter(fps=args.fps)
        else:
            writer = FFMpegWriter(fps=args.fps, codec="libx264", bitrate=-1,
                                  extra_args=["-crf", "18", "-preset", "veryfast",
                                              "-pix_fmt", "yuv420p"])
        anim.save(args.save, writer=writer, dpi=args.dpi, savefig_kwargs={"facecolor": th["bg"]})
        plt.close(fig)
        print(f"saved {args.save}")
        return args.save
    plt.show()


if __name__ == "__main__":
    run(build_parser().parse_args())
