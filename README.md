# Wave Equation Simulator

A vibrating drum skin, simulated from scratch. The damped 2D wave equation is solved on a grid with finite differences and animated as a 3D surface, with a live plot of the energy draining out of it.

![demo](demo.gif)

Full-quality video: [`demo.mp4`](demo.mp4)

**Live demo:** https://wave-drum.streamlit.app

## Rendering

- **Lit surface:** hill-shading from a fixed light source (`matplotlib.colors.LightSource`) so crests and troughs read as real 3D shape.
- **Membrane texture:** a woven grid baked into the surface colours, so it bends with the drum and is hidden correctly behind peaks.
- **Contour shadow:** contour lines of the displacement projected onto the floor.
- **Diverging colour map:** blue troughs, slate membrane at rest, amber crests.
- **Soft height limit:** displayed height is `zmax * tanh(u / zmax)`, so tall early peaks round off instead of being clipped flat.
- **Dark and light themes;** H.264 MP4 output at CRF 18.

## The math

The membrane's displacement $u(x, y, t)$ obeys

$$u_{tt} + 2\gamma\, u_t = c^2 \left(u_{xx} + u_{yy}\right)$$

where $c$ is the wave speed and $\gamma$ is the damping rate. The rim is clamped ($u = 0$ on the boundary). A circular drum is a square grid with everything outside the rim masked out.

Central differences in time and the 5-point Laplacian in space give an explicit update:

$$u^{n+1} = \frac{2u^n - (1 - \gamma\Delta t)\,u^{n-1} + (c\,\Delta t)^2\, \nabla_h^2 u^n}{1 + \gamma\Delta t}$$

The scheme is second-order accurate and stable when the Courant number $c\,\Delta t / \Delta x \le 1/\sqrt{2}$. The solver checks this and refuses unstable settings. The first step uses a Taylor expansion for $u^{-1}$, so it is second-order accurate too.

## Validation

`test_solver.py` checks the code against results worked out by hand:

| Test | Expected |
|---|---|
| (1,1) mode of a square drum, with and without damping | follows the exact solution $e^{-\gamma t}\left(\cos\omega_d t + \tfrac{\gamma}{\omega_d}\sin\omega_d t\right)$, $\omega_d = \sqrt{2\pi^2c^2/L^2 - \gamma^2}$; max error < 0.005 |
| Undamped drum | energy conserved to within 2% |
| Damped drum | energy decays at rate $2\gamma$ |
| Rim | stays at exactly zero |
| Courant number > $1/\sqrt{2}$ | rejected |

## Run it

```bash
pip install -r requirements.txt
python simulate.py                                # opens an animated window
python simulate.py --shape square --gamma 0.1
python simulate.py --save drum.mp4               # crisp video (needs ffmpeg)
python simulate.py --still 1.0 --save frame.png   # one high-res frame
pytest                                        # run the checks
```

| Option | Default | Meaning |
|---|---|---|
| `--shape` | `circle` | `circle` or `square` |
| `--gamma` | `0.3` | damping rate (0 = rings forever) |
| `--c` | `1.0` | wave speed |
| `--strike X Y` | `0.15 0.1` | where the drum is hit (domain spans -0.5 to 0.5) |
| `--width` | `0.07` | size of the strike |
| `--n` | `161` | grid points per side |
| `--duration` | `6.0` | simulated time |
| `--frames`, `--fps` | `180`, `30` | animation length and speed |
| `--zscale` | `0.3` | display height scale (smaller = taller waves) |
| `--plot-res` | `160` | max surface cells per side |
| `--theme` | `dark` | `dark` or `light` |
| `--dpi` | `110` | output resolution |
| `--still T` | none | render a single frame at time T |
| `--save` | none | write `.mp4` (needs ffmpeg), `.gif`, or `.png` with `--still` |

## Web app

`app.py` is a Streamlit app with three tabs:

- **Interactive 3D:** a Plotly surface you can rotate, zoom, play and scrub through. It has the same lighting and woven-grid texture as the HD render.
- **HD render:** the Matplotlib renderer. It shows a single frame at any time you pick and can make an MP4 video to download.
- **How it works:** the equations and how the solver is checked.

```bash
streamlit run app.py
```

### Deploy (free) on Streamlit Community Cloud

1. Push this folder to a public GitHub repo.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub. Click **Create app**, then choose to deploy a public app from GitHub.
3. Pick the repo, branch `main`, and main file `app.py`. Set a custom URL such as `wave-drum`, then click **Deploy**.

`packages.txt` installs ffmpeg, which the HD video needs. The `Dockerfile` is only needed to run the app in a container yourself, for example on a paid Hugging Face Space.

## Files

- `app.py`: Streamlit web app (Plotly interactive view + Matplotlib HD render)
- `packages.txt`: system packages for Streamlit Community Cloud (ffmpeg)
- `Dockerfile`: optional container build
- `solver.py`: the `WaveSolver` class (NumPy only, fully vectorised)
- `simulate.py`: command-line interface and the Matplotlib 3D animation
- `test_solver.py`: checks against the exact solutions
- `demo.mp4`, `demo.gif`, `preview.png`: sample output
