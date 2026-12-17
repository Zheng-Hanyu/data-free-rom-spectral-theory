"""Interactive studio.

Slot 0 is the full-order reference; each learned model gets its own slot with its own
decoder, latent state and reduced integrator, so an Original/DNI pair can be compared
side by side under exactly the same forcing. A linear-modal baseline can be added as the
last slot. The right-hand panel shows the quantity the project is about: the spectrum of
the pull-back metric G = J^T M J against the physical stiffness spectrum and the theory.

The UI is drawn in English on purpose: Polyscope's ImGui font atlas has no CJK glyphs and
the Python binding for adding one is not usable, so Chinese labels would render as boxes.
"""

import json
import os
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp
import polyscope as ps
import polyscope.imgui as psim

from ..config import DTYPE
from ..learning.decoder import decode
from ..learning.trainer import load_params
from ..simulation import make_stepper, identity_decode, relax, hessian
from ..simulation.modal import make_linear_decode, modal_basis
from ..evaluation.metrics import metric_matrices, sample_latents

BG = (0.055, 0.065, 0.085)
INK = (232, 236, 242)
DIM = (150, 160, 176)
ACCENT = (40, 155, 133)        # teal, matches the figures
AMBER = (198, 149, 87)
PANEL_BG = (16, 19, 25)
CHIP_BG = (20, 24, 31)


def rgba(c, a=255):
    """Packed u32 colour for the draw list."""
    return psim.IM_COL32(int(c[0]), int(c[1]), int(c[2]), int(a))


def frgba(c, a=1.0):
    """Float RGBA tuple for TextColored."""
    return (c[0] / 255.0, c[1] / 255.0, c[2] / 255.0, a)


def uv_sphere(radius, n=24):
    """Vertices and faces of a UV sphere, used to draw the ball of the cloth scene."""
    u = np.linspace(0.0, 2.0 * np.pi, n)
    v = np.linspace(0.0, np.pi, n // 2 + 1)
    V = np.stack(np.meshgrid(u, v, indexing="ij"), axis=-1).reshape(-1, 2)
    V = np.stack([np.cos(V[:, 0]) * np.sin(V[:, 1]),
                  np.cos(V[:, 1]),
                  np.sin(V[:, 0]) * np.sin(V[:, 1])], axis=-1) * radius
    F = []
    for i in range(n - 1):
        for j in range(n // 2):
            a, b = i * (n // 2 + 1) + j, (i + 1) * (n // 2 + 1) + j
            F.append((a, b, b + 1))
            F.append((a, b + 1, a + 1))
    return V, np.asarray(F, dtype=np.int32)


def entropy_rank(g):
    g = np.sort(np.maximum(np.asarray(g, dtype=float), 0.0))[::-1]
    p = g / max(g.sum(), 1e-30)
    nz = p > 0
    return float(np.exp(-np.sum(p[nz] * np.log(p[nz]))))


def _turbo_lut(n=32):
    """Colour stops for the strain colourbar, matching Polyscope's turbo colormap."""
    try:
        import matplotlib
        cmap = matplotlib.colormaps["turbo"]
        return [tuple(int(255 * v) for v in cmap(t)[:3]) for t in np.linspace(0, 1, n)]
    except Exception:
        stops = [(48, 18, 59), (40, 125, 238), (38, 220, 160), (200, 240, 60),
                 (250, 160, 30), (220, 40, 20)]
        xs = np.linspace(0, len(stops) - 1, n)
        out = []
        for x in xs:
            i = min(int(x), len(stops) - 2)
            f = x - i
            out.append(tuple(int(stops[i][k] * (1 - f) + stops[i + 1][k] * f)
                             for k in range(3)))
        return out


class ReducedModel:
    """One learned subspace with its own decoder, latent state and reduced integrator."""

    def __init__(self, run, system, h, maxiter):
        self.run = run
        self.name = os.path.basename(os.path.normpath(run)) or run
        with open(os.path.join(run, "config.json")) as fh:
            self.cfg = json.load(fh)
        self.params = load_params(os.path.join(run, "model.npz"), self.cfg["n_layers"])
        self.d = self.cfg["latent_dim"]
        self.step = make_stepper(system, lambda z: decode(self.params, z, 1.0),
                                 h=h, maxiter=maxiter)
        self.reset()

    @property
    def short(self):
        """A two-word label for the overlay chip."""
        tag = "DNI" if "sigma_dnorm" in self.name else "Original"
        if "lamdnorm" in self.name:
            tag = "lambda(d)"
        return f"{tag}  d={self.d}"

    def reset(self):
        self.z = jnp.zeros(self.d, dtype=DTYPE)
        q0 = self.params["base"]
        self.q_t, self.q_tm1 = q0, q0

    def advance(self, force):
        self.z, q_new, _, _ = self.step(self.z, self.z, self.q_t, self.q_tm1, force)
        self.q_tm1, self.q_t = self.q_t, q_new


class Studio:
    def __init__(self, system, models, h=0.05, maxiter=150, use_modal=False, offset=None):
        self.system = system
        self.h = h
        self.maxiter = maxiter
        self.use_modal = use_modal
        self.dim = system.dim
        self.n_free = system.n_free
        self.spacing = offset if offset is not None else self._default_spacing()

        self.reduced = [ReducedModel(m, system, h, maxiter) for m in models]
        self.n_slots = 1 + len(self.reduced) + (1 if use_modal else 0)
        self.slot_names = ["full-order"] + [m.name for m in self.reduced]
        self.slot_short = ["Full-order"] + [m.short for m in self.reduced]
        if use_modal:
            self.slot_names.append("linear-modal")
            self.slot_short.append(f"Linear modal  d={self.reduced[0].d}")

        self.active = 0
        self.running = False
        self.step_count = 0
        self.force = np.zeros(system.n_full)
        self.force_scale = 0.0
        self.grab_strength = 0.0
        self.show = [True] * self.n_slots
        self.color_by_strain = True
        self.show_edges = False
        self.show_ps_panels = False
        self.strain_scale = None
        self.energy_history = []
        self.last_step_ms = 0.0
        self.spectrum = None
        self.branches = None
        self.shot_dir = "figures"
        self._turbo = _turbo_lut()
        self.full_step = make_stepper(system, identity_decode, h=h, maxiter=maxiter)
        self.q_full = [self.reduced[0].params["base"], self.reduced[0].params["base"]]
        if use_modal:
            self._setup_modal()

    # -- setup -----------------------------------------------------------------
    def _default_spacing(self):
        rest = np.asarray(self.system.rest_positions())
        return float(np.max(rest[:, 0]) - np.min(rest[:, 0])) * 1.35 + 0.2

    def _setup_modal(self):
        m = self.reduced[0]
        rng = np.random.default_rng(0)
        q_eq, _, _ = relax(self.system, m.params["base"]
                           + jnp.asarray(rng.normal(size=m.params["base"].size) * 1e-3))
        phi, _ = modal_basis(self.system, q_eq, m.d)
        self.mod_decode = make_linear_decode(q_eq, phi)
        self.mod_step = make_stepper(self.system, self.mod_decode, h=self.h,
                                     maxiter=self.maxiter)
        self.z_mod = jnp.zeros(m.d, dtype=DTYPE)
        self.q_mod = [q_eq, q_eq]

    def reset_all(self):
        for m in self.reduced:
            m.reset()
        self.q_full = [self.reduced[0].params["base"], self.reduced[0].params["base"]]
        if self.use_modal:
            self._setup_modal()
        self.step_count = 0
        self.energy_history = []
        self.spectrum = None
        self._update_energy_map()

    def compute_branches(self):
        """Projection error of the two buckled equilibria, for the bistable bar."""
        from ..simulation.lbfgs import lbfgs

        m = self.reduced[self.active]
        q0 = m.params["base"]
        mass = self.system.mass_free
        rest = self.system.init_state[self.system.free_idx]
        out = {}
        for tag, sign in (("up", +1.0), ("down", -1.0)):
            push = np.zeros_like(np.asarray(q0))
            push[1::2] = sign * 0.02
            q_eq, _, _ = relax(self.system, q0 + jnp.asarray(push), maxiter=4000)
            denom = float(jnp.sqrt(jnp.sum(mass * (q_eq - rest) ** 2)))

            def obj(z, target=q_eq):
                return 0.5 * jnp.sum(mass * (decode(m.params, z, 1.0) - target) ** 2)

            inits = jax.random.normal(jax.random.PRNGKey(0), (64, m.d))
            fits = jax.vmap(lambda z0: lbfgs(obj, z0, maxiter=600)[0])(inits)
            best = float(jnp.min(jax.vmap(obj)(fits)))
            out[tag] = float(np.sqrt(2.0 * best)) / max(denom, 1e-12)
        self.branches = out
        return out

    def compute_spectrum(self, index=None):
        """Physical stiffness spectrum, theory prediction and the measured metric spectrum."""
        import scipy.linalg

        scripts = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))))), "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        from e4_full_spectrum import solve_full_spectrum

        m = self.reduced[self.active if index is None else index]
        q0 = m.params["base"]
        rng = np.random.default_rng(0)
        q_eq, _, _ = relax(self.system, q0 + jnp.asarray(rng.normal(size=q0.size) * 1e-3),
                           maxiter=2000)
        H = hessian(self.system, q_eq)
        H = 0.5 * (H + H.T)
        M = np.asarray(self.system.mass_free, dtype=np.float64)
        mu, _ = scipy.linalg.eigh(H, np.diag(M))
        k = np.maximum(mu, 0.0)[:m.d]

        sol = solve_full_spectrum(k, m.d, m.cfg["sigma"], m.cfg["lam"],
                                  batch=m.cfg["batch_size"], rho=1.0,
                                  n_train=2**14, n_val=2**15, n_random=1)
        z = sample_latents(64, m.d, seed=2027)
        G = np.asarray(metric_matrices(m.params, self.system, z))
        meas = np.linalg.eigvalsh(G.mean(axis=0))[::-1]
        point = np.mean([entropy_rank(np.linalg.eigvalsh(g)) for g in G])
        self.spectrum = {
            "model": m.name, "k": k, "pred": np.asarray(sol["spectrum"]), "meas": meas,
            "pred_reff": sol["entropy_eff_rank"], "meas_reff": entropy_rank(meas),
            "meas_pointwise_reff": float(point), "equal_m": sol["equal_scale"]["m"],
        }

    def _update_energy_map(self, n=41, bound=3.0):
        m = self.reduced[self.active]
        g = np.linspace(-bound, bound, n)
        zs = np.zeros((n * n, m.d))
        zs[:, 0] = np.tile(g, n)
        if m.d > 1:
            zs[:, 1] = np.repeat(g, n)
        q = jax.vmap(lambda zz: decode(m.params, zz, 1.0))(jnp.asarray(zs, dtype=DTYPE))
        e = np.asarray(jax.vmap(lambda qq: self.system.potential_energy(qq))(q))
        self.energy_map = (g, e.reshape(n, n))

    # -- simulation ------------------------------------------------------------
    def _advance(self):
        t0 = time.time()
        f = jnp.asarray(self.force, dtype=DTYPE)
        for m in self.reduced:
            m.advance(f)
        if self.show[0]:
            _, q_new, _, _ = self.full_step(self.q_full[0], self.q_full[1],
                                            self.q_full[0], self.q_full[1], f)
            self.q_full = [q_new, self.q_full[0]]
        if self.use_modal and self.show[-1]:
            self.z_mod, q_new, _, _ = self.mod_step(self.z_mod, self.z_mod,
                                                    self.q_mod[0], self.q_mod[1], f)
            self.q_mod = [q_new, self.q_mod[0]]
        self.step_count += 1
        self.last_step_ms = (time.time() - t0) * 1e3
        self.energy_history.append(
            float(self.system.potential_energy(self.reduced[self.active].q_t)))
        self.energy_history = self.energy_history[-400:]

    def _positions(self, q, slot):
        pos = np.array(self.system.positions(q))
        if self.dim == 2:
            pos = np.concatenate([pos, np.zeros((len(pos), 1))], axis=1)
        pos[:, 0] += slot * self.spacing
        return pos

    def _state(self, slot):
        if slot == 0:
            return self.q_full[0]
        if slot <= len(self.reduced):
            return self.reduced[slot - 1].q_t
        return self.q_mod[0]

    # -- polyscope -------------------------------------------------------------
    def run(self, frames=None, shot=None, warmup=0):
        """Open the window. With ``frames`` set, build the scene and drive the callback that
        many times without entering the render loop (used for headless smoke tests).
        With ``shot`` set, run the real render loop, stop after ``warmup`` simulation steps
        and print READY so an external screen grab can capture the UI."""
        ps.init()
        ps.set_up_dir("y_up")
        ps.set_background_color(BG)
        ps.set_ground_plane_mode("shadow_only")
        ps.set_open_imgui_window_for_user_callback(False)
        ps.set_build_default_gui_panels(self.show_ps_panels)
        ps.set_window_size(1680, 960)
        self.reset_all()
        rest = self._positions(self.reduced[0].params["base"], 0)
        faces = np.asarray(self.system.faces)
        self.meshes = []
        for name in self.slot_names:
            m = ps.register_surface_mesh(name, rest, faces)
            m.set_smooth_shade(True)
            m.add_scalar_quantity("strain", np.zeros(len(rest)), defined_on="vertices",
                                  cmap="turbo", enabled=True)
            self.meshes.append(m)
        self.balls = []
        if hasattr(self.system, "ball_radius"):
            V, F = uv_sphere(self.system.ball_radius)
            for i in range(self.n_slots):
                b = ps.register_surface_mesh(f"ball {i}", V, F)
                b.set_smooth_shade(True)
                self.balls.append(b)
        self._frame_camera()
        self._register_energy_map()
        ps.set_user_callback(self._callback)
        if frames is not None:
            self.running = True
            for _ in range(frames):
                self._callback()
            self.compute_spectrum()
            self._callback()
            s = self.spectrum
            print(f"spectrum [{s['model']}]: measured r_eff={s['meas_reff']:.2f} "
                  f"(pointwise {s['meas_pointwise_reff']:.2f})  theory={s['pred_reff']:.2f}  "
                  f"equal-scale m*={s['equal_m']}")
            try:
                os.makedirs(self.shot_dir, exist_ok=True)
                path = os.path.join(self.shot_dir, f"studio_{self.system.name}.png")
                ps.screenshot(path)
                print("screenshot:", path)
            except Exception as exc:
                print("screenshot skipped:", exc)
            e = float(self.system.potential_energy(self.reduced[0].q_t))
            print(f"selftest ok: {self.step_count} steps, E={e:.4e}, "
                  f"{self.last_step_ms:.1f} ms/step")
            return
        if shot is not None:
            self.running = True
            self._shot = (shot, warmup)
        ps.show()

    def _layout(self):
        """Bounding box of the whole scene, and where the latent energy map goes.

        ``map_lo`` is the *centre* of the energy map: its grid spans ``map_lo +- size/2`` in
        the two in-plane directions, which is what ``_register_energy_map`` actually builds.
        """
        q0 = self.reduced[0].params["base"]
        pts = np.concatenate([self._positions(q0, i) for i in range(self.n_slots)])
        lo, hi = pts.min(axis=0).copy(), pts.max(axis=0).copy()
        size = 0.34 * float(hi[0] - lo[0])
        gap = 0.06 * float(hi[0] - lo[0])
        if self.dim == 2:
            centre = np.array([0.5 * (lo[0] + hi[0]), lo[1] - gap - 0.5 * size, lo[2]])
            half = np.array([0.5 * size, 0.5 * size, 0.0])
        else:
            centre = np.array([0.5 * (lo[0] + hi[0]), lo[1] - gap - 0.5 * size,
                               0.5 * (lo[2] + hi[2])])
            half = np.array([0.5 * size, 0.0, 0.5 * size])
        self.map_box = (centre, size)
        return np.minimum(lo, centre - half), np.maximum(hi, centre + half)

    def _frame_camera(self):
        """Frame the scene in the free area between the two panels.

        The right-hand panel covers the last 400 px, so the scene is panned left and pulled
        back a little; without this the last slot slides underneath the panel.
        """
        lo, hi = self._layout()
        center = 0.5 * (lo + hi)
        ext = float((hi - lo).max())
        pan = np.array([0.10 * ext, 0.0, 0.0])
        offset = (np.array([0.0, 0.02 * ext, 1.26 * ext]) if self.dim == 2
                  else np.array([0.0, 0.42 * ext, 1.26 * ext]))
        ps.look_at(center + pan + offset, center + pan, False)

    def _register_energy_map(self):
        if self.energy_map is None or not hasattr(self, "map_box"):
            return
        g, e = self.energy_map
        n = len(g)
        centre, size = self.map_box
        map_lo = centre
        scale = size / (2.0 * g[-1])
        u, v = np.tile(g, n) * scale, np.repeat(g, n) * scale
        if self.dim == 2:
            V = np.stack([map_lo[0] + u, map_lo[1] + v, np.zeros(n * n)], axis=-1)
        else:
            V = np.stack([map_lo[0] + u, np.full(n * n, map_lo[1]), map_lo[2] + v], axis=-1)
        F = []
        for i in range(n - 1):
            for j in range(n - 1):
                a, b = i * n + j, (i + 1) * n + j
                F.append((a, b, b + 1))
                F.append((a, b + 1, a + 1))
        m = ps.register_surface_mesh("latent energy map", V, np.asarray(F, dtype=np.int32))
        m.add_scalar_quantity("E_pot", e.ravel(), defined_on="vertices", cmap="magma",
                              enabled=True)
        self.map_mesh = m

    # -- overlay ---------------------------------------------------------------
    def _project(self, p):
        """World point to window pixel coordinates, or None if it is behind the camera."""
        cam = ps.get_view_camera_parameters()
        pc = np.asarray(cam.get_view_mat()) @ np.append(np.asarray(p, dtype=float), 1.0)
        if pc[2] > -1e-6:
            return None
        f = 1.0 / np.tan(np.deg2rad(cam.get_fov_vertical_deg()) / 2.0)
        W, H = ps.get_window_size()
        nx = (pc[0] / -pc[2]) * f / cam.get_aspect()
        ny = (pc[1] / -pc[2]) * f
        return (nx * 0.5 + 0.5) * W, (1.0 - (ny * 0.5 + 0.5)) * H

    def _chip(self, dl, x, y, title, sub, accent):
        """A small rounded label: accent bar, bold-ish title, dimmer subtitle."""
        tw, th = psim.CalcTextSize(title)
        sw, sh = psim.CalcTextSize(sub)
        w = max(tw, sw) + 26
        h = th + sh + 14
        x0, y0 = x - w / 2, y - h
        dl.AddRectFilled((x0, y0), (x0 + w, y0 + h), rgba(CHIP_BG, 225), 6.0)
        dl.AddRectFilled((x0, y0), (x0 + 4, y0 + h), rgba(accent), 3.0)
        dl.AddText((x0 + 14, y0 + 5), rgba(INK), title)
        dl.AddText((x0 + 14, y0 + 7 + th), rgba(DIM), sub)

    def _overlay(self):
        """Title banner, per-slot chips and the strain colourbar, drawn under the panels."""
        dl = psim.GetBackgroundDrawList()
        W, H = ps.get_window_size()

        dl.AddRectFilled((0, 0), (W, 46), rgba(PANEL_BG, 215))
        dl.AddRectFilled((0, 46), (W, 47), rgba(ACCENT, 200))
        dl.AddText((22, 8), rgba(INK),
                   "Data-Free Reduced-Order Kinematics  /  spectral theory of the "
                   "effective dimension")
        dl.AddText((22, 27), rgba(DIM),
                   f"system {self.system.name}   free DOFs {self.n_free}   "
                   f"step {self.step_count}   {self.last_step_ms:.1f} ms/step   "
                   f"{'running' if self.running else 'paused'}")

        for i in range(self.n_slots):
            if not self.show[i]:
                continue
            q = self._state(i)
            if q is None:
                continue
            pos = self._positions(q, i)
            top = np.array([pos[:, 0].mean(), pos[:, 1].max(), pos[:, 2].mean()])
            top[1] += 0.10 * float(pos[:, 1].max() - pos[:, 1].min() + 1e-9)
            s = self._project(top)
            if s is None:
                continue
            e = float(self.system.potential_energy(q))
            accent = AMBER if i == 0 else (ACCENT if "DNI" in self.slot_short[i] else DIM)
            self._chip(dl, s[0], s[1], self.slot_short[i], f"E_pot {e:.4f}", accent)

        if self.energy_map is not None and hasattr(self, "map_box"):
            centre, size = self.map_box
            s = self._project(centre - np.array([0.0, 0.5 * size + 0.03 * size, 0.0]))
            if s is not None:
                dl.AddText((s[0] - 120, s[1]), rgba(DIM),
                           "latent energy  E_pot(z1, z2)")

        if self.color_by_strain and self.strain_scale:
            bw, bh = 300.0, 12.0
            x0, y0 = W - 400.0 - bw - 30.0, H - 34.0
            n = len(self._turbo)
            for k, c in enumerate(self._turbo):
                xa = x0 + bw * k / n
                xb = x0 + bw * (k + 1) / n + 1.0
                dl.AddRectFilled((xa, y0), (xb, y0 + bh), rgba(c))
            dl.AddRect((x0, y0), (x0 + bw, y0 + bh), rgba(DIM, 160))
            dl.AddText((x0, y0 - 20), rgba(INK), "strain")
            dl.AddText((x0 - 6, y0 + bh + 2), rgba(DIM), "0")
            dl.AddText((x0 + bw - 40, y0 + bh + 2), rgba(DIM),
                       f"{self.strain_scale:.3g}")

    # -- ui --------------------------------------------------------------------
    def _callback(self):
        self._ui_frames = getattr(self, "_ui_frames", 0) + 1
        if self._ui_frames < 8:
            # a few frames of forced placement, then the panels are free for the user to move
            w, h = ps.get_window_size()
            psim.SetNextWindowPos((w - 400.0, 60.0), psim.ImGuiCond_Always)
            psim.SetNextWindowSize((380.0, h - 80.0), psim.ImGuiCond_Always)
        psim.Begin("SUBSPACE STUDIO", True)
        psim.TextColored(frgba(ACCENT), f"{self.system.name}   {self.n_free} free DOFs")
        psim.Separator()

        for i, name in enumerate(self.slot_names):
            changed, val = psim.Checkbox(f"##show{i}", self.show[i])
            if changed:
                self.show[i] = val
            psim.SameLine()
            q = self._state(i)
            e = float(self.system.potential_energy(q)) if q is not None else float("nan")
            psim.Text(f"{self.slot_short[i]:<22s} E_pot {e:9.4f}")

        psim.Separator()
        if len(self.reduced) > 1:
            changed, idx = psim.Combo("active model", self.active,
                                      [m.short for m in self.reduced])
            if changed:
                self.active = idx
                if getattr(self, "map_mesh", None) is not None:
                    ps.remove_surface_mesh("latent energy map")
                self._update_energy_map()
                self._register_energy_map()
                self.spectrum = None
        m = self.reduced[self.active]
        psim.TextDisabled(f"d={m.d}   lambda={m.cfg.get('lam')}   "
                          f"sigma={m.cfg.get('sigma'):.4g}")
        psim.TextDisabled(m.name)

        if psim.CollapsingHeader("latent coordinates", psim.ImGuiTreeNodeFlags_DefaultOpen
                                 if m.d <= 8 else 0):
            z = list(np.asarray(m.z))
            for i in range(m.d):
                changed, val = psim.SliderFloat(f"z{i + 1}", z[i], -3.0, 3.0, "%.3f")
                if changed:
                    z[i] = val
                    m.z = jnp.asarray(z, dtype=DTYPE)
                    q = decode(m.params, m.z, 1.0)
                    m.q_t, m.q_tm1 = q, q

        psim.Separator()
        if psim.Button("run" if not self.running else "pause"):
            self.running = not self.running
        psim.SameLine()
        if psim.Button("step"):
            self._advance()
        psim.SameLine()
        if psim.Button("reset"):
            self.reset_all()
        psim.SameLine()
        if psim.Button("screenshot"):
            os.makedirs(self.shot_dir, exist_ok=True)
            path = os.path.join(self.shot_dir,
                                f"studio_{self.system.name}_{int(time.time())}.png")
            ps.screenshot(path)
            print("screenshot:", path)

        changed, val = psim.SliderFloat("force scale", self.force_scale, -2.0, 2.0, "%.3f")
        if changed:
            self.force_scale = val
            self.force = np.zeros(self.system.n_full)
            rest = np.asarray(self.system.rest_positions())
            tip = int(np.argmax(rest[:, 0]))
            self.force[tip * self.dim + 1] = val

        changed, val = psim.SliderFloat("grab strength", self.grab_strength, 0.0, 4.0, "%.2f")
        if changed:
            self.grab_strength = val
        if self.grab_strength > 0 and ps.have_selection():
            sel = ps.get_selection()
            if sel.is_hit and sel.structure_name in self.slot_names:
                f = np.zeros(self.system.n_full)
                f[int(sel.local_index) * self.dim + 1] = -self.grab_strength
                self.force = f
                psim.Text(f"grabbing vertex {int(sel.local_index)}")

        psim.Separator()
        changed, val = psim.Checkbox("colour by strain", self.color_by_strain)
        if changed:
            self.color_by_strain = val
        changed, val = psim.Checkbox("mesh edges", self.show_edges)
        if changed:
            self.show_edges = val
            for mesh in self.meshes:
                mesh.set_edge_width(1.0 if val else 0.0)
        changed, val = psim.Checkbox("Polyscope panels", self.show_ps_panels)
        if changed:
            self.show_ps_panels = val
            ps.set_build_default_gui_panels(val)

        psim.Separator()
        e = float(self.system.potential_energy(m.q_t))
        psim.Text(f"step {self.step_count}    E_pot {e:.5e}")
        if len(self.energy_history) > 2:
            psim.PlotLines("E_pot history",
                           np.asarray(self.energy_history, dtype=np.float32),
                           graph_size=(0.0, 70.0))

        psim.Separator()
        psim.TextDisabled("drag to orbit, scroll to zoom")
        psim.TextDisabled("click a vertex, then raise grab strength to pull the mesh")
        psim.TextDisabled("chips above the bars show the live potential energy")
        psim.End()

        self._spectrum_panel()
        self._refresh_scene()
        self._overlay()
        if getattr(self, "_shot", None) is not None:
            path, warm = self._shot
            if self.step_count >= warm and self._ui_frames > 12:
                self.running = False
                if self.spectrum is None:
                    self.compute_spectrum()
                self._shot = None
                print("READY", flush=True)

    def _spectrum_panel(self):
        if self._ui_frames < 8:
            w, h = ps.get_window_size()
            psim.SetNextWindowPos((20.0, h - 450.0), psim.ImGuiCond_Always)
            psim.SetNextWindowSize((420.0, 430.0), psim.ImGuiCond_Always)
        psim.Begin("METRIC SPECTRUM   G = J^T M J", True)
        psim.TextDisabled("measured vs physical stiffness vs theory")
        if self.system.name == "bistable":
            if psim.Button("branch projection (up / down)"):
                self.compute_branches()
            if getattr(self, "branches", None) is not None:
                b = self.branches
                psim.Text(f"buckled-up {b['up']*100:6.2f}%   "
                          f"buckled-down {b['down']*100:6.2f}%")
            psim.Separator()
        if self.spectrum is None:
            if psim.Button("compute spectrum"):
                self.compute_spectrum()
        else:
            s = self.spectrum
            psim.TextColored(frgba(ACCENT), f"model  {s['model']}")
            psim.Text(f"effective rank   measured {s['meas_reff']:.2f}   "
                      f"pointwise {s['meas_pointwise_reff']:.2f}   "
                      f"theory {s['pred_reff']:.2f}")
            psim.Text(f"equal-scale approximation   m* = {s['equal_m']}")
            psim.Separator()
            scale = max(float(s["meas"].max()), float(s["pred"].max()), 1e-12)
            psim.Text("physical stiffness  k_i")
            psim.PlotHistogram("k", np.asarray(s["k"] / max(s["k"].max(), 1e-12),
                                               dtype=np.float32), graph_size=(0.0, 46.0))
            psim.Text("theory prediction  g_i")
            psim.PlotHistogram("g", np.asarray(s["pred"] / scale, dtype=np.float32),
                               graph_size=(0.0, 46.0))
            psim.Text("measured  g_i")
            psim.PlotHistogram("g", np.asarray(s["meas"] / scale, dtype=np.float32),
                               graph_size=(0.0, 46.0))
        psim.End()

    def _refresh_scene(self):
        if self.running:
            self._advance()
        strains = []
        for i, mesh in enumerate(self.meshes):
            q = self._state(i)
            if q is None:
                continue
            mesh.update_vertex_positions(self._positions(q, i))
            mesh.set_enabled(bool(self.show[i]))
            if self.color_by_strain:
                strains.append(np.asarray(self.system.vertex_strain(q)))
        if strains and self.step_count % 10 == 0:
            # one shared colour scale, so the meshes are directly comparable
            # percentile rather than max, otherwise a single hot element saturates the map
            # the floor keeps the near-zero rest state from being rendered as amplified round-off
            self.strain_scale = max(self.strain_scale or 0.0,
                                    float(np.percentile(strains[0], 97)), 1e-3)
            for i, mesh in enumerate(self.meshes):
                if i < len(strains):
                    mesh.remove_quantity("strain")
                    mesh.add_scalar_quantity("strain", strains[i], defined_on="vertices",
                                             cmap="turbo", enabled=True,
                                             vminmax=(0.0, self.strain_scale))
        if self.balls:
            V, _ = uv_sphere(self.system.ball_radius)
            for i, b in enumerate(self.balls):
                q = self._state(i)
                if q is None:
                    continue
                c = np.asarray(self.system.ball_center(q))
                b.update_vertex_positions(V + c + np.array([i * self.spacing, 0.0, 0.0]))
                b.set_enabled(bool(self.show[i]))
