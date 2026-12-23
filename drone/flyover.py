"""Drone-style fly-in over real terrain, rendered headless with OpenGL (EGL).

Terrain: Copernicus DEM (vertical exaggeration EXAG), draped with the Sentinel-2
mosaic from fetch_data.py, with hill shading, aerial haze, sky and Earth curvature.
The camera orbits-and-dollies onto the project's target (the store): it starts high
over the region, sweeps down to a low oblique view, then dives in.

As a module:  fly = Flyover("projects/x.json"); rgb = fly.frame(t); xy = fly.project(pts, t)
As a script:  python3 flyover.py projects/x.json --stills 0 2 4 5.5   (PNG stills to build/)
"""
import json, math, os, sys
import numpy as np, cv2, moderngl
from PIL import Image

W, H = 1080, 1920
SS = 2                      # supersampling factor
EXAG = 2.5                  # vertical exaggeration of the relief
R_EARTH = 6371000.0
MESH_N, MESH_A, MESH_HALF = 1025, 5.0, 79000.0   # sinh-spaced grid: dense at the target

VS = """
#version 330
uniform mat4 mvp;
in vec3 in_pos; in vec3 in_nrm;
out vec3 v_pos; out vec3 v_nrm;
void main() { v_pos = in_pos; v_nrm = in_nrm; gl_Position = mvp * vec4(in_pos, 1.0); }
"""
FS = """
#version 330
uniform sampler2D tex_far; uniform sampler2D tex_mid;
uniform float half_far; uniform float half_mid;
uniform vec3 eye; uniform vec3 sun;
uniform vec3 haze_col; uniform float haze_k; uniform float haze_h;
in vec3 v_pos; in vec3 v_nrm;
out vec4 frag;
vec3 tex(sampler2D t, float h, vec2 xy) { return texture(t, vec2((xy.x + h) / (2.0 * h), (h - xy.y) / (2.0 * h))).rgb; }
void main() {
    vec3 cf = tex(tex_far, half_far, v_pos.xy);
    vec3 cm = tex(tex_mid, half_mid, v_pos.xy);
    float e = max(abs(v_pos.x), abs(v_pos.y));
    vec3 c = mix(cf, cm, 1.0 - smoothstep(half_mid * 0.80, half_mid * 0.97, e));
    // Sentinel-2 true colour is flat: lift contrast and saturation a little
    c = pow(max(c, 0.0), vec3(1.10)) * 1.18;
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    c = mix(vec3(l), c, 1.22);
    // hill shading relative to flat ground, so the relief reads without darkening the map
    float s = max(dot(normalize(v_nrm), sun), 0.0) / max(sun.z, 1e-3);
    c *= mix(1.0, clamp(s, 0.35, 1.6), 0.55);
    // aerial perspective: optical depth through an exponential atmosphere
    float d = length(v_pos - eye);
    float h0 = max(eye.z, 0.0), h1 = max(v_pos.z, 0.0), dh = h0 - h1;
    float od = abs(dh) < 1.0 ? d * exp(-h1 / haze_h)
                             : d * haze_h / dh * (exp(-h1 / haze_h) - exp(-h0 / haze_h));
    c = mix(c, haze_col, 1.0 - exp(-od * haze_k));
    frag = vec4(c, 1.0);
}
"""
SKY_VS = """
#version 330
in vec2 in_xy; out vec2 v_xy;
void main() { v_xy = in_xy; gl_Position = vec4(in_xy, 0.9999, 1.0); }
"""
SKY_FS = """
#version 330
uniform mat4 inv_vp; uniform vec3 sun; uniform vec3 haze_col;
in vec2 v_xy; out vec4 frag;
void main() {
    vec4 a = inv_vp * vec4(v_xy, -1.0, 1.0), b = inv_vp * vec4(v_xy, 1.0, 1.0);
    vec3 d = normalize(b.xyz / b.w - a.xyz / a.w);
    float el = d.z;
    vec3 zen = vec3(0.30, 0.50, 0.82);
    vec3 c = mix(haze_col, zen, smoothstep(-0.02, 0.45, el));
    c += vec3(1.0, 0.85, 0.6) * 0.25 * pow(max(dot(d, sun), 0.0), 12.0);
    frag = vec4(c, 1.0);
}
"""


def sample(z, half, res, x, y):
    """Bilinear sample of a north-up grid whose top-left corner is (-half, +half)."""
    n = z.shape[0]
    c = np.clip((x + half) / res - 0.5, 0, n - 1.001)
    r = np.clip((half - y) / res - 0.5, 0, n - 1.001)
    c0, r0 = np.floor(c).astype(np.int64), np.floor(r).astype(np.int64)
    fc, fr = c - c0, r - r0
    return (z[r0, c0] * (1 - fc) * (1 - fr) + z[r0, c0 + 1] * fc * (1 - fr)
            + z[r0 + 1, c0] * (1 - fc) * fr + z[r0 + 1, c0 + 1] * fc * fr)


def ease_in_out(u): u = min(max(u, 0.0), 1.0); return 0.5 - 0.5 * math.cos(math.pi * u)
def ease_in(u, p=2.2): u = min(max(u, 0.0), 1.0); return u ** p


class Flyover:
    def __init__(self, cfgp):
        self.cfg = json.load(open(cfgp))
        root = os.path.join(os.path.dirname(os.path.abspath(cfgp)), self.cfg["name"])
        self.data = f"{root}/data"
        self.grid = json.load(open(f"{self.data}/grid.json"))
        self.path = self.cfg.get("path", {})
        tx, ty = self.grid["target_local"]
        self.target_xy = np.array([tx, ty], np.float64)
        self._ctx()
        self._mesh()

    # ------------------------------------------------------------ terrain
    def elev(self, x, y):
        g = self.grid["dem"]
        zn = sample(np.load(f"{self.data}/dem_near.npy") if not hasattr(self, "_dn") else self._dn, g["near"]["half"], g["near"]["res"], x, y)
        zf = sample(self._df, g["far"]["half"], g["far"]["res"], x, y)
        e = np.maximum(np.abs(x), np.abs(y))
        w = np.clip((g["near"]["half"] - 1500 - e) / 2500, 0, 1)
        return zn * w + zf * (1 - w)

    def height(self, x, y):
        """Rendered z (m) of the ground at local x, y: exaggerated relief minus Earth curvature."""
        return (self.elev(x, y) - self.base) * EXAG - (x * x + y * y) / (2 * R_EARTH)

    def _mesh(self):
        self._dn = np.load(f"{self.data}/dem_near.npy"); self._df = np.load(f"{self.data}/dem_far.npy")
        tx, ty = self.target_xy
        self.base = float(self.elev(np.array([tx]), np.array([ty]))[0])
        u = np.linspace(-1, 1, MESH_N)
        g = MESH_HALF * np.sinh(MESH_A * u) / np.sinh(MESH_A)
        X, Y = np.meshgrid(g, g)
        E = (self.elev(X, Y) - self.base) * EXAG
        Z = E - (X * X + Y * Y) / (2 * R_EARTH)
        dzdx = np.gradient(E, g, axis=1); dzdy = np.gradient(E, g, axis=0)
        nrm = np.stack([-dzdx, -dzdy, np.ones_like(E)], -1)
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        vert = np.concatenate([np.stack([X, Y, Z], -1), nrm], -1).astype("f4").reshape(-1, 6)
        i = np.arange(MESH_N * MESH_N, dtype=np.uint32).reshape(MESH_N, MESH_N)
        a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, :-1], i[1:, 1:]
        idx = np.stack([a, b, c, b, d, c], -1).astype("u4").ravel()
        ctx = self.ctx
        self.vbo = ctx.buffer(vert.tobytes()); self.ibo = ctx.buffer(idx.tobytes())
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, "3f 3f", "in_pos", "in_nrm")], self.ibo)
        self.tex = {}
        for k, unit in (("far", 0), ("mid", 1)):
            im = np.asarray(Image.open(f"{self.data}/tex_{k}.png").convert("RGB"))
            t = ctx.texture((im.shape[1], im.shape[0]), 3, im.tobytes())
            t.build_mipmaps(); t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            t.anisotropy = 16.0; t.repeat_x = t.repeat_y = False
            t.use(unit); self.tex[k] = t
        self.prog["tex_far"] = 0; self.prog["tex_mid"] = 1
        self.prog["half_far"] = float(self.grid["tex"]["far"]["half"])
        self.prog["half_mid"] = float(self.grid["tex"]["mid"]["half"])

    def _ctx(self):
        self.ctx = moderngl.create_standalone_context(backend="egl")
        ctx = self.ctx
        self.prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
        self.sky = ctx.program(vertex_shader=SKY_VS, fragment_shader=SKY_FS)
        tri = np.array([-1, -1, 3, -1, -1, 3], "f4")
        self.sky_vao = ctx.vertex_array(self.sky, [(ctx.buffer(tri.tobytes()), "2f", "in_xy")])
        self.fbo = ctx.framebuffer(color_attachments=[ctx.renderbuffer((W * SS, H * SS), 4)],
                                   depth_attachment=ctx.depth_renderbuffer((W * SS, H * SS)))
        az, el = math.radians(65), math.radians(42)   # sun roughly where it was for the image (morning, NE)
        self.sun = np.array([math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), math.sin(el)], "f4")
        self.haze = np.array([0.74, 0.81, 0.89], "f4")

    # ------------------------------------------------------------ camera
    def camera(self, t):
        """(eye, forward, right, up, vfov_deg) at time t of the fly-in."""
        P = self.path
        t_fly, t_dive = P.get("t_fly", 5.4), P.get("t_dive", 0.85)
        d0, d1, d2 = P.get("d0", 60000), P.get("d1", 2600), P.get("d2", 300)
        e0, e1, e2 = P.get("e0", 88), P.get("e1", 36), P.get("e2", 64)
        a0, a1 = P.get("a0", 205), P.get("a1", 170)
        if t <= t_fly:
            u = ease_in_out(t / t_fly)
            lin = P.get("lin", 0.15)
            ud = lin * (t / t_fly) + (1 - lin) * u        # keep some speed at both ends
            dist = math.exp(math.log(d0) + (math.log(d1) - math.log(d0)) * ud)
            elev = e0 + (e1 - e0) * ease_in_out(t / t_fly) ** 0.8
            az = a0 + (a1 - a0) * u
        else:
            u = (t - t_fly) / t_dive
            k = ease_in(u)
            dist = math.exp(math.log(d1) + (math.log(d2) - math.log(d1)) * k)
            elev = e1 + (e2 - e1) * ease_in_out(u)
            az = a1 - 6 * k
        tx, ty = self.target_xy
        tz = float(self.height(np.array([tx]), np.array([ty]))[0])
        el, a = math.radians(elev), math.radians(az)
        # camera sits at azimuth `az` (compass bearing from the target) and looks back at it
        eye = np.array([tx + dist * math.cos(el) * math.sin(a), ty + dist * math.cos(el) * math.cos(a),
                        tz + dist * math.sin(el)])
        look = np.array([tx, ty, tz])
        # drone feel: slow drift of the aim point and a little roll
        look[:2] += np.array([math.sin(t * 0.9), math.cos(t * 0.7)]) * dist * 0.012
        f = look - eye; f /= np.linalg.norm(f)
        hd = math.atan2(f[0], f[1])                       # heading (works even looking straight down)
        r = np.array([math.cos(hd), -math.sin(hd), 0.0])
        up = np.cross(r, f)
        roll = math.radians(1.6 * math.sin(t * 0.8 + 0.4))
        r, up = r * math.cos(roll) + up * math.sin(roll), up * math.cos(roll) - r * math.sin(roll)
        fov = P.get("fov", 62) + (P.get("fov_dive", 74) - P.get("fov", 62)) * (ease_in((t - t_fly) / t_dive) if t > t_fly else 0)
        return eye, f, r, up, fov

    def matrices(self, t):
        eye, f, r, up, fov = self.camera(t)
        view = np.eye(4)
        view[0, :3], view[1, :3], view[2, :3] = r, up, -f
        view[:3, 3] = -view[:3, :3] @ eye
        alt = eye[2] - float(self.height(np.array([eye[0]]), np.array([eye[1]]))[0])
        near = float(np.clip(alt * 0.08, 3.0, 800.0)); far = 400000.0
        fy = 1 / math.tan(math.radians(fov) / 2); fx = fy * H / W
        proj = np.array([[fx, 0, 0, 0], [0, fy, 0, 0],
                         [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)], [0, 0, -1, 0]])
        return proj @ view, eye

    def project(self, pts, t):
        """World points (N,3) -> screen pixels (N,2) and depth sign (N,) (positive = in front)."""
        vp, _ = self.matrices(t)
        p = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ vp.T
        w = p[:, 3:4]
        ndc = p[:, :2] / np.where(np.abs(w) < 1e-9, 1e-9, w)
        return np.c_[(ndc[:, 0] + 1) * W / 2, (1 - ndc[:, 1]) * H / 2], w[:, 0]

    # ------------------------------------------------------------ render
    def _draw(self, t):
        vp, eye = self.matrices(t)
        ctx = self.ctx
        self.fbo.use(); ctx.viewport = (0, 0, W * SS, H * SS)
        ctx.clear(*self.haze, 1.0)
        ctx.enable(moderngl.DEPTH_TEST); ctx.disable(moderngl.CULL_FACE)
        self.sky["inv_vp"].write(np.linalg.inv(vp).T.astype("f4").tobytes())
        self.sky["sun"] = tuple(self.sun); self.sky["haze_col"] = tuple(self.haze)
        self.sky_vao.render(moderngl.TRIANGLES)
        p = self.prog
        p["mvp"].write(vp.T.astype("f4").tobytes())
        p["eye"] = tuple(eye.astype("f4")); p["sun"] = tuple(self.sun); p["haze_col"] = tuple(self.haze)
        p["haze_k"] = 1 / 26000.0; p["haze_h"] = 2600.0
        self.vao.render(moderngl.TRIANGLES)
        a = np.frombuffer(self.fbo.read(components=3, alignment=1), np.uint8).reshape(H * SS, W * SS, 3)
        return a[::-1].astype(np.float32) / 255

    def frame(self, t, shutter=0.0, subs=1):
        """Float RGB (H, W, 3). shutter > 0 averages `subs` sub-frames over [t - shutter, t]."""
        if subs <= 1 or shutter <= 0:
            img = self._draw(t)
        else:
            img = sum(self._draw(t - shutter * k / (subs - 1)) for k in range(subs)) / subs
        return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


if __name__ == "__main__":
    cfgp = sys.argv[1]
    fly = Flyover(cfgp)
    out = os.path.join(os.path.dirname(os.path.abspath(cfgp)), fly.cfg["name"], "build"); os.makedirs(out, exist_ok=True)
    ts = [float(x) for x in sys.argv[sys.argv.index("--stills") + 1:]] if "--stills" in sys.argv else [0, 2, 4, 5.4, 6.0]
    import time
    for t in ts:
        t0 = time.time()
        img = fly.frame(t)
        Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(f"{out}/fly_{t:05.2f}.png")
        eye = fly.camera(t)[0]
        print(f"t={t:.2f} eye alt={eye[2]:.0f} m  ({time.time() - t0:.1f}s)", flush=True)
