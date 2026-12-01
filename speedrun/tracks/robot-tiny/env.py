"""PushT with state observations: push a T-shaped block onto a fixed target pose with a round pusher.

The physics, the reset distribution, the 9 block keypoints and the coverage reward are Diffusion Policy's
PushTKeypointsEnv with legacy=True, the setting of its pusht_lowdim config (Chi et al., 2023, MIT license,
github.com/real-stanford/diffusion_policy, env/pusht/). This file keeps only what the track needs: no rendering,
no pygame, no gym, no shapely. test_env.py checks it against the original code when that code is installed.

    observation  20 numbers: 9 keypoints of the block (x, y each, 18) + pusher x, y (2), pixels of a 512 x 512 area
    action       2 numbers: target x, y for the pusher; a PD controller moves it there (10 physics steps of 0.01 s)
    reward       clip(coverage / 0.95, 0, 1), coverage = area of block on target / area of target
    done         coverage > 0.95

Reset: seed s gives the same start on every machine (numpy RandomState(s), as in the original).
Needs pymunk 6.2.1 (the version the demonstrations were recorded with) and numpy.
"""
import numpy as np
import pymunk
from pymunk.vec2d import Vec2d

OBS_DIM, ACT_DIM = 20, 2
SIM_HZ, CONTROL_HZ = 100, 10
K_P, K_V = 100, 20
SUCCESS = 0.95
GOAL_POSE = np.array([256.0, 256.0, np.pi / 4])  # x, y, angle of the target
SCALE, LENGTH = 30, 4
# the two rectangles of the T in block coordinates (the original's add_tee)
RECT1 = [(-LENGTH * SCALE / 2, SCALE), (LENGTH * SCALE / 2, SCALE), (LENGTH * SCALE / 2, 0), (-LENGTH * SCALE / 2, 0)]
RECT2 = [(-SCALE / 2, SCALE), (-SCALE / 2, LENGTH * SCALE), (SCALE / 2, LENGTH * SCALE), (SCALE / 2, SCALE)]
# 9 block keypoints in block coordinates: the original samples them once from a rendered mask (farthest point
# sampling, numpy seed 0); these are the values it produces, copied so no rendering is needed
KEYPOINTS = np.array([
    [9.269786713763871, 90.04097352393619], [-60.983472364471474, -1.1867297607997276],
    [60.91275557727772, -1.3933642242328201], [-0.2705034390160016, 25.54362499146542],
    [-14.064927576212233, 122.81585355412153], [39.002738500170146, 32.857404276587566],
    [-39.966414424694534, 32.729655446429945], [-16.82434437939744, 62.86317892234989],
    [23.54146122024909, -1.7002881094626152]])


def polygon_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def clip_convex(subject, clip):
    """Sutherland-Hodgman: the part of convex polygon `subject` inside convex polygon `clip` (both (n, 2))."""
    sign = np.sign(np.cross(clip[1] - clip[0], clip[2] - clip[1]))  # orientation of clip
    out = list(subject)
    for i in range(len(clip)):
        a, b = clip[i], clip[(i + 1) % len(clip)]
        inside = lambda p: sign * np.cross(b - a, p - a) >= 0  # noqa: E731
        pts, out = out, []
        for j in range(len(pts)):
            p, q = pts[j], pts[(j + 1) % len(pts)]
            if inside(q):
                if not inside(p):
                    out.append(intersect(p, q, a, b))
                out.append(q)
            elif inside(p):
                out.append(intersect(p, q, a, b))
        if not out:
            return np.zeros((0, 2))
    return np.array(out)


def intersect(p, q, a, b):
    d1, d2 = q - p, b - a
    t = np.cross(a - p, d2) / np.cross(d1, d2)
    return p + t * d1


def overlap_area(polys_a, polys_b):
    """Area of (union of polys_a) & (union of polys_b), each a list of convex polygons with disjoint interiors."""
    total = 0.0
    for pa in polys_a:
        for pb in polys_b:
            c = clip_convex(pa, pb)
            if len(c) >= 3:
                total += polygon_area(c)
    return total


class PushT:
    def __init__(self):
        self.space = None

    def reset(self, seed):
        """Start the episode for `seed`; returns the observation (20,) float32."""
        self._setup()
        rs = np.random.RandomState(seed=seed)  # legacy RandomState, as in the original
        state = [rs.randint(50, 450), rs.randint(50, 450), rs.randint(100, 400), rs.randint(100, 400),
                 rs.randn() * 2 * np.pi - np.pi]
        self.agent.position = state[:2]
        self.block.position = state[2:4]  # legacy=True: position before angle
        self.block.angle = state[4]
        self.space.step(1.0 / SIM_HZ)
        return self.obs()

    def step(self, action):
        """Move toward target `action` (x, y) for 0.1 s. Returns (observation, reward, coverage, done)."""
        dt = 1.0 / SIM_HZ
        action = Vec2d(float(action[0]), float(action[1]))
        for _ in range(SIM_HZ // CONTROL_HZ):
            acc = K_P * (action - self.agent.position) + K_V * (Vec2d(0, 0) - self.agent.velocity)
            self.agent.velocity += acc * dt
            self.space.step(dt)
        cov = self.coverage()
        return self.obs(), float(np.clip(cov / SUCCESS, 0, 1)), cov, cov > SUCCESS

    def obs(self):
        c, s = np.cos(self.block.angle), np.sin(self.block.angle)
        kp = KEYPOINTS @ np.array([[c, s], [-s, c]]) + np.array(self.block.position)
        return np.concatenate([kp.reshape(-1), np.array(self.agent.position)]).astype(np.float32)

    def coverage(self):
        goal = self._goal_body()
        g = [np.array([goal.local_to_world(v) for v in sh.get_vertices()]) for sh in self.block.shapes]
        b = [np.array([self.block.local_to_world(v) for v in sh.get_vertices()]) for sh in self.block.shapes]
        return overlap_area(g, b) / sum(polygon_area(p) for p in g)

    def _goal_body(self):
        body = pymunk.Body(1, pymunk.moment_for_box(1, (50, 100)))
        body.position = GOAL_POSE[:2].tolist()
        body.angle = GOAL_POSE[2]
        return body

    def _setup(self):
        self.space = pymunk.Space()
        self.space.gravity = 0, 0
        self.space.damping = 0
        for a, b in [((5, 506), (5, 5)), ((5, 5), (506, 5)), ((506, 5), (506, 506)), ((5, 506), (506, 506))]:
            self.space.add(pymunk.Segment(self.space.static_body, a, b, 2))
        self.agent = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self.agent.position = (256, 400)
        self.space.add(self.agent, pymunk.Circle(self.agent, 15))
        inertia = pymunk.moment_for_poly(1, vertices=RECT1)
        self.block = pymunk.Body(1, 2 * inertia)  # the original adds the moment of RECT1 twice
        s1, s2 = pymunk.Poly(self.block, RECT1), pymunk.Poly(self.block, RECT2)
        self.block.center_of_gravity = (s1.center_of_gravity + s2.center_of_gravity) / 2
        self.block.position = (256, 300)
        self.block.angle = 0
        self.space.add(self.block, s1, s2)
