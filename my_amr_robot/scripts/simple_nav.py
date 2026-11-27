#!/usr/bin/env python3
"""
smart_nav.py - SMART navigation (new file; simple_nav.py / advanced_nav.py unchanged).
Run it INSTEAD of simple_nav / advanced_nav (use smart_nav.launch.py). Same topics,
so RViz "2D Goal Pose", smart_nav_aruco.py, nav_aruco.py and mission_manager.py work with it.

  Goal  : RViz "2D Goal Pose" (/goal_pose) or /simple_nav/goal
  Cancel: ros2 topic pub --once /simple_nav/cancel std_msgs/msg/Empty "{}"
  Status: ros2 topic echo /simple_nav/status
  Path  : RViz "Path" display, topic /simple_nav/path

Dynamic obstacle handling (tested with localization error + LiDAR noise):
  1. NOISE FILTER   : a LiDAR point becomes an obstacle only after it is seen in
                      `confirm_scans` scans (single speckles are ignored).
  2. WALL TOLERANCE : points within `map_ignore_distance` (25 cm) of a wall of the
                      saved map belong to that wall (AMCL is never perfect).
  3. OBSTACLE MEMORY: confirmed obstacles are remembered for a few seconds and
                      removed when the LiDAR sees through that spot again.
  4. PATH WATCHDOG  : 10x per second the next metres of the path are checked. Only
                      when an obstacle is really in the robot's way (robot radius +
                      5 cm) it stops/slows and plans a NEW PATH around it at once.
  5. WAIT AND RETRY : no way around -> waits, retries every 2 s, continues when free.
  6. Predictive collision stop on the live LiDAR in every direction (last safety).
"""
import heapq
import math
import threading
import time

INF = float('inf')
SQRT2 = math.sqrt(2.0)


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


# ══════════════════════════════════════════════════════════════
#  PLANNER (pure python, no ROS)
# ══════════════════════════════════════════════════════════════
class GridPlanner:

    def __init__(self, width, height, resolution, origin_x, origin_y, data,
                 inflate, soft, allow_unknown=True, occ_threshold=65):
        self.w = width
        self.h = height
        self.res = resolution
        self.ox = origin_x
        self.oy = origin_y
        self.base = list(data)            # -1 unknown, 0..100
        self.inflate = inflate            # m: closer than this to a wall = blocked
        self.soft = soft                  # m: up to this distance cells cost extra
        self.allow_unknown = allow_unknown
        self.occ_th = occ_threshold
        self.clear = None                 # clearance (m) per cell
        self.blocked = None

    # coordinates
    def to_cell(self, x, y):
        return int((x - self.ox) / self.res), int((y - self.oy) / self.res)

    def to_world(self, cx, cy):
        return self.ox + (cx + 0.5) * self.res, self.oy + (cy + 0.5) * self.res

    def inside(self, cx, cy):
        return 0 <= cx < self.w and 0 <= cy < self.h

    def update(self, extra_points=()):
        """Recompute clearance with the static map + extra obstacle points (map frame)."""
        w, h = self.w, self.h
        occ = [v >= self.occ_th for v in self.base]
        for (x, y) in extra_points:
            cx, cy = self.to_cell(x, y)
            if self.inside(cx, cy):
                occ[cy * w + cx] = True
        # two-pass chamfer distance transform (in cells)
        d = [0.0 if o else INF for o in occ]
        for y in range(h):
            row = y * w
            for x in range(w):
                i = row + x
                v = d[i]
                if v == 0.0:
                    continue
                if x > 0 and d[i - 1] + 1.0 < v:
                    v = d[i - 1] + 1.0
                if y > 0:
                    j = i - w
                    if d[j] + 1.0 < v:
                        v = d[j] + 1.0
                    if x > 0 and d[j - 1] + SQRT2 < v:
                        v = d[j - 1] + SQRT2
                    if x < w - 1 and d[j + 1] + SQRT2 < v:
                        v = d[j + 1] + SQRT2
                d[i] = v
        for y in range(h - 1, -1, -1):
            row = y * w
            for x in range(w - 1, -1, -1):
                i = row + x
                v = d[i]
                if v == 0.0:
                    continue
                if x < w - 1 and d[i + 1] + 1.0 < v:
                    v = d[i + 1] + 1.0
                if y < h - 1:
                    j = i + w
                    if d[j] + 1.0 < v:
                        v = d[j] + 1.0
                    if x < w - 1 and d[j + 1] + SQRT2 < v:
                        v = d[j + 1] + SQRT2
                    if x > 0 and d[j - 1] + SQRT2 < v:
                        v = d[j - 1] + SQRT2
                d[i] = v
        res = self.res
        self.clear = [v * res for v in d]
        unknown_blocks = not self.allow_unknown
        self.blocked = [c < self.inflate or (unknown_blocks and b < 0)
                        for c, b in zip(self.clear, self.base)]

    def cell_cost(self, i):
        c = self.clear[i]
        cost = 1.0
        if c < self.soft:
            cost += 6.0 * (self.soft - c) / max(self.soft - self.inflate, 1e-3)
        if self.base[i] < 0:
            cost += 1.0                    # prefer known space
        return cost

    def nearest_free(self, cx, cy, max_dist):
        """Nearest unblocked cell within max_dist (m), BFS. Returns (cx, cy) or None."""
        if not self.inside(cx, cy):
            return None
        if not self.blocked[cy * self.w + cx]:
            return cx, cy
        limit = int(max_dist / self.res)
        seen = {(cx, cy)}
        frontier = [(cx, cy)]
        for _ in range(limit):
            nxt = []
            for (x, y) in frontier:
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                    nx, ny = x + dx, y + dy
                    if (nx, ny) in seen or not self.inside(nx, ny):
                        continue
                    seen.add((nx, ny))
                    if not self.blocked[ny * self.w + nx]:
                        return nx, ny
                    nxt.append((nx, ny))
            frontier = nxt
        return None

    def line_free(self, a, b):
        """True if the straight line between cells a and b crosses no blocked cell."""
        x0, y0 = a
        x1, y1 = b
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        sx = 1 if x1 > x0 else -1
        sy = 1 if y1 > y0 else -1
        err = dx - dy
        w = self.w
        while True:
            if self.blocked[y0 * w + x0]:
                return False
            if x0 == x1 and y0 == y1:
                return True
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy

    def plan(self, start_xy, goal_xy, snap_dist=0.6):
        """Returns (list of (x, y) in map frame, message)."""
        if self.clear is None:
            self.update()
        s = self.to_cell(*start_xy)
        g = self.to_cell(*goal_xy)
        if not self.inside(*s):
            return None, 'robot is outside the map'
        if not self.inside(*g):
            return None, 'goal is outside the map'
        s2 = self.nearest_free(*s, snap_dist)
        if s2 is None:
            return None, 'robot is surrounded by obstacles (no free cell within %.1f m)' % snap_dist
        g2 = self.nearest_free(*g, snap_dist)
        if g2 is None:
            return None, 'goal is inside an obstacle (no free cell within %.1f m)' % snap_dist

        w = self.w
        start, goal = s2[1] * w + s2[0], g2[1] * w + g2[0]
        gx, gy = g2
        gscore = {start: 0.0}
        parent = {start: -1}
        heap = [(0.0, start)]
        closed = set()
        nbrs = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                (1, 1, SQRT2), (1, -1, SQRT2), (-1, 1, SQRT2), (-1, -1, SQRT2))
        found = False
        while heap:
            _, cur = heapq.heappop(heap)
            if cur in closed:
                continue
            if cur == goal:
                found = True
                break
            closed.add(cur)
            cx, cy = cur % w, cur // w
            gc = gscore[cur]
            for dx, dy, step in nbrs:
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < w and 0 <= ny < self.h):
                    continue
                n = ny * w + nx
                if self.blocked[n] or n in closed:
                    continue
                if dx and dy and (self.blocked[cy * w + nx] or self.blocked[ny * w + cx]):
                    continue              # no corner cutting
                ng = gc + step * self.cell_cost(n)
                if ng < gscore.get(n, INF):
                    gscore[n] = ng
                    parent[n] = cur
                    ddx, ddy = abs(nx - gx), abs(ny - gy)
                    hval = (ddx + ddy) + (SQRT2 - 2.0) * min(ddx, ddy)
                    heapq.heappush(heap, (ng + hval, n))
        if not found:
            return None, 'no free way to the goal'

        cells = []
        k = goal
        while k != -1:
            cells.append((k % w, k // w))
            k = parent[k]
        cells.reverse()

        # shortcut: keep only points needed to stay in free space
        pts = [cells[0]]
        i = 0
        while i < len(cells) - 1:
            j = len(cells) - 1
            while j > i + 1 and not self.line_free(cells[i], cells[j]):
                j -= 1
            pts.append(cells[j])
            i = j
        world = [self.to_world(cx, cy) for cx, cy in pts]
        # densify to ~5 cm spacing (smooth following)
        out = [world[0]]
        for (x0, y0), (x1, y1) in zip(world, world[1:]):
            dist = math.hypot(x1 - x0, y1 - y0)
            n = max(1, int(dist / 0.05))
            for t in range(1, n + 1):
                out.append((x0 + (x1 - x0) * t / n, y0 + (y1 - y0) * t / n))
        msg = 'ok'
        if s2 != s:
            msg = 'ok (robot was too close to a wall, path starts from nearest free spot)'
        if g2 != g:
            msg = 'ok (goal moved to nearest free spot)'
        return out, msg


# ══════════════════════════════════════════════════════════════
#  SAFETY HELPERS (pure python, no ROS)
# ══════════════════════════════════════════════════════════════
def load_self_mask(path):
    """[(min_deg, max_deg, max_range_m), ...] in the robot frame, or None."""
    try:
        import yaml
        with open(path) as f:
            d = yaml.safe_load(f) or {}
        return [tuple(float(v) for v in sec) for sec in d.get('sectors', [])]
    except Exception:
        return None


def in_self_mask(bx, by, sectors):
    if not sectors:
        return False
    ang = math.degrees(math.atan2(by, bx))
    dist = math.hypot(bx, by)
    for a0, a1, rmax in sectors:
        if dist <= rmax and a0 <= ang <= a1:
            return True
    return False


def predict_collision(pts, v, w, radius, horizon, dt=0.1):
    """Simulate (v, w) for `horizon` s from the robot frame origin.
    Returns time of first collision (s) or None. A point counts only if the
    robot gets CLOSER to it than `radius` (so driving away from something that
    is already close is allowed)."""
    if not pts or (abs(v) < 1e-3 and abs(w) < 1e-3):
        return None
    r2 = radius * radius
    near = [(px, py, px * px + py * py) for px, py in pts
            if px * px + py * py < (radius + abs(v) * horizon + 0.05) ** 2]
    if not near:
        return None
    x = y = th = 0.0
    t = 0.0
    n = max(1, int(round(horizon / dt)))
    for _ in range(n):
        x += v * math.cos(th) * dt
        y += v * math.sin(th) * dt
        th += w * dt
        t += dt
        for px, py, d0 in near:
            d2 = (px - x) ** 2 + (py - y) ** 2
            if d2 < r2 and d2 < d0 - 1e-4:
                return t
    return None


# ══════════════════════════════════════════════════════════════
#  FOLLOWER (pure python, no ROS)
# ══════════════════════════════════════════════════════════════
class Follower:

    def __init__(self, max_speed=0.15, min_speed=0.05, max_turn=0.6, min_turn=0.25,
                 lookahead=0.35, goal_tol=0.10, yaw_tol=0.15, rotate_thresh=0.6):
        self.max_speed = max_speed
        self.min_speed = min_speed
        self.max_turn = max_turn
        self.min_turn = min_turn
        self.lookahead = lookahead
        self.goal_tol = goal_tol
        self.yaw_tol = yaw_tol
        self.rotate_thresh = rotate_thresh
        self.idx = 0
        self.final_turn = False

    def reset(self):
        self.idx = 0
        self.final_turn = False

    def _turn(self, err):
        w = 1.5 * err
        mag = min(self.max_turn, max(self.min_turn, abs(w)))
        return math.copysign(mag, err)

    def step(self, pose, path, goal_yaw):
        """pose=(x,y,yaw). Returns (v, w, state) with state in driving/turning/final_turn/arrived."""
        x, y, yaw = pose
        gx, gy = path[-1]
        dist_goal = math.hypot(gx - x, gy - y)

        if self.final_turn or dist_goal < self.goal_tol:
            self.final_turn = True
            if goal_yaw is None:
                return 0.0, 0.0, 'arrived'
            e = wrap(goal_yaw - yaw)
            if abs(e) < self.yaw_tol:
                return 0.0, 0.0, 'arrived'
            return 0.0, self._turn(e), 'final_turn'

        # closest path point (search forward from last index)
        best, best_d = self.idx, INF
        for i in range(self.idx, min(len(path), self.idx + 80)):
            d = math.hypot(path[i][0] - x, path[i][1] - y)
            if d < best_d:
                best, best_d = i, d
        self.idx = best
        # lookahead point
        target = path[-1]
        for i in range(best, len(path)):
            if math.hypot(path[i][0] - x, path[i][1] - y) >= self.lookahead:
                target = path[i]
                break
        tx, ty = target
        ld = max(math.hypot(tx - x, ty - y), 1e-3)
        alpha = wrap(math.atan2(ty - y, tx - x) - yaw)

        if abs(alpha) > self.rotate_thresh:
            return 0.0, self._turn(alpha), 'turning'

        v = self.max_speed * max(0.4, math.cos(alpha))
        v = min(v, max(self.min_speed, 0.6 * dist_goal))
        w = v * 2.0 * math.sin(alpha) / ld
        w = max(-self.max_turn, min(self.max_turn, w))
        return v, w, 'driving'


# ══════════════════════════════════════════════════════════════
#  ROS NODE
# ══════════════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════
#  OBSTACLE MEMORY (pure python, no ROS)
# ══════════════════════════════════════════════════════════════
class ObstacleMemory:
    """Remembers LiDAR obstacle points (map frame) for `ttl` seconds.
    A point is forgotten early when a newer scan passes through it."""

    def __init__(self, cell=0.05, ttl=4.0, confirm=3, window=1.5):
        self.cell = cell
        self.ttl = ttl
        self.confirm = confirm          # scans needed before a point counts
        self.window = window            # s, candidates older than this are dropped
        self.pts = {}          # (i, j) -> (x, y, time)          confirmed obstacles
        self.cand = {}         # (i, j) -> [x, y, count, last]   candidates

    def _key(self, x, y):
        return int(math.floor(x / self.cell)), int(math.floor(y / self.cell))

    def add(self, points, now):
        seen = set()
        for x, y in points:
            k = self._key(x, y)
            if k in seen:
                continue
            seen.add(k)
            if k in self.pts:                       # already confirmed: refresh
                self.pts[k] = (x, y, now)
                continue
            # a neighbouring cell counts too (LiDAR noise of a few cm)
            c = None
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    c = self.cand.get((k[0] + di, k[1] + dj))
                    if c:
                        break
                if c:
                    break
            if c is None:
                self.cand[k] = [x, y, 1, now]
            elif c[3] != now:
                c[2] += 1
                c[3] = now
                if c[2] >= self.confirm:
                    self.pts[k] = (x, y, now)

    def prune(self, now):
        old = [k for k, v in self.pts.items() if now - v[2] > self.ttl]
        for k in old:
            del self.pts[k]
        stale = [k for k, c in self.cand.items() if now - c[3] > self.window]
        for k in stale:
            del self.cand[k]

    def clear_seen(self, pose, beams, now, max_range=3.0):
        """beams: list of (angle_in_map_frame, range). A remembered point that a
        beam passes through (beam range clearly longer) is removed."""
        if not beams or not self.pts:
            return
        rx, ry, _ = pose
        # angle -> range lookup with 1 deg bins
        table = {}
        for ang, r in beams:
            b = int(round(math.degrees(ang))) % 360
            table[b] = max(table.get(b, 0.0), r)
        gone = []
        for k, (x, y, t) in self.pts.items():
            if t >= now:
                continue
            d = math.hypot(x - rx, y - ry)
            if d > max_range or d < 0.1:
                continue
            b = int(round(math.degrees(math.atan2(y - ry, x - rx)))) % 360
            r = table.get(b)
            if r is not None and r > d + 0.15:
                gone.append(k)
        for k in gone:
            del self.pts[k]

    def points(self, near=None, radius=4.0):
        if near is None:
            return [(x, y) for x, y, _ in self.pts.values()]
        nx, ny = near
        r2 = radius * radius
        return [(x, y) for x, y, _ in self.pts.values() if (x - nx) ** 2 + (y - ny) ** 2 < r2]

    def first_blocked(self, path, start_idx, max_dist, clearance):
        """Distance along the path (from start_idx) to the first point closer than
        `clearance` to a remembered obstacle, or None."""
        if not self.pts:
            return None
        c2 = clearance * clearance
        reach = int(math.ceil(clearance / self.cell)) + 1
        along = 0.0
        prev = None
        for i in range(start_idx, len(path)):
            x, y = path[i]
            if prev is not None:
                along += math.hypot(x - prev[0], y - prev[1])
                if along > max_dist:
                    return None
            prev = (x, y)
            ci, cj = self._key(x, y)
            for di in range(-reach, reach + 1):
                for dj in range(-reach, reach + 1):
                    p = self.pts.get((ci + di, cj + dj))
                    if p and (p[0] - x) ** 2 + (p[1] - y) ** 2 < c2:
                        return along
        return None


# ══════════════════════════════════════════════════════════════
#  ROS NODE
# ══════════════════════════════════════════════════════════════
def main():
    import os
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import (DurabilityPolicy, QoSProfile, ReliabilityPolicy,
                           qos_profile_sensor_data)
    from rclpy.time import Time
    from rclpy.duration import Duration
    from geometry_msgs.msg import PoseStamped, Twist
    from nav_msgs.msg import OccupancyGrid, Path
    from sensor_msgs.msg import LaserScan
    from std_msgs.msg import Empty, String
    import tf2_ros

    class AdvancedNav(Node):

        def __init__(self):
            super().__init__('smart_nav')
            P = {
                'robot_radius': 0.22,        # m, half of the robot's largest width/length
                'safety_margin': 0.08,       # m, planned paths keep this gap to walls
                'soft_distance': 0.45,       # m, paths prefer to stay this far from walls
                'max_speed': 0.15,           # m/s
                'min_speed': 0.05,
                'max_turn': 0.6,             # rad/s
                'min_turn': 0.25,
                'lookahead': 0.35,
                'goal_tolerance': 0.12,
                'yaw_tolerance': 0.15,
                'rotate_threshold': 0.6,     # rad: turn in place if the path is further off
                'footprint_radius': 0.0,     # m, collision circle; 0 = robot_radius + 0.02
                'check_time': 1.2,           # s, collision prediction horizon
                'stop_time': 0.5,            # s, stop if a collision is closer than this
                'path_check_distance': 1.5,  # m of path checked against obstacles
                'obstacle_memory': 4.0,      # s, how long unseen obstacles are remembered
                'map_ignore_distance': 0.25, # m, points this close to a map wall belong to it
                'confirm_scans': 3,          # scans before a new point counts as obstacle
                'path_clearance': 0.0,       # m, watchdog distance; 0 = robot_radius + 0.05
                'replan_cooldown': 1.0,      # s, min time between obstacle replans
                'replan_period': 3.0,        # s, regular replan while driving
                'retry_period': 2.0,         # s, retry when no way exists
                'max_blocked_wait': 60.0,    # s, give up after this
                'allow_unknown': True,
                'base_frame': 'base_footprint',
                'map_frame': 'map',
                'self_mask_file': '~/.ros/amr_self_mask.yaml',
            }
            for k, v in P.items():
                self.declare_parameter(k, v)
            self.p = {k: self.get_parameter(k).value for k in P}
            self.inflate = float(self.p['robot_radius']) + float(self.p['safety_margin'])
            fr = float(self.p['footprint_radius'])
            self.footprint = fr if fr > 0.0 else float(self.p['robot_radius']) + 0.02

            self.follower = Follower(
                max_speed=float(self.p['max_speed']), min_speed=float(self.p['min_speed']),
                max_turn=float(self.p['max_turn']), min_turn=float(self.p['min_turn']),
                lookahead=float(self.p['lookahead']), goal_tol=float(self.p['goal_tolerance']),
                yaw_tol=float(self.p['yaw_tolerance']),
                rotate_thresh=float(self.p['rotate_threshold']))
            self.memory = ObstacleMemory(ttl=float(self.p['obstacle_memory']),
                                         confirm=int(self.p['confirm_scans']))
            pc = float(self.p['path_clearance'])
            self.path_clear = pc if pc > 0.0 else float(self.p['robot_radius']) + 0.05

            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                 reliability=ReliabilityPolicy.RELIABLE)
            self.create_subscription(OccupancyGrid, '/map', self.on_map, latched)
            self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
            self.create_subscription(PoseStamped, '/goal_pose', self.on_goal, 10)
            self.create_subscription(PoseStamped, '/simple_nav/goal', self.on_goal, 10)
            self.create_subscription(Empty, '/simple_nav/cancel', self.on_cancel, 10)
            self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
            self.path_pub = self.create_publisher(Path, '/simple_nav/path', 10)
            self.status_pub = self.create_publisher(String, '/simple_nav/status', latched)

            self.tf_buffer = tf2_ros.Buffer()
            self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

            self.lock = threading.Lock()
            self.planner = None
            self.static_clear = None      # clearance of the saved map only (for "is this new?")
            self.scan = None
            self.laser_tf = None
            self.goal = None
            self.path = None
            self.state = 'idle'
            self.planning = False
            self.last_plan = 0.0
            self.last_obstacle_plan = 0.0
            self.blocked_since = None
            self.wait_since = None
            self.progress_t = 0.0
            self.progress_d = INF
            self.status_text = ''
            self.last_path_pub = 0.0

            self.mask_path = os.path.expanduser(str(self.p['self_mask_file']))
            self.self_mask = load_self_mask(self.mask_path)
            if self.self_mask is None:
                self.get_logger().warn(
                    f'No self mask ({self.mask_path}): ignoring LiDAR points inside the robot '
                    f'circle ({float(self.p["robot_radius"]) + 0.05:.2f} m). Better: python3 self_mask_calibrate.py')

            self.create_timer(0.1, self.control)
            self.set_status('waiting for map')
            self.get_logger().info(
                f'smart_nav ready. Inflation {self.inflate:.2f} m, collision circle '
                f'{self.footprint:.2f} m, obstacle memory {self.p["obstacle_memory"]} s, '
                f'path watchdog {self.p["path_check_distance"]} m. Goals: RViz "2D Goal Pose".')

        # ── helpers ──────────────────────────────
        def set_status(self, text):
            if text != self.status_text:
                self.status_text = text
                self.status_pub.publish(String(data=text))
                self.get_logger().info(f'STATUS: {text}')

        def publish_cmd(self, v, w):
            t = Twist()
            t.linear.x = float(v)
            t.angular.z = float(w)
            self.cmd_pub.publish(t)

        def robot_pose(self):
            try:
                t = self.tf_buffer.lookup_transform(self.p['map_frame'], self.p['base_frame'],
                                                    Time(), timeout=Duration(seconds=0.05))
            except Exception:
                return None
            q = t.transform.rotation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            return t.transform.translation.x, t.transform.translation.y, yaw

        def scan_points_base(self, max_r=4.0, with_beams=False):
            """Scan points in the robot frame (robot body removed). Optionally also all
            beams (angle in robot frame, range) for clearing the obstacle memory."""
            s = self.scan
            if s is None:
                return ([], []) if with_beams else []
            if self.laser_tf is None:
                try:
                    t = self.tf_buffer.lookup_transform(self.p['base_frame'], s.header.frame_id,
                                                        Time(), timeout=Duration(seconds=0.05))
                except Exception:
                    return ([], []) if with_beams else []
                q = t.transform.rotation
                self.laser_tf = (t.transform.translation.x, t.transform.translation.y,
                                 math.atan2(2 * (q.w * q.z + q.x * q.y),
                                            1 - 2 * (q.y * q.y + q.z * q.z)))
            lx, ly, lyaw = self.laser_tf
            mask = self.self_mask
            # no mask file: treat everything within robot_radius + 5 cm as the robot itself
            body_r = 0.0 if mask else max(self.footprint, float(self.p['robot_radius']) + 0.05)
            pts, beams = [], []
            a = s.angle_min
            rmax_scan = min(s.range_max, 6.0)
            for r in s.ranges:
                if math.isfinite(r) and s.range_min < r:
                    bx = lx + r * math.cos(a + lyaw)
                    by = ly + r * math.sin(a + lyaw)
                    body = in_self_mask(bx, by, mask) if mask else math.hypot(bx, by) < body_r
                    if not body:
                        if r < max_r:
                            pts.append((bx, by))
                        if with_beams:
                            beams.append((math.atan2(by, bx), min(r, rmax_scan)))
                elif with_beams and not math.isfinite(r) and r > 0:
                    beams.append((a + lyaw, rmax_scan))      # inf = free up to max range
                a += s.angle_increment
            return (pts, beams) if with_beams else pts

        def is_new_obstacle(self, x, y):
            """True if (x, y) is NOT a wall of the saved map."""
            pl = self.static_clear
            if pl is None:
                return True
            cx, cy = pl.to_cell(x, y)
            if not pl.inside(cx, cy):
                return True
            return pl.clear[cy * pl.w + cx] > float(self.p['map_ignore_distance'])

        # ── callbacks ────────────────────────────
        def on_map(self, m):
            info = m.info
            q = info.origin.orientation
            if abs(q.z) > 1e-3:
                self.get_logger().warn('Map origin is rotated; smart_nav assumes yaw 0.')
            t0 = time.monotonic()
            pl = GridPlanner(info.width, info.height, info.resolution,
                             info.origin.position.x, info.origin.position.y, m.data,
                             inflate=self.inflate, soft=float(self.p['soft_distance']),
                             allow_unknown=bool(self.p['allow_unknown']))
            pl.update()
            st = GridPlanner(info.width, info.height, info.resolution,
                             info.origin.position.x, info.origin.position.y, m.data,
                             inflate=self.inflate, soft=float(self.p['soft_distance']))
            st.update()
            with self.lock:
                self.planner = pl
                self.static_clear = st
            self.get_logger().info(f'Map {info.width}x{info.height} loaded '
                                   f'({time.monotonic() - t0:.1f} s)')
            if self.state == 'idle':
                self.set_status('idle - send a goal with "2D Goal Pose"')

        def on_scan(self, s):
            self.scan = s

        def on_goal(self, msg):
            q = msg.pose.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            self.goal = (msg.pose.position.x, msg.pose.position.y, yaw)
            self.path = None
            self.follower.reset()
            self.state = 'planning'
            self.blocked_since = None
            self.wait_since = None
            self.progress_t = time.monotonic()
            self.progress_d = INF
            self.get_logger().info(f'New goal x={self.goal[0]:.2f} y={self.goal[1]:.2f} '
                                   f'yaw={math.degrees(yaw):.0f} deg')
            self.request_plan()

        def on_cancel(self, _):
            self.stop('canceled')

        def stop(self, text):
            self.goal = None
            self.path = None
            self.state = 'idle'
            self.publish_cmd(0.0, 0.0)
            self.set_status(text)

        # ── obstacle memory update ───────────────
        def update_memory(self, pose):
            pts, beams = self.scan_points_base(max_r=3.0, with_beams=True)
            if not pts and not beams:
                return
            now = time.monotonic()
            c, s_ = math.cos(pose[2]), math.sin(pose[2])
            new = []
            for bx, by in pts[::2]:                       # every 2nd point is enough
                mx, my = pose[0] + c * bx - s_ * by, pose[1] + s_ * bx + c * by
                if self.is_new_obstacle(mx, my):
                    new.append((mx, my))
            beams_map = [(a + pose[2], r) for a, r in beams]
            self.memory.clear_seen(pose, beams_map, now)
            self.memory.add(new, now)
            self.memory.prune(now)

        # ── planning (background thread) ─────────
        def request_plan(self):
            if self.planning or self.planner is None or self.goal is None:
                return
            pose = self.robot_pose()
            if pose is None:
                self.set_status('no robot position (map -> base_footprint). Set 2D Pose Estimate.')
                return
            self.update_memory(pose)
            extra = self.memory.points(near=(pose[0], pose[1]), radius=4.0)
            self.planning = True
            self.last_plan = time.monotonic()
            goal = self.goal
            threading.Thread(target=self._plan_worker, args=(pose, goal, extra),
                             daemon=True).start()

        def _plan_worker(self, pose, goal, extra):
            try:
                with self.lock:
                    pl = self.planner
                pl.update(extra)
                path, msg = pl.plan((pose[0], pose[1]), (goal[0], goal[1]))
            except Exception as exc:
                path, msg = None, f'planner error: {exc}'
            finally:
                self.planning = False
            if goal is not self.goal:
                return
            if path is None:
                if 'outside the map' in msg:
                    self.path = None
                    self.state = 'failed'
                    self.set_status(f'FAILED: {msg}')
                    return
                # maybe a person / box blocks the way: wait and retry
                self.path = None
                if self.wait_since is None:
                    self.wait_since = time.monotonic()
                self.state = 'waiting'
                self.set_status(f'WAITING: {msg} - retrying every {self.p["retry_period"]:.0f} s')
                return
            self.wait_since = None
            self.path = path
            self.follower.idx = 0
            if self.state in ('planning', 'blocked', 'waiting', 'replanning'):
                self.state = 'driving'
            self.publish_path(path)
            self.get_logger().info(f'Path {len(path) * 0.05:.1f} m ({len(extra)} obstacle points): {msg}')

        def publish_path(self, path):
            self.last_path_pub = time.monotonic()
            msg = Path()
            msg.header.frame_id = self.p['map_frame']
            msg.header.stamp = self.get_clock().now().to_msg()
            for x, y in path:
                ps = PoseStamped()
                ps.header = msg.header
                ps.pose.position.x = x
                ps.pose.position.y = y
                ps.pose.orientation.w = 1.0
                msg.poses.append(ps)
            self.path_pub.publish(msg)

        # ── control loop 10 Hz ───────────────────
        def control(self):
            if self.state in ('idle', 'failed') or self.goal is None:
                return
            now = time.monotonic()
            if self.path and now - self.last_path_pub > 1.0:
                self.publish_path(self.path)          # keep the path visible in RViz
            pose = self.robot_pose()

            if self.state == 'waiting':
                self.publish_cmd(0.0, 0.0)
                if pose is not None:
                    self.update_memory(pose)
                if now - self.wait_since > float(self.p['max_blocked_wait']):
                    self.stop(f'FAILED: no free way for {self.p["max_blocked_wait"]:.0f} s')
                    return
                if not self.planning and now - self.last_plan > float(self.p['retry_period']):
                    self.request_plan()
                return

            if self.state == 'planning' or self.path is None:
                self.publish_cmd(0.0, 0.0)
                if not self.planning and now - self.last_plan > 2.0:
                    self.request_plan()
                if self.planning:
                    self.set_status('planning ...')
                return
            if pose is None:
                self.publish_cmd(0.0, 0.0)
                self.set_status('lost robot position (no map -> base_footprint)')
                return

            self.update_memory(pose)
            v, w, st = self.follower.step(pose, self.path, self.goal[2])
            if st == 'arrived':
                self.stop('ARRIVED')
                return

            # 1) path watchdog: obstacle on the next part of the path -> replan now
            blocked_at = self.memory.first_blocked(
                self.path, self.follower.idx, float(self.p['path_check_distance']), self.path_clear)
            if blocked_at is not None:
                if blocked_at < 0.5:
                    v = 0.0                                   # close: stop until the new path
                elif blocked_at < 1.0:
                    v *= 0.6                                  # medium: slow down
                if (not self.planning and
                        now - self.last_obstacle_plan > float(self.p['replan_cooldown'])):
                    self.last_obstacle_plan = now
                    self.set_status(f'REPLANNING: obstacle on the path {blocked_at:.2f} m ahead')
                    self.request_plan()

            # 2) predictive collision stop (live LiDAR, all directions)
            pts = self.scan_points_base(max_r=2.0)
            horizon = float(self.p['check_time'])
            t_col = predict_collision(pts, v, w, self.footprint, horizon)
            if t_col is not None and t_col <= float(self.p['stop_time']):
                self.publish_cmd(0.0, 0.0)
                if self.blocked_since is None:
                    self.blocked_since = now
                near = min((math.hypot(x, y) for x, y in pts), default=INF)
                self.set_status(f'BLOCKED: obstacle {near:.2f} m from robot centre - replanning')
                if not self.planning and now - self.last_obstacle_plan > float(self.p['replan_cooldown']):
                    self.last_obstacle_plan = now
                    self.request_plan()
                if now - self.blocked_since > float(self.p['max_blocked_wait']):
                    self.stop(f'FAILED: blocked for {self.p["max_blocked_wait"]:.0f} s')
                return
            if t_col is not None:
                scale = max(0.3, t_col / horizon)
                v *= scale
                w *= scale
            self.blocked_since = None

            # 3) progress watchdog
            d_goal = math.hypot(self.goal[0] - pose[0], self.goal[1] - pose[1])
            if d_goal < self.progress_d - 0.05:
                self.progress_d = d_goal
                self.progress_t = now
            elif st == 'driving' and now - self.progress_t > 30.0:
                self.set_status('no progress for 30 s - replanning')
                self.progress_t = now
                self.request_plan()

            # 4) regular replan
            if now - self.last_plan > float(self.p['replan_period']) and st == 'driving':
                self.request_plan()

            self.publish_cmd(v, w)
            if blocked_at is None:
                self.set_status(f'{st}: {d_goal:.2f} m to goal')

    rclpy.init()
    node = AdvancedNav()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.publish_cmd(0.0, 0.0)
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
