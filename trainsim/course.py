"""Obstacle courses: things in the way, points to reach, and finding a route."""
import heapq
import math

import numpy as np

SIZES = {"box": 3, "cylinder": 2}  # box: length, width, height. cylinder: diameter, height


class CourseError(ValueError):
    """A problem with a course, worded for the person who drew it."""


def _numbers(values, count, what, low=-50, high=50):
    ok = isinstance(values, (list, tuple)) and len(values) == count and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and low <= v <= high for v in values)
    if not ok:
        raise CourseError(f"{what} needs {count} numbers between {low} and {high}")
    return [float(v) for v in values]


def clean(course):
    """Check a course and return it in its standard form."""
    if not isinstance(course, dict):
        raise CourseError("A course needs 'obstacles' and 'points'")
    obstacles, points = course.get("obstacles") or [], course.get("points") or []
    if len(obstacles) > 60 or len(points) > 40:
        raise CourseError("A course can have up to 60 obstacles and 40 points")
    out = []
    for i, o in enumerate(obstacles, 1):
        kind = o.get("type") if isinstance(o, dict) else None
        if kind not in SIZES:
            raise CourseError(f"Obstacle {i}: type must be box or cylinder")
        item = dict(type=kind, at=_numbers(o.get("at"), 2, f"Obstacle {i} position"),
                    size=_numbers(o.get("size"), SIZES[kind], f"Obstacle {i} size", 0.01, 20))
        if kind == "box":
            item["turn"] = _numbers([o.get("turn", 0)], 1, f"Obstacle {i} turn", -360, 360)[0]
        out.append(item)
    return dict(obstacles=out, points=[_numbers(p, 2, f"Point {i}") for i, p in enumerate(points, 1)])


def distance(obstacle, xy):
    """Distance from points (n, 2) to an obstacle's edge; 0 inside it."""
    d = np.asarray(xy, float) - obstacle["at"]
    if obstacle["type"] == "cylinder":
        return np.maximum(np.hypot(d[..., 0], d[..., 1]) - obstacle["size"][0] / 2, 0)
    a = math.radians(obstacle["turn"])
    c, s = math.cos(a), math.sin(a)
    x = np.abs(d[..., 0] * c + d[..., 1] * s) - obstacle["size"][0] / 2
    y = np.abs(-d[..., 0] * s + d[..., 1] * c) - obstacle["size"][1] / 2
    return np.hypot(np.maximum(x, 0), np.maximum(y, 0))


class Planner:
    """Finds routes that keep the robot's whole width clear of every obstacle."""

    def __init__(self, course, radius, start=(0, 0)):
        self.obstacles, self.radius = course["obstacles"], radius
        spots = np.array([start, *course["points"], *[o["at"] for o in self.obstacles]], float)
        reach = max([max(o["size"]) for o in self.obstacles], default=0) + 3 * radius
        self.low = spots.min(0) - reach
        span = spots.max(0) + reach - self.low
        self.cell = max(radius / 4, float(span.max()) / 200)
        self.shape = tuple(int(n) for n in np.ceil(span / self.cell) + 1)
        grid = np.stack(np.meshgrid(*[np.arange(n) for n in self.shape], indexing="ij"), -1)
        room = self.room(self.low + grid * self.cell)
        self.blocked = room < radius
        # Prefer a wide berth where there is space for one.
        self.cost = 1 + 2 * np.clip(2 - room / radius, 0, 1)

    def room(self, xy):
        xy = np.asarray(xy, float)
        return np.min([distance(o, xy) for o in self.obstacles], axis=0) if self.obstacles \
            else np.full(xy.shape[:-1], np.inf)

    def _cell(self, xy):
        c = np.clip(np.round((np.asarray(xy) - self.low) / self.cell).astype(int), 0, np.array(self.shape) - 1)
        if self.blocked[tuple(c)]:  # brushing an obstacle: step to the nearest clear spot
            free = np.argwhere(~self.blocked)
            c = free[np.argmin(((free - c) ** 2).sum(1))]
        return tuple(int(v) for v in c)

    def clear(self, a, b):
        n = max(2, int(math.dist(a, b) / (self.cell / 2)) + 1)
        return bool((self.room(np.linspace(a, b, n)) >= self.radius * 0.98).all())

    def route(self, a, b):
        """Corner points from a to b (without a), or None if there's no way through."""
        a, b = [float(v) for v in a], [float(v) for v in b]
        if self.clear(a, b):
            return [b]
        start, goal = self._cell(a), self._cell(b)
        best, came, queue = {start: 0.0}, {}, [(0.0, start)]
        while queue:
            _, here = heapq.heappop(queue)
            if here == goal:
                break
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nxt = (here[0] + dx, here[1] + dy)
                    if nxt == here or not (0 <= nxt[0] < self.shape[0] and 0 <= nxt[1] < self.shape[1]) \
                            or self.blocked[nxt]:
                        continue
                    g = best[here] + math.hypot(dx, dy) * self.cost[nxt]
                    if g < best.get(nxt, math.inf):
                        best[nxt], came[nxt] = g, here
                        heapq.heappush(queue, (g + math.dist(nxt, goal), nxt))
        else:
            return None
        cells = [goal]
        while cells[-1] != start:
            cells.append(came[cells[-1]])
        path = [(self.low + np.array(c) * self.cell).tolist() for c in cells[::-1]] + [b]
        # Pull the route tight: skip corners that can be cut safely.
        out, at, i = [], path[0], 0
        while i < len(path) - 1:
            j = next((k for k in range(len(path) - 1, i + 1, -1) if self.clear(at, path[k])), i + 1)
            out.append(path[j])
            at, i = path[j], j
        return out


class Navigator:
    """Steers from point to point: gives the robot a heading and a speed."""

    def __init__(self, course, radius, reach):
        self.points, self.reach = course["points"], reach
        if not self.points:
            raise CourseError("Add at least one point for the robot to reach")
        self.planner = Planner(course, radius)
        at = [0.0, 0.0]
        for i, p in enumerate(self.points, 1):
            if self.planner.room(p) < radius:
                raise CourseError(f"Point {i} is too close to an obstacle for this robot. "
                                  f"It needs {radius * 100:.0f} cm of space around it.")
            if self.planner.route(at, p) is None:
                raise CourseError(f"There's no gap wide enough to get to point {i}. "
                                  f"This robot needs {radius * 200:.0f} cm.")
            at = p
        self.reset()

    def reset(self):
        self.next, self.path, self.wait = 0, [], 0

    @property
    def finished(self):
        return self.next >= len(self.points)

    def steer(self, xy):
        """Heading to walk in, given where the robot is now."""
        while not self.finished and math.dist(xy, self.points[self.next]) < self.reach:
            self.next, self.wait = self.next + 1, 0
        if self.finished:
            return None
        if self.wait <= 0:  # plan again once a second, in case it has drifted
            self.path = self.planner.route(xy, self.points[self.next]) or [self.points[self.next]]
            self.wait = 50
        self.wait -= 1
        while len(self.path) > 1 and math.dist(xy, self.path[0]) < 0.5 * self.reach:
            self.path.pop(0)
        return math.atan2(self.path[0][1] - xy[1], self.path[0][0] - xy[0])
