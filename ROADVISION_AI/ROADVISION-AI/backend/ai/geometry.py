from math import hypot


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def difference(a, b):
    return a[0] - b[0], a[1] - b[1]


def signed_distance(a, b, p):
    segment = difference(b, a)
    return cross(segment, difference(p, a)) / hypot(*segment)


def crossing(p, q, a, b):
    """Return the interpolation fraction along p→q for a finite-segment crossing."""
    move = difference(q, p)
    line = difference(b, a)
    offset = difference(a, p)
    denominator = cross(move, line)
    if abs(denominator) < 1e-9:
        return None
    t, u = cross(offset, line) / denominator, cross(offset, move) / denominator
    return t if 0 <= t <= 1 and 0 <= u <= 1 else None


def segments_intersect(a, b, c, d):
    if crossing(a, b, c, d) is not None:
        return True

    def on_segment(p, q, vertex):
        return (abs(signed_distance(p, q, vertex)) <= 1e-9
                and all(min(x, y) - 1e-9 <= z <= max(x, y) + 1e-9 for x, y, z in zip(p, q, vertex)))

    return any(on_segment(*args) for args in ((a, b, c), (a, b, d), (c, d, a), (c, d, b)))
