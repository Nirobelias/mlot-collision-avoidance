"""The paper's equations, in SI units."""
G = 9.814          # m/s^2, the value used in the paper
MU_DRY, MU_WET = 0.7, 0.4


def safe_distance(v, t=3.0):
    """Eq. 1, the three-second rule: S_d = t V_c."""
    return t * v


def paper_distance_cm(height_px):
    """Eq. 2, the paper's calibration for its own camera and objects. Fit your own with fit_distance."""
    return -1.1333 * height_px + 116.67


def braking_distance(v, mu=MU_WET):
    """Eq. 3 and 7: V^2 / (2 mu g)."""
    return v * v / (2 * mu * G)


def stopping_distance(v, reaction_s, mu=MU_WET):
    """Eq. 4: distance covered while reacting, plus braking distance."""
    return v * reaction_s + braking_distance(v, mu)


def deceleration(mu=MU_WET):
    """Eq. 9: a = mu g."""
    return mu * G


def stopping_time(v, mu=MU_WET):
    return v / deceleration(mu)


def fit_distance(height_px, distance_cm):
    """Least-squares fits of distance against pixel height.

    Returns (slope, intercept) for the paper's straight line, and k for the
    pinhole model D = k / h, which follows the true geometry over a wider range.
    """
    n = len(height_px)
    mx, my = sum(height_px) / n, sum(distance_cm) / n
    slope = sum((h - mx) * (d - my) for h, d in zip(height_px, distance_cm)) / sum((h - mx) ** 2 for h in height_px)
    k = sum(d / h for h, d in zip(height_px, distance_cm)) / sum(1 / h ** 2 for h in height_px)
    return (slope, my - slope * mx), k
