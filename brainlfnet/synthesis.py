"""Current-balanced field synthesis for a common Iz reference."""
from collections.abc import Mapping
from numbers import Real

import numpy as np

from .inference import active_names, columns


def synthesize_tes(leadfield, currents, names=None):
    """Return grid-axis vectors in V/m for signed electrode currents in mA.

    Include any Iz current explicitly. Unspecified currents are zero.
    """
    active = columns() if names is None else active_names(names)
    if leadfield.ndim != 3 or leadfield.shape[1:] != (len(active), 3):
        raise ValueError("Expected leadfield with shape [N, number of active columns, 3]")
    if not isinstance(currents, Mapping) or not currents:
        raise ValueError("Supply a nonempty electrode-to-current mapping")
    for name, value in currents.items():
        if name != "Iz" and name not in active:
            raise ValueError(f"No predicted column for {name!r}")
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError(f"Expected finite current in mA for {name}")
    if abs(sum(float(v) for v in currents.values())) > 1e-8:
        raise ValueError("Currents including Iz must sum to zero in mA")
    result = np.zeros((len(leadfield), 3), dtype=np.float64)
    for name, value in currents.items():
        if name != "Iz" and value:
            result += float(value) * leadfield[:, active.index(name)].astype(np.float64)
    result = result.astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite synthesized field")
    return result


def ti_envelope(first, second):
    """Maximum directional modulation amplitude for two real vector fields."""
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3:
        raise ValueError("Carrier fields must both have shape [N, 3]")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Nonfinite carrier field")
    dot = np.sum(a * b, axis=1)
    smaller_sq = np.minimum(np.sum(a * a, axis=1), np.sum(b * b, axis=1))
    result = 2 * np.sqrt(smaller_sq)
    # Turn obtuse angles acute. When the weaker carrier can be aligned,
    # twice its norm is attainable. Otherwise use the common projection.
    use = np.abs(dot) < smaller_sq
    u, v = a[use], b[use].copy()
    v[dot[use] < 0] *= -1
    result[use] = (2 * np.linalg.norm(np.cross(u, v), axis=1)
                   / np.linalg.norm(u - v, axis=1))
    return result.astype(np.float32)


def synthesize_ti(leadfield, carrier_1, carrier_2, names=None):
    """Return maximum TI modulation amplitude in V/m for two peak-current maps."""
    return ti_envelope(synthesize_tes(leadfield, carrier_1, names),
                       synthesize_tes(leadfield, carrier_2, names))
