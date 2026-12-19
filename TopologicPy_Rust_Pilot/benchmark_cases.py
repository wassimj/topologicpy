"""Deterministic fixtures for the notebook and parity tests."""
from itertools import product


def grid_graph(side, directed=False):
    from topologicpy.TGraph import TGraph
    edges = []
    for y, x in product(range(side), repeat=2):
        i = y*side+x
        if x+1 < side:
            edges.append((i, i+1))
        if y+1 < side:
            edges.append((i, i+side))
    return TGraph.ByEdgeIndexPairs(side*side, edges, directed=directed,
                                   ontology=False)


def tiled_shell(side):
    """One closed cube, each side tiled by side**2 unit quadrilaterals."""
    faces = []
    for axis in range(3):
        other = [k for k in range(3) if k != axis]
        for fixed in (0, side):
            for x, y in product(range(side), repeat=2):
                ring = []
                for i, j in ((x,y),(x+1,y),(x+1,y+1),(x,y+1)):
                    p = [0.,0.,0.]
                    p[axis] = float(fixed)
                    p[other[0]], p[other[1]] = float(i), float(j)
                    ring.append(p)
                if (axis == 1) != (fixed == 0):
                    ring.reverse()
                faces.append(ring)
    return faces


def shared_plan(side):
    """Grid of faces, each ring in slightly perturbed local coordinates."""
    plan = []
    for x, y in product(range(side), repeat=2):
        dx = ((x+y) % 3 - 1)*1e-9
        plan.append(([(x+dx,y,0.),(x+1+dx,y,0.),
                      (x+1+dx,y+1,0.),(x+dx,y+1,0.)], []))
    return plan


def assert_equal(a, b):
    import numpy as np
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys()
        for k in a:
            assert_equal(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        assert isinstance(b, (tuple, list)) and len(a) == len(b)
        for x, y in zip(a,b):
            assert_equal(x,y)
    elif isinstance(a, float):
        np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-12)
    else:
        assert a == b, (a,b)
