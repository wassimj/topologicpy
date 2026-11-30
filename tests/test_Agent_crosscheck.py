"""Agent.py checked against other open-source software.

Two layers, so the tests need no extra dependency in CI:
- reference values computed once with the other software, written here with their source, always run;
- live checks that run the other software when it is installed (pytest.importorskip), skipped otherwise.

NetworkX (BSD-3-Clause): every route an agent takes is as short as NetworkX's Dijkstra path.
JuPedSim (LGPL-3.0, www.jupedsim.org) and Vadere (LGPL-3.0, www.vadere.org; reference values only, it needs Java):
walking times in RiMEA geometries against their models (JuPedSim collision-free speed, Vadere optimal steps),
which move agents freely in the floor polygon and let them avoid each other (Agent follows graph routes alone).
"""
import math
import random

import pytest
from topologicpy.Agent import Agent
from topologicpy.TGraph import TGraph

SPEED = 1.33

# JuPedSim 1.4.2, CollisionFreeSpeedModel, desired speed 1.33 m/s, radius 0.2 m, dt 0.01 s, one agent each
# (computed 2026-11-30): RiMEA test 1 corridor (40 x 2 m, from x = 0.5 to the exit at x = 39.5) and
# RiMEA test 6 L corner (arms 12 x 2 m, from (0.5, 1) to the exit at the top of the second arm).
JUPEDSIM_CORRIDOR_S = 29.35
JUPEDSIM_CORNER_S = 14.66


def graph_of(points, edges, z=0.0):
    return TGraph.ByVerticesEdges([{"id": i, "x": float(p[0]), "y": float(p[1]), "z": z} for i, p in enumerate(points)],
                                  [{"src": a, "dst": b} for a, b in edges], silent=True)


def travel_time(graph, a, b, speed=SPEED):
    events = [Agent.EventByLocation([a[0], a[1], 0], 0.0), Agent.EventByLocation([b[0], b[1], 0], 1000.0)]
    leg = Agent.ByGraph(graph, Agent.ScheduleByEvents(events), speed=speed, silent=True)["legs"][0]
    return leg["arrive"] - leg["leave"]


def corridor_time():
    return travel_time(graph_of([(0.5, 1.0), (39.5, 1.0)], [(0, 1)]), (0.5, 1.0), (39.5, 1.0))


def corner_time():
    return travel_time(graph_of([(0.5, 1.0), (11.0, 1.0), (11.0, 11.5)], [(0, 1), (1, 2)]), (0.5, 1.0), (11.0, 11.5))


def test_corridor_matches_jupedsim_reference():
    # Free walking in a straight corridor: the two models agree within 1 %.
    assert corridor_time() == pytest.approx(JUPEDSIM_CORRIDOR_S, rel=0.01)


def test_corner_is_longer_than_jupedsim_reference_but_within_10_percent():
    # A graph route follows the corridor's centre line; a free walker cuts the corner. So Agent takes
    # longer, by less than 10 % here (15.79 s against 14.66 s).
    t = corner_time()
    assert JUPEDSIM_CORNER_S < t <= 1.10 * JUPEDSIM_CORNER_S


def jupedsim_time(area_points, exit_points, start):
    jps = pytest.importorskip("jupedsim")
    shapely = pytest.importorskip("shapely")
    sim = jps.Simulation(model=jps.CollisionFreeSpeedModel(), geometry=shapely.Polygon(area_points), dt=0.01)
    exit_id = sim.add_exit_stage(exit_points)
    journey = sim.add_journey(jps.JourneyDescription([exit_id]))
    sim.add_agent(jps.CollisionFreeSpeedModelAgentParameters(journey_id=journey, stage_id=exit_id, position=start,
                                                             desired_speed=SPEED, radius=0.2))
    while sim.agent_count() > 0 and sim.elapsed_time() < 600:
        sim.iterate()
    return sim.elapsed_time()


def test_live_jupedsim_reproduces_the_reference_values():
    corridor = jupedsim_time([(0, 0), (40, 0), (40, 2), (0, 2)], [(39.5, 0), (40, 0), (40, 2), (39.5, 2)], (0.5, 1.0))
    corner = jupedsim_time([(0, 0), (12, 0), (12, 12), (10, 12), (10, 2), (0, 2)], [(10, 11.5), (12, 11.5), (12, 12), (10, 12)], (0.5, 1.0))
    assert corridor == pytest.approx(JUPEDSIM_CORRIDOR_S, abs=0.05)
    assert corner == pytest.approx(JUPEDSIM_CORNER_S, abs=0.05)
    assert corridor_time() == pytest.approx(corridor, rel=0.01)
    assert corner < corner_time() <= 1.10 * corner


# Vadere 4.0 (LGPL-3.0, www.vadere.org), Optimal Steps Model, its own RiMEA scenarios run unchanged with
# their fixed seed 1 (computed 2026-11-30): rimea_01_pathway_discrete_brute_force (40 walkers at 1.34 m/s,
# spawned at x 1 to 2, target from x = 42) and rimea_06_corner (20 walkers spawned in x 1.2 to 7.2,
# y 1.2 to 2.8, speeds 1.34 +- 0.26 m/s, corner at x 11 to 14, target from y = 15).
VADERE_CORRIDOR_MEAN_S = 30.15
VADERE_CORNER_MEDIAN_S, VADERE_CORNER_LAST_S = 19.2, 27.6


def test_corridor_matches_vadere_reference():
    # A walker from the middle of Vadere's source (x = 1.5) to its target at x = 42, at 1.34 m/s.
    t = travel_time(graph_of([(1.5, 1.5), (42.0, 1.5)], [(0, 1)]), (1.5, 1.5), (42.0, 1.5), speed=1.34)
    assert t == pytest.approx(VADERE_CORRIDOR_MEAN_S, rel=0.02)


def test_corner_crowd_clears_earlier_than_vadere_without_congestion():
    # 20 walkers over Vadere's source area along the centre line of its corner at 1.34 m/s. With no
    # interaction they all clear well before Vadere's crowd (36 % earlier in the replay of its own
    # walkers); the median stays inside the range of Vadere's arrivals (10.4 to 27.6 s).
    times = []
    for k in range(20):
        start = (1.5 + 0.6 * (k % 10), 1.5 + 1.0 * (k // 10))
        g = graph_of([start, (12.0, start[1]), (12.0, 15.0)], [(0, 1), (1, 2)])
        times.append(travel_time(g, start, (12.0, 15.0), speed=1.34))
    times.sort()
    assert max(times) < VADERE_CORNER_LAST_S
    assert 10.4 <= times[len(times) // 2] <= VADERE_CORNER_LAST_S


@pytest.mark.parametrize("seed", range(5))
def test_routes_are_as_short_as_networkx_dijkstra(seed):
    nx = pytest.importorskip("networkx")
    rng = random.Random(seed)
    points = [(rng.uniform(0, 30), rng.uniform(0, 30)) for _ in range(40)]
    edges = set()
    for i, p in enumerate(points):
        for j in sorted(range(len(points)), key=lambda k: math.dist(p, points[k]))[1:4]:
            edges.add((min(i, j), max(i, j)))
    graph = graph_of(points, sorted(edges))
    G = nx.Graph()
    G.add_weighted_edges_from((a, b, math.dist(points[a], points[b])) for a, b in edges)
    for _ in range(20):
        a, b = rng.sample(range(len(points)), 2)
        if not nx.has_path(G, a, b):
            continue
        expected = nx.dijkstra_path_length(G, a, b)
        assert travel_time(graph, points[a], points[b], speed=1.0) == pytest.approx(expected, abs=1e-6)
