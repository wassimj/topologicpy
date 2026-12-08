"""Verification cases for Agent.py after the RiMEA guideline (RiMEA e.V., Guideline for Microscopic
Evacuation Analysis, version 4.1.1), the cases open-source crowd models such as JuPedSim and Vadere
are checked against. Only the cases that apply to agents following schedules over a graph, with no
interaction between agents, are here: Test 1 (walking speed kept in a corridor), Test 6 (turning a
corner without crossing walls) and Test 10 (assigned exits are used)."""
import math

import pytest
from topologicpy.Agent import Agent
from topologicpy.TGraph import TGraph


def graph_of(points, edges):
    return TGraph.ByVerticesEdges([{"id": i, "x": float(x), "y": float(y), "z": 0.0} for i, (x, y) in enumerate(points)],
                                  [{"src": a, "dst": b} for a, b in edges], silent=True)


def test_rimea_1_walking_speed_in_a_corridor():
    # A 40 m corridor, 2 m wide, walked at 1.33 m/s: the guideline asks 26 to 34 s; the model gives 40 / 1.33.
    graph = graph_of([(0, 1), (10, 1), (20, 1), (30, 1), (40, 1)], [(0, 1), (1, 2), (2, 3), (3, 4)])
    events = [Agent.EventByLocation([0, 1, 0], 0.0), Agent.EventByLocation([40, 1, 0], 100.0)]
    agent = Agent.ByGraph(graph, Agent.ScheduleByEvents(events), speed=1.33, silent=True)
    leg = agent["legs"][0]
    travel = leg["arrive"] - leg["leave"]
    assert 26.0 <= travel <= 34.0
    assert travel == pytest.approx(40.0 / 1.33)


def inside_l_corridor(x, y, width=2.0, length=12.0):
    """An L corridor: along x from (0, 0) to (length, width), then up y from (length - width, 0) to (length, length)."""
    leg_x = 0.0 <= x <= length and 0.0 <= y <= width
    leg_y = length - width <= x <= length and 0.0 <= y <= length
    return leg_x or leg_y


def test_rimea_6_turning_a_corner_without_crossing_walls():
    # 20 agents spread along the first arm of an L corridor (2 m wide) walk to the end of the second arm,
    # over a graph on the corridor's centre line; no position may fall outside the corridor.
    centre = [(0.5, 1), (4, 1), (8, 1), (11, 1), (11, 4), (11, 8), (11, 11.5)]
    graph = graph_of(centre, [(i, i + 1) for i in range(len(centre) - 1)])
    agents = []
    for k in range(20):
        start = [0.5 + 0.5 * k, 1.0, 0.0]
        events = [Agent.EventByLocation(start, 0.0), Agent.EventByLocation([11, 11.5, 0], 60.0)]
        agents.append(Agent.ByGraph(graph, Agent.ScheduleByEvents(events), speed=1.33, silent=True))
    for agent in agents:
        for _, x, y, _ in Agent.Trajectory(agent, 0.0, 70.0, timeStep=0.25):
            assert inside_l_corridor(x, y), (agent["name"], x, y)
        assert Agent.Position(agent, 70.0)[:2] == [11.0, 11.5]


def test_rimea_10_assigned_exits_are_used():
    # Rooms along a corridor with a main exit at x = 0 and a secondary exit at x = 30. Agents are assigned
    # an exit; each must leave by its own, even when the other is nearer.
    corridor = [(0, 0), (10, 0), (20, 0), (30, 0)]
    rooms = [(5, 4), (15, 4), (25, 4)]
    points = corridor + rooms
    edges = [(0, 1), (1, 2), (2, 3), (4, 1), (5, 2), (6, 3)]
    graph = graph_of(points, edges)
    exits = {"main": [0, 0, 0], "secondary": [30, 0, 0]}
    assigned = [(rooms[0], "secondary"), (rooms[1], "main"), (rooms[2], "main"), (rooms[1], "secondary")]
    for room, exit_name in assigned:
        events = [Agent.EventByLocation([room[0], room[1], 0], 0.0), Agent.EventByLocation(exits[exit_name], 120.0)]
        agent = Agent.ByGraph(graph, Agent.ScheduleByEvents(events), speed=1.33, silent=True)
        assert Agent.Position(agent, 200.0) == [float(c) for c in exits[exit_name]]
        nearer = min(exits, key=lambda e: math.dist(exits[e][:2], room))
        if nearer != exit_name:
            assert agent["legs"][0]["length"] > min(math.dist(exits[e][:2], room) for e in exits)
