"""Agents moving over a TGraph by a schedule (Agent.py; Jabi, Xue, Woolley and Kaouri 2025, Eq. 1 and 2)."""
import json
import math

import pytest
from topologicpy.Agent import Agent
from topologicpy.TGraph import TGraph


def line_graph(length=10.0):
    """Two vertices `length` metres apart on the x axis."""
    return TGraph.ByVerticesEdges([{"id": 0, "x": 0.0, "y": 0.0, "z": 0.0}, {"id": 1, "x": length, "y": 0.0, "z": 0.0}],
                                  [{"src": 0, "dst": 1}], silent=True)


def square_graph():
    """A 10 x 5 m rectangle: 0 (0,0), 1 (10,0), 2 (10,5), 3 (0,5); both ways from 0 to 2 are 15 m."""
    pts = [(0, 0), (10, 0), (10, 5), (0, 5)]
    return TGraph.ByVerticesEdges([{"id": i, "x": float(x), "y": float(y), "z": 0.0} for i, (x, y) in enumerate(pts)],
                                  [{"src": 0, "dst": 1}, {"src": 1, "dst": 2}, {"src": 2, "dst": 3}, {"src": 0, "dst": 3}], silent=True)


def walker(graph, a, b, arrival, start=0.0, speed=1.2):
    events = [Agent.EventByLocation(a, start), Agent.EventByLocation(b, arrival)]
    return Agent.ByGraph(graph, Agent.ScheduleByEvents(events), speed=speed, silent=True)


def test_time_to_leave_is_eq_2():
    # A = 60 s, L = 12 m, S = 1.2 m/s: T = 60 - 10 = 50 s.
    assert Agent.TimeToLeave(60, 12, 1.2) == pytest.approx(50.0)
    assert Agent.TimeToLeave(60, 12, 0) is None


def test_position_on_a_path_is_eq_1():
    # A 10 m path at 1.2 m/s arriving at 100 s leaves at 100 - 10 / 1.2; 5 s later it is 6 m along.
    agent = walker(line_graph(), [0, 0, 0], [10, 0, 0], arrival=100.0)
    leave = 100.0 - 10.0 / 1.2
    assert agent["legs"][0]["leave"] == pytest.approx(leave)
    assert Agent.Position(agent, leave + 5.0)[0] == pytest.approx(6.0)
    assert agent["legs"][0]["late"] == 0.0


def test_waiting_before_leaving_and_after_arriving():
    agent = walker(line_graph(), [0, 0, 0], [10, 0, 0], arrival=100.0)
    assert Agent.Position(agent, 50.0) == [0.0, 0.0, 0.0]          # waits at the first event's vertex
    assert Agent.Position(agent, -10.0) == [0.0, 0.0, 0.0]         # before the schedule starts
    assert Agent.Position(agent, 100.0) == [10.0, 0.0, 0.0]        # arrives on time
    assert Agent.Position(agent, 1000.0) == [10.0, 0.0, 0.0]       # stays at the last event


def test_events_snap_to_the_nearest_vertex():
    agent = walker(line_graph(), [0.4, 0.3, 0], [9.6, -0.2, 0], arrival=100.0)
    assert agent["start"] == [0.0, 0.0, 0.0]
    assert Agent.Position(agent, 200.0) == [10.0, 0.0, 0.0]


def test_zero_length_path_does_not_divide_by_zero():
    # Both events nearest the same vertex: the agent stays, with no division by the length.
    agent = walker(line_graph(), [0, 0, 0], [0.2, 0, 0], arrival=30.0)
    leg = agent["legs"][0]
    assert leg["length"] == 0.0 and leg["late"] == 0.0
    for t in (0.0, 15.0, 30.0, 60.0):
        assert Agent.Position(agent, t) == [0.0, 0.0, 0.0]


def test_infeasible_schedule_arrives_late_without_jumping():
    # 10 m at 1.2 m/s needs 8.33 s but the gap is 5 s: leave at 0, arrive at 8.33 s, 3.33 s late.
    agent = walker(line_graph(), [0, 0, 0], [10, 0, 0], arrival=5.0)
    leg = agent["legs"][0]
    assert leg["leave"] == pytest.approx(0.0)
    assert leg["late"] == pytest.approx(10.0 / 1.2 - 5.0)
    assert Agent.Lateness(agent) == [pytest.approx(10.0 / 1.2 - 5.0)]
    assert Agent.Position(agent, 5.0)[0] == pytest.approx(6.0)      # partway at the scheduled arrival
    traj = Agent.Trajectory(agent, 0.0, 12.0, timeStep=0.1)
    for (t0, *p0), (t1, *p1) in zip(traj, traj[1:]):
        assert math.dist(p0, p1) <= 1.2 * (t1 - t0) + 1e-6           # never faster than walking


def test_a_late_arrival_delays_the_next_leg():
    # Arrives at event 1 late (8.33 s instead of 5 s), so cannot leave it before 8.33 s.
    events = [Agent.EventByLocation([0, 0, 0], 0.0), Agent.EventByLocation([10, 0, 0], 5.0), Agent.EventByLocation([0, 0, 0], 6.0)]
    agent = Agent.ByGraph(line_graph(), Agent.ScheduleByEvents(events), speed=1.2, silent=True)
    assert agent["legs"][1]["leave"] == pytest.approx(10.0 / 1.2)
    assert agent["legs"][1]["arrive"] == pytest.approx(20.0 / 1.2)


def test_overlapping_schedule_is_refused():
    a, b = Agent.EventByLocation([0, 0, 0], 10.0), Agent.EventByLocation([1, 0, 0], 10.0)
    assert Agent.ScheduleByEvents([a, b], silent=True) is None
    c, d = Agent.EventByLocation([0, 0, 0], 0.0, endTime=20.0), Agent.EventByLocation([1, 0, 0], 10.0)
    assert Agent.ScheduleByEvents([c, d], silent=True) is None
    assert Agent.EventByLocation([0, 0, 0], 10.0, endTime=5.0, silent=True) is None


def test_schedule_is_sorted_by_start_time():
    late, early = Agent.EventByLocation([10, 0, 0], 50.0, activity="meeting"), Agent.EventByLocation([0, 0, 0], 0.0, activity="desk")
    assert [e["activity"] for e in Agent.ScheduleByEvents([late, early])] == ["desk", "meeting"]


def test_closed_door_vertex_is_never_on_a_path():
    # Vertex 3 soft-deleted (a closed door): the agent goes 0 -> 1 -> 2, never through (0, 5).
    graph = square_graph()
    graph.RemoveVertex(3, silent=True)
    agent = walker(graph, [0, 0, 0], [10, 5, 0], arrival=100.0)
    assert agent["legs"][0]["vertices"] == [0, 1, 2]
    for _, x, y, _ in Agent.Trajectory(agent, 80.0, 100.0, timeStep=0.5):
        assert not (x == pytest.approx(0.0) and y == pytest.approx(5.0))


def test_unreachable_event_leaves_the_agent_in_place():
    graph = TGraph.ByVerticesEdges([{"id": 0, "x": 0.0, "y": 0.0, "z": 0.0}, {"id": 1, "x": 10.0, "y": 0.0, "z": 0.0}], [], silent=True)
    agent = walker(graph, [0, 0, 0], [10, 0, 0], arrival=100.0)
    assert agent["legs"][0]["reachable"] is False
    assert Agent.Position(agent, 500.0) == [0.0, 0.0, 0.0]
    assert Agent.Lateness(agent) == [None]


def test_after_an_unreachable_event_the_agent_goes_on():
    # Event 1 at (0, 5) is on a vertex with no edges (a room cut off); the agent waits at (0, 0),
    # then walks to event 2 at (10, 0). (A soft-deleted vertex is not cut off: events snap to active vertices.)
    graph = TGraph.ByVerticesEdges([{"id": 0, "x": 0.0, "y": 0.0, "z": 0.0}, {"id": 1, "x": 10.0, "y": 0.0, "z": 0.0},
                                    {"id": 2, "x": 0.0, "y": 5.0, "z": 0.0}], [{"src": 0, "dst": 1}], silent=True)
    events = [Agent.EventByLocation([0, 0, 0], 0.0), Agent.EventByLocation([0, 5, 0], 50.0), Agent.EventByLocation([10, 0, 0], 100.0)]
    agent = Agent.ByGraph(graph, Agent.ScheduleByEvents(events), speed=1.0, silent=True)
    assert [leg["reachable"] for leg in agent["legs"]] == [False, True]
    assert Agent.Position(agent, 60.0) == [0.0, 0.0, 0.0]
    assert Agent.Position(agent, 95.0)[0] == pytest.approx(5.0)
    assert Agent.Position(agent, 200.0) == [10.0, 0.0, 0.0]


def test_positions_conserve_the_agents():
    graph = square_graph()
    agents = [walker(graph, [0, 0, 0], [10, 5, 0], arrival=60.0 + 10 * k) for k in range(5)]
    for t in range(0, 120, 7):
        positions = Agent.Positions(agents, float(t))
        assert len(positions) == len(agents) and all(p is not None for p in positions)


def test_invalid_inputs_return_none():
    graph = line_graph()
    schedule = Agent.ScheduleByEvents([Agent.EventByLocation([0, 0, 0], 0.0), Agent.EventByLocation([10, 0, 0], 50.0)])
    assert Agent.ByGraph("not a graph", schedule, silent=True) is None
    assert Agent.ByGraph(graph, schedule, speed=0, silent=True) is None
    assert Agent.ByGraph(graph, [], silent=True) is None
    assert Agent.EventByLocation("nowhere", 0.0, silent=True) is None
    assert Agent.Position({}, 0.0, silent=True) is None


def test_walks_a_3d_path():
    # 4 m along the floor, then a 5 m stair rising 3 m (9 m in all) at 1 m/s arriving at 100 s:
    # it leaves at 91 s; at 97 s it is 2 m up the stair, at (4 + 1.6, 0, 1.2).
    graph = TGraph.ByVerticesEdges([{"id": 0, "x": 0.0, "y": 0.0, "z": 0.0}, {"id": 1, "x": 4.0, "y": 0.0, "z": 0.0},
                                    {"id": 2, "x": 8.0, "y": 0.0, "z": 3.0}], [{"src": 0, "dst": 1}, {"src": 1, "dst": 2}], silent=True)
    agent = walker(graph, [0, 0, 0], [8, 0, 3], arrival=100.0, speed=1.0)
    assert agent["legs"][0]["length"] == pytest.approx(9.0)
    assert Agent.Position(agent, 97.0) == pytest.approx([5.6, 0.0, 1.2])


def test_weighted_route_is_timed_by_its_real_length():
    # The direct 10 m edge costs 100, the 14.14 m detour through (5, 5) costs 2: with edgeKey "cost" the agent
    # takes the detour, and its time to leave is set by the detour's 14.14 m, not by the cost.
    graph = TGraph.ByVerticesEdges([{"id": 0, "x": 0.0, "y": 0.0, "z": 0.0}, {"id": 1, "x": 5.0, "y": 5.0, "z": 0.0},
                                    {"id": 2, "x": 10.0, "y": 0.0, "z": 0.0}],
                                   [{"src": 0, "dst": 2, "cost": 100.0}, {"src": 0, "dst": 1, "cost": 1.0}, {"src": 1, "dst": 2, "cost": 1.0}], silent=True)
    events = [Agent.EventByLocation([0, 0, 0], 0.0), Agent.EventByLocation([10, 0, 0], 100.0)]
    agent = Agent.ByGraph(graph, Agent.ScheduleByEvents(events), speed=1.0, edgeKey="cost", silent=True)
    assert agent["legs"][0]["vertices"] == [0, 1, 2]
    assert agent["legs"][0]["leave"] == pytest.approx(100.0 - 2 * math.sqrt(50.0))


def test_agent_survives_json():
    agent = walker(square_graph(), [0, 0, 0], [10, 5, 0], arrival=60.0)
    again = json.loads(json.dumps(agent))
    for t in (0.0, 47.5, 50.0, 55.0, 60.0):
        assert Agent.Position(again, t) == Agent.Position(agent, t)


def test_event_at_a_topologic_vertex():
    pytest.importorskip("OCC")
    from topologicpy.Vertex import Vertex
    event = Agent.EventByLocation(Vertex.ByCoordinates(10, 0, 0), 50.0)
    assert event["location"] == [10.0, 0.0, 0.0]


def test_position_as_topologic_vertex():
    pytest.importorskip("OCC")
    from topologicpy.Vertex import Vertex
    agent = walker(line_graph(), [0, 0, 0], [10, 0, 0], arrival=100.0)
    v = Agent.Position(agent, 1000.0, asTopologic=True)
    assert Vertex.Coordinates(v) == pytest.approx([10.0, 0.0, 0.0])


def test_inputs_that_are_not_numbers_return_none():
    # Review 2026-12-01: these raised TypeError or ValueError before; now they return None like the other bad inputs.
    agent = walker(line_graph(), [0, 0, 0], [10, 0, 0], arrival=100.0)
    assert Agent.EventByLocation([0, 0, 0], 0.0, endTime="later", silent=True) is None
    assert Agent.EventByLocation([0, 0, 0], True, silent=True) is None
    assert Agent.TimeToLeave(10, 5, "fast") is None
    assert Agent.Position(agent, "noon", silent=True) is None
    assert Agent.Position(agent, float("nan"), silent=True) is None
    assert Agent.Trajectory(agent, timeStep="one second", silent=True) is None
    assert Agent.ByGraph(line_graph(), agent["events"], speed=True, silent=True) is None


def test_trajectory_refuses_an_end_before_its_start():
    agent = walker(line_graph(), [0, 0, 0], [10, 0, 0], arrival=100.0)
    assert Agent.Trajectory(agent, 50.0, 10.0, silent=True) is None
    assert Agent.Trajectory({"events": agent["events"], "legs": []}, silent=True) is None


def test_a_path_through_a_vertex_without_coordinates_is_refused():
    graph = TGraph.ByVerticesEdges([{"id": 0, "x": 0.0, "y": 0.0, "z": 0.0}, {"id": 1, "name": "no coordinates"},
                                    {"id": 2, "x": 10.0, "y": 0.0, "z": 0.0}], [{"src": 0, "dst": 1}, {"src": 1, "dst": 2}], silent=True)
    assert walker(graph, [0, 0, 0], [10, 0, 0], arrival=100.0) is None


@pytest.mark.parametrize("degrees", [0, 30, 45, 90])
def test_walking_time_does_not_depend_on_the_direction(degrees):
    # NIST TN 1822 Verif.2.1 asks for the corridor test at two rotations; a lattice model can fail it (a
    # floor-field walk took 40.0 s at 0 degrees and 45.0 s at 45). A 40 m corridor at 1 m/s takes 40 s at any angle.
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    graph = TGraph.ByVerticesEdges([{"id": i, "x": 4.0 * i * c, "y": 4.0 * i * s, "z": 0.0} for i in range(11)],
                                   [{"src": i, "dst": i + 1} for i in range(10)], silent=True)
    agent = walker(graph, [0, 0, 0], [40 * c, 40 * s, 0], arrival=1000.0, speed=1.0)
    assert agent["legs"][0]["arrive"] - agent["legs"][0]["leave"] == pytest.approx(40.0)


def test_a_departure_leaves_at_its_start_time():
    # An alarm at 100 s: the agent sets off then, from where it is, and walks 10 m at 1.2 m/s.
    events = [Agent.EventByLocation([0, 0, 0], 100.0), Agent.EventByLocation([10, 0, 0], 100.0, arriveBy=False)]
    leg = Agent.ByGraph(line_graph(), Agent.ScheduleByEvents(events), speed=1.2, silent=True)["legs"][0]
    assert leg["leave"] == pytest.approx(100.0)
    assert leg["arrive"] == pytest.approx(100.0 + 10.0 / 1.2)
    assert leg["late"] == 0.0


def test_only_a_departure_may_start_with_the_event_before_it():
    here, there = [0, 0, 0], [10, 0, 0]
    leave = Agent.EventByLocation(there, 50.0, arriveBy=False)
    assert Agent.ScheduleByEvents([leave, Agent.EventByLocation(here, 50.0)]) is not None  # sorted: here first, then leave
    assert Agent.ScheduleByEvents([Agent.EventByLocation(here, 50.0), Agent.EventByLocation(there, 50.0)], silent=True) is None
    assert Agent.ScheduleByEvents([Agent.EventByLocation(here, 50.0, arriveBy=False), leave], silent=True) is None


def test_a_departure_waits_until_the_agent_is_free():
    # 50 m to walk at 1 m/s with 30 s allowed: the agent arrives at 50 s, 20 s late. The alarm goes at 40 s while it
    # is still walking: it sets off for the exit when it arrives, 10 s after the alarm, and that delay is its lateness.
    graph = TGraph.ByVerticesEdges([{"id": i, "x": x, "y": 0.0, "z": 0.0} for i, x in enumerate([0.0, 50.0, 60.0])],
                                   [{"src": 0, "dst": 1}, {"src": 1, "dst": 2}], silent=True)
    events = [Agent.EventByLocation([0, 0, 0], 0.0), Agent.EventByLocation([50, 0, 0], 30.0),
              Agent.EventByLocation([60, 0, 0], 40.0, arriveBy=False)]
    walk, run = Agent.ByGraph(graph, Agent.ScheduleByEvents(events), speed=1.0, silent=True)["legs"]
    assert walk["arrive"] == pytest.approx(50.0) and walk["late"] == pytest.approx(20.0)
    assert run["leave"] == pytest.approx(50.0) and run["late"] == pytest.approx(10.0)
    assert run["arrive"] == pytest.approx(60.0)


def test_departure_events_survive_json_and_old_events_still_arrive_by():
    event = Agent.EventByLocation([10, 0, 0], 100.0, arriveBy=False)
    assert json.loads(json.dumps(event))["arriveBy"] is False
    old = {"location": [10.0, 0.0, 0.0], "startTime": 100.0}  # an event written before arriveBy existed
    leg = Agent.ByGraph(line_graph(), [Agent.EventByLocation([0, 0, 0], 0.0), old], speed=1.0, silent=True)["legs"][0]
    assert leg["arrive"] == pytest.approx(100.0)
