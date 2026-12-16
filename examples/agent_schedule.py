"""
Agents following schedules in a small office (Agent.py), after Jabi, Xue, Woolley and Kaouri (2025).

A corridor of 24 m with three offices, a meeting room and a kitchen off it, each joined by a door.
Three people follow their morning schedules; we print where they are, who arrives late, and how
long each pair spends within 2 m of each other (the paper's measure of exposure). Then the kitchen's
door is closed (its vertex soft-deleted) and the schedules are recomputed.

Runs without PythonOCC: python examples/agent_schedule.py
"""
import itertools
import math

from topologicpy.Agent import Agent
from topologicpy.TGraph import TGraph


def office_graph():
    """Corridor vertices every 2 m along y = 0; each room's door at y = 1 and its centre at y = 4."""
    vertices, edges = [], []

    def add(name, x, y):
        vertices.append({"id": len(vertices), "name": name, "x": float(x), "y": float(y), "z": 0.0})
        return len(vertices) - 1

    corridor = [add(f"corridor {x} m", x, 0) for x in range(0, 25, 2)]
    edges += [{"src": a, "dst": b} for a, b in zip(corridor, corridor[1:])]
    rooms = {}
    for name, x in [("office A", 2), ("office B", 8), ("office C", 14), ("meeting", 18), ("kitchen", 24)]:
        door = add(f"{name} door", x, 1)
        centre = add(name, x, 4)
        edges += [{"src": corridor[x // 2], "dst": door}, {"src": door, "dst": centre}]
        rooms[name] = (x, 4.0, 0.0)
        rooms[f"{name} door"] = door
    return TGraph.ByVerticesEdges(vertices, edges, silent=True), rooms


def at(clock):
    """Seconds after 09:00 for a time written "HH:MM" or "HH:MM:SS"."""
    h, m, s = ([int(p) for p in clock.split(":")] + [0])[:3]
    return (h - 9) * 3600 + m * 60 + s


SCHEDULES = {
    "Amal": [("office A", "09:00"), ("meeting", "10:00"), ("kitchen", "11:00"), ("office A", "11:15")],
    "Badr": [("office B", "09:00"), ("meeting", "10:00"), ("office B", "10:45"), ("kitchen", "11:00")],
    # 14 m from the kitchen to the meeting room takes about 11.7 s at 1.2 m/s, but Dana allows 5 s.
    "Dana": [("office C", "09:00"), ("kitchen", "10:30"), ("meeting", "10:30:05"), ("office C", "11:30")],
}


def people(graph, rooms):
    out = []
    for name, plan in SCHEDULES.items():
        events = [Agent.EventByLocation(rooms[room], at(clock), activity=room) for room, clock in plan]
        out.append(Agent.ByGraph(graph, Agent.ScheduleByEvents(events), speed=1.2, name=name))
    return out


def report(agents, title):
    print(f"\n== {title}")
    for t in ("09:30", "09:59", "10:30", "11:05"):
        where = ", ".join(f"{a['name']} {Agent.Position(a, at(t), mantissa=1)[:2]}" for a in agents)
        print(f"  {t}: {where}")
    for a in agents:
        late = [round(s, 1) for s in Agent.Lateness(a) if s]
        if late:
            print(f"  {a['name']} arrives late by {late} s (the schedule leaves too little time to walk)")
    step, span = 5.0, (at("09:00"), at("11:45"))
    tracks = {a["name"]: Agent.Trajectory(a, *span, timeStep=step) for a in agents}
    for p, q in itertools.combinations(tracks, 2):
        close = sum(step for a, b in zip(tracks[p], tracks[q]) if math.dist(a[1:], b[1:]) <= 2.0)
        print(f"  {p} and {q} within 2 m for {close / 60:.0f} min")


if __name__ == "__main__":
    graph, rooms = office_graph()
    report(people(graph, rooms), "Open plan: every door open")
    graph.RemoveVertex(rooms["kitchen door"], silent=True)
    report(people(graph, rooms), "Kitchen door closed: nobody reaches the kitchen; everyone keeps the rest of their schedule")
