# Copyright (C) 2026
# Wassim Jabi <wassim.jabi@gmail.com>
# Libish Murugesan
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Lesser General Public License as published by the Free Software
# Foundation, either version 3.0 of the License, or (at your option) any later
# version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License for more
# details.
#
# You should have received a copy of the GNU Lesser General Public License along with
# this program. If not, see <https://www.gnu.org/licenses/>.

"""
Agents that move over a TGraph by a schedule of events.

The model is the one of Jabi, Xue, Woolley and Kaouri (2025), "3D topological
modeling and multi-agent movement simulation for viral infection risk
analysis", Architectural Science Review, doi:10.1080/00038628.2025.2603534,
written afresh for TGraph:

- an event is a location in the building with a start time (and optionally an
  end time and an activity);
- a schedule is an agent's events in order of start time;
- an agent waits at the graph vertex nearest its event until it must leave for
  the next one, then walks the shortest path at its speed:

    T = A - L / S        (time to leave: arrival A, path length L, speed S)
    V = the point at distance (t - T) S along the path      (position at t)

Two cases the equations leave open are made explicit here. An agent whose
path has length zero stays where it is. An agent that cannot reach the next
event in time (L / S longer than the gap) leaves at the start of its current
event and arrives late, never jumping along its path; the lateness is kept
on its leg. A soft-deleted (inactive) vertex of the TGraph, such as a closed
door, is never on a path.

Agents, events and legs are plain dictionaries, so they can be stored,
copied and sent as JSON. Only `asTopologic=True` needs PythonOCC.
"""

import math


class Agent():

    @staticmethod
    def _xyz(location, silent: bool = False):
        """Returns [x, y, z] from a coordinate list, a TGraph vertex record, a dictionary with x, y and z, or a Topologic Vertex."""
        if isinstance(location, (list, tuple)) and len(location) >= 2:
            try:
                return [float(location[0]), float(location[1]), float(location[2]) if len(location) > 2 else 0.0]
            except (TypeError, ValueError):
                return None
        if isinstance(location, dict):
            d = location.get("dictionary", location)
            if all(k in d for k in ("x", "y")):
                return [float(d["x"]), float(d["y"]), float(d.get("z", 0.0))]
            return None
        try:
            from topologicpy.Vertex import Vertex
            from topologicpy.Topology import Topology
            if Topology.IsInstance(location, "Vertex"):
                return [float(c) for c in Vertex.Coordinates(location)]
        except Exception:
            pass
        return None

    @staticmethod
    def _along(points, cumulative, distance):
        """Returns the point at `distance` along the polyline `points`, clamped to its ends."""
        if distance <= 0 or len(points) == 1:
            return list(points[0])
        if distance >= cumulative[-1]:
            return list(points[-1])
        for i in range(1, len(points)):
            if cumulative[i] >= distance:
                span = cumulative[i] - cumulative[i - 1]
                u = 0.0 if span <= 0 else (distance - cumulative[i - 1]) / span
                a, b = points[i - 1], points[i]
                return [a[c] + u * (b[c] - a[c]) for c in range(3)]
        return list(points[-1])

    @staticmethod
    def EventByLocation(location, startTime: float, endTime: float = None, activity: str = None, dictionary: dict = None, silent: bool = False):
        """
        Creates an event: a location with a start time.

        Parameters
        ----------
        location : list or dict or topologic_core.Vertex
            The event's location: [x, y, z], a TGraph vertex record, a dictionary with the keys x, y and z, or a Topologic Vertex.
        startTime : float
            The time (in seconds) at which the event starts. The agent should be there by then.
        endTime : float , optional
            The time (in seconds) at which the event ends. It is kept for reference: an agent stays until it must leave for its next event. Default is None.
        activity : str , optional
            The event's activity, for example "meeting". Default is None.
        dictionary : dict , optional
            Further attributes of the event. Default is None.
        silent : bool , optional
            If set to True, error and warning messages are suppressed. Default is False.

        Returns
        -------
        dict
            The event, or None if the input is not valid.
        """
        xyz = Agent._xyz(location, silent=silent)
        if xyz is None:
            if not silent:
                print("Agent.EventByLocation - Error: The input location is not valid. Returning None.")
            return None
        try:
            start = float(startTime)
        except (TypeError, ValueError):
            start = float("nan")
        if not math.isfinite(start):
            if not silent:
                print("Agent.EventByLocation - Error: The input startTime is not a finite number. Returning None.")
            return None
        if endTime is not None and not (float(endTime) >= start):
            if not silent:
                print("Agent.EventByLocation - Error: The input endTime is before the startTime. Returning None.")
            return None
        return {"location": xyz, "startTime": start, "endTime": None if endTime is None else float(endTime),
                "activity": activity, "dictionary": dict(dictionary or {})}

    @staticmethod
    def ScheduleByEvents(events: list, silent: bool = False):
        """
        Creates a schedule: the input events in order of start time.

        Parameters
        ----------
        events : list
            The input events (see Agent.EventByLocation).
        silent : bool , optional
            If set to True, error and warning messages are suppressed. Default is False.

        Returns
        -------
        list
            The events sorted by start time, or None if two events start at the same time or an event ends after the next one starts.
        """
        if not isinstance(events, list) or not events or not all(isinstance(e, dict) and "startTime" in e and "location" in e for e in events):
            if not silent:
                print("Agent.ScheduleByEvents - Error: The input events are not a non-empty list of events. Returning None.")
            return None
        ordered = sorted(events, key=lambda e: e["startTime"])
        for a, b in zip(ordered, ordered[1:]):
            if b["startTime"] <= a["startTime"]:
                if not silent:
                    print(f"Agent.ScheduleByEvents - Error: Two events start at the same time ({a['startTime']} s). Returning None.")
                return None
            if a.get("endTime") is not None and a["endTime"] > b["startTime"]:
                if not silent:
                    print(f"Agent.ScheduleByEvents - Error: An event ends at {a['endTime']} s, after the next one starts at {b['startTime']} s. Returning None.")
                return None
        return ordered

    @staticmethod
    def TimeToLeave(arrivalTime: float, length: float, speed: float):
        """
        Returns the time an agent must leave to arrive on time: T = A - L / S.

        Parameters
        ----------
        arrivalTime : float
            The time (in seconds) the agent must arrive, A.
        length : float
            The length of its path (in metres), L.
        speed : float
            Its walking speed (in metres per second), S. It must be greater than zero.

        Returns
        -------
        float
            The time to leave, or None if the speed is not greater than zero.
        """
        if not speed or speed <= 0:
            return None
        return float(arrivalTime) - float(length) / float(speed)

    @staticmethod
    def ByGraph(graph, schedule: list, speed: float = 1.5, name: str = "Agent", dictionary: dict = None, edgeKey: str = "Length", silent: bool = False):
        """
        Creates an agent that follows the input schedule over the input graph.

        Each event is placed at the graph's active vertex nearest its location (of two equally near
        vertices, the one with the lower index, as Graph.NearestVertex in TopologicPy 0.9.86). For each pair of
        consecutive events the agent's leg is the shortest path between them (TGraph.ShortestPath),
        its time to leave T = A - L / S, and its arrival. A leg that cannot be walked in time
        leaves at the start of the event and arrives late (its "late" is the delay in seconds);
        a leg with no path leaves the agent where it is ("reachable" is False).

        Parameters
        ----------
        graph : TGraph
            The navigation graph. Its vertices need x, y and z in their dictionaries.
        schedule : list
            The agent's events (see Agent.ScheduleByEvents).
        speed : float , optional
            The walking speed in metres per second. Default is 1.5, as in Jabi et al. (2025).
        name : str , optional
            The agent's name. Default is "Agent".
        dictionary : dict , optional
            Further attributes of the agent (for example infection status or mask). Default is None.
        edgeKey : str , optional
            The edge dictionary key holding the cost the shortest path minimises. Default is "Length", the geometric length.
        silent : bool , optional
            If set to True, error and warning messages are suppressed. Default is False.

        Returns
        -------
        dict
            The agent, or None if the input is not valid.
        """
        from topologicpy.TGraph import TGraph
        if not isinstance(graph, TGraph):
            if not silent:
                print("Agent.ByGraph - Error: The input graph is not a TGraph. Returning None.")
            return None
        events = Agent.ScheduleByEvents(schedule, silent=silent) if schedule else None
        if events is None:
            if not silent:
                print("Agent.ByGraph - Error: The input schedule is not valid. Returning None.")
            return None
        if not isinstance(speed, (int, float)) or not speed > 0:
            if not silent:
                print("Agent.ByGraph - Error: The input speed must be greater than zero. Returning None.")
            return None
        coords = {}
        for v in TGraph.Vertices(graph):
            xyz = Agent._xyz(v)
            if xyz is not None:
                coords[v["index"]] = xyz
        if not coords:
            if not silent:
                print("Agent.ByGraph - Error: The input graph has no active vertices with coordinates. Returning None.")
            return None

        def nearest(p):
            return min(coords, key=lambda i: math.dist(coords[i], p))

        legs, here = [], nearest(events[0]["location"])
        ready = events[0]["startTime"]
        for i in range(1, len(events)):
            target = nearest(events[i]["location"])
            arrival = events[i]["startTime"]
            if target == here:
                path = [here]
            else:
                result = TGraph.ShortestPath(graph, here, target, edgeKey=edgeKey, returnCost=True, silent=True)
                path = result[0] if isinstance(result, tuple) and result[0] else None
            leg = {"from": i - 1, "to": i, "reachable": path is not None}
            if path is None:
                points = [coords[here]]
            else:
                points = [coords[k] for k in path]
            cumulative = [0.0]
            for a, b in zip(points, points[1:]):
                cumulative.append(cumulative[-1] + math.dist(a, b))
            length = cumulative[-1]
            leave = Agent.TimeToLeave(arrival, length, speed)
            earliest = max(events[i - 1]["startTime"], ready)
            if path is None:
                leave, arrive, late = None, None, None
            else:
                if leave < earliest:
                    leave = earliest
                arrive = leave + length / speed
                late = max(0.0, arrive - arrival)
                ready, here = arrive, target
            leg.update({"vertices": path, "points": points, "cumulative": cumulative, "length": length,
                        "leave": leave, "arrive": arrive, "late": late})
            legs.append(leg)
        start = coords[nearest(events[0]["location"])]
        return {"name": name, "speed": float(speed), "events": events, "start": start, "legs": legs,
                "dictionary": dict(dictionary or {})}

    @staticmethod
    def Position(agent: dict, time: float, asTopologic: bool = False, mantissa: int = 6, silent: bool = False):
        """
        Returns the agent's position at the input time.

        Before its first leg the agent is at its first event; while it waits it is at the start of
        its next leg; while it walks it is at distance (t - T) S along the leg's path; after its
        last leg it is at its last event.

        Parameters
        ----------
        agent : dict
            The input agent (see Agent.ByGraph).
        time : float
            The time in seconds.
        asTopologic : bool , optional
            If set to True, a Topologic Vertex is returned (this needs PythonOCC). Default is False.
        mantissa : int , optional
            The number of decimal places to round the coordinates to. Default is 6.
        silent : bool , optional
            If set to True, error and warning messages are suppressed. Default is False.

        Returns
        -------
        list or topologic_core.Vertex
            [x, y, z], or a Topologic Vertex, or None if the input is not valid.
        """
        if not isinstance(agent, dict) or "legs" not in agent or "start" not in agent:
            if not silent:
                print("Agent.Position - Error: The input agent is not valid. Returning None.")
            return None
        p = list(agent["start"])
        for leg in agent["legs"]:
            if not leg["reachable"]:
                # No path: the agent stays where it is and goes on with its later events from there.
                p = list(leg["points"][0])
                continue
            if time < leg["leave"]:
                p = list(leg["points"][0])
                break
            if time < leg["arrive"]:
                p = Agent._along(leg["points"], leg["cumulative"], (time - leg["leave"]) * agent["speed"])
                break
            p = list(leg["points"][-1])
        p = [round(c, mantissa) for c in p]
        if asTopologic:
            from topologicpy.Vertex import Vertex
            return Vertex.ByCoordinates(*p)
        return p

    @staticmethod
    def Positions(agents: list, time: float, asTopologic: bool = False, mantissa: int = 6, silent: bool = False):
        """
        Returns the positions of the input agents at the input time, one for each agent, in the same order.

        Parameters
        ----------
        agents : list
            The input agents.
        time : float
            The time in seconds.
        asTopologic : bool , optional
            If set to True, Topologic Vertices are returned (this needs PythonOCC). Default is False.
        mantissa : int , optional
            The number of decimal places to round the coordinates to. Default is 6.
        silent : bool , optional
            If set to True, error and warning messages are suppressed. Default is False.

        Returns
        -------
        list
            The positions; None in place of an agent that is not valid.
        """
        return [Agent.Position(a, time, asTopologic=asTopologic, mantissa=mantissa, silent=silent) for a in (agents or [])]

    @staticmethod
    def Trajectory(agent: dict, startTime: float = None, endTime: float = None, timeStep: float = 1.0, mantissa: int = 6, silent: bool = False):
        """
        Returns the agent's positions over time.

        Parameters
        ----------
        agent : dict
            The input agent (see Agent.ByGraph).
        startTime : float , optional
            The first time in seconds. Default is None, the start of the agent's first event.
        endTime : float , optional
            The last time in seconds. Default is None, the agent's last arrival (or its last event's start).
        timeStep : float , optional
            The time between positions in seconds. It must be greater than zero. Default is 1.0.
        mantissa : int , optional
            The number of decimal places to round to. Default is 6.
        silent : bool , optional
            If set to True, error and warning messages are suppressed. Default is False.

        Returns
        -------
        list
            A list of [t, x, y, z], or None if the input is not valid.
        """
        if not isinstance(agent, dict) or "events" not in agent or not timeStep or timeStep <= 0:
            if not silent:
                print("Agent.Trajectory - Error: The input agent or timeStep is not valid. Returning None.")
            return None
        t0 = agent["events"][0]["startTime"] if startTime is None else float(startTime)
        if endTime is None:
            ends = [leg["arrive"] for leg in agent["legs"] if leg.get("arrive") is not None]
            t1 = max(ends + [agent["events"][-1]["startTime"]])
        else:
            t1 = float(endTime)
        n = int(math.floor((t1 - t0) / timeStep + 1e-9))
        times = [t0 + k * timeStep for k in range(n + 1)]
        if not times or times[-1] < t1 - 1e-9:
            times.append(t1)
        return [[round(t, mantissa)] + Agent.Position(agent, t, mantissa=mantissa, silent=silent) for t in times]

    @staticmethod
    def Lateness(agent: dict, silent: bool = False):
        """
        Returns how late the agent arrives at each of its events after the first (0 when on time, None when unreachable).

        Parameters
        ----------
        agent : dict
            The input agent (see Agent.ByGraph).
        silent : bool , optional
            If set to True, error and warning messages are suppressed. Default is False.

        Returns
        -------
        list
            The lateness of each leg in seconds, or None if the input is not valid.
        """
        if not isinstance(agent, dict) or "legs" not in agent:
            if not silent:
                print("Agent.Lateness - Error: The input agent is not valid. Returning None.")
            return None
        return [leg["late"] for leg in agent["legs"]]
