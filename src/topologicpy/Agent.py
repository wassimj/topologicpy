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

An event made with `arriveBy=False` is a departure: the agent sets off for it
at its start time, from wherever it is, and arrives when its walk ends, as
people do when an alarm sounds. Such an event may start at the same time as
the event before it ("here at the alarm, leave at the alarm").

Agents, events and legs are plain dictionaries, so they can be stored,
copied and sent as JSON. Only `asTopologic=True` needs PythonOCC.
"""


import math


class Agent():

    @staticmethod
    def _number(value):
        """Returns the input as a finite float, or None if it is not a finite number (True and False are not numbers here)."""
        if isinstance(value, bool):
            return None
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) else None

    @staticmethod
    def _xyz(location):
        """Returns [x, y, z] from a coordinate list, a TGraph vertex record, a dictionary with x, y and z, or a Topologic Vertex."""
        if isinstance(location, dict):
            d = location.get("dictionary", location)
            location = [d.get("x"), d.get("y"), d.get("z", 0.0)] if "x" in d and "y" in d else None
        elif not isinstance(location, (list, tuple)):
            try:
                from topologicpy.Topology import Topology
                from topologicpy.Vertex import Vertex
                location = Vertex.Coordinates(location) if Topology.IsInstance(location, "Vertex") else None
            except Exception:
                location = None
        if not location or len(location) < 2:
            return None
        xyz = [Agent._number(c) for c in (list(location) + [0.0])[:3]]
        return None if None in xyz else xyz

    @staticmethod
    def _along(points, cumulative, distance):
        """Returns the point at `distance` along the polyline `points`, clamped to its ends."""
        if distance <= 0 or len(points) == 1:
            return list(points[0])
        for i in range(1, len(points)):
            if cumulative[i] >= distance:
                span = cumulative[i] - cumulative[i - 1]
                u = 0.0 if span <= 0 else (distance - cumulative[i - 1]) / span
                a, b = points[i - 1], points[i]
                return [a[c] + u * (b[c] - a[c]) for c in range(3)]
        return list(points[-1])

    @staticmethod
    def EventByLocation(location, startTime: float, endTime: float = None, activity: str = None, dictionary: dict = None, arriveBy: bool = True, silent: bool = False):
        """
        Creates an event: a location with a start time.

        Parameters
        ----------
        location : list or dict or topologic_core.Vertex
            The event's location: [x, y, z], a TGraph vertex record, a dictionary with the keys x, y and z, or a Topologic Vertex.
        startTime : float
            The time (in seconds) at which the event starts. The agent should be there by then (see arriveBy).
        endTime : float , optional
            The time (in seconds) at which the event ends. It is kept for reference: an agent stays until it must leave for its next event. Default is None.
        activity : str , optional
            The event's activity, for example "meeting". Default is None.
        dictionary : dict , optional
            Further attributes of the event. Default is None.
        arriveBy : bool , optional
            If set to True, the agent arrives by the start time (it leaves at T = A - L / S). If set to False, the event is a
            departure: the agent sets off for it at the start time and arrives when its walk ends, as on an alarm. Default is True.
        silent : bool , optional
            If set to True, error and warning messages are suppressed. Default is False.

        Returns
        -------
        dict
            The event, or None if the input is not valid.
        """
        xyz = Agent._xyz(location)
        start = Agent._number(startTime)
        end = None if endTime is None else Agent._number(endTime)
        error = ("The input location is not valid" if xyz is None
                 else "The input startTime is not a finite number" if start is None
                 else "The input endTime is not a finite number at or after the startTime" if endTime is not None and (end is None or end < start)
                 else None)
        if error:
            if not silent:
                print(f"Agent.EventByLocation - Error: {error}. Returning None.")
            return None
        return {"location": xyz, "startTime": start, "endTime": end, "activity": activity, "arriveBy": bool(arriveBy), "dictionary": dict(dictionary or {})}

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
            The events sorted by start time, or None if two events start at the same time (a departure may start at the same time as the event before it) or an event ends after the next one starts.
        """
        if not isinstance(events, list) or not events or not all(isinstance(e, dict) and "startTime" in e and "location" in e for e in events):
            if not silent:
                print("Agent.ScheduleByEvents - Error: The input events are not a non-empty list of events. Returning None.")
            return None
        # A departure sorts after an event at the same time: "here at the alarm, leave at the alarm".
        ordered = sorted(events, key=lambda e: (e["startTime"], not e.get("arriveBy", True)))
        for a, b in zip(ordered, ordered[1:]):
            same = b["startTime"] == a["startTime"] and a.get("arriveBy", True) and not b.get("arriveBy", True)
            error = (f"Two events start at the same time ({a['startTime']} s)" if b["startTime"] <= a["startTime"] and not same
                     else f"An event ends at {a['endTime']} s, after the next one starts at {b['startTime']} s" if a.get("endTime") is not None and a["endTime"] > b["startTime"]
                     else None)
            if error:
                if not silent:
                    print(f"Agent.ScheduleByEvents - Error: {error}. Returning None.")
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
            The time to leave, or None if an input is not a finite number or the speed is not greater than zero.
        """
        a, l, s = (Agent._number(x) for x in (arrivalTime, length, speed))
        if a is None or l is None or s is None or s <= 0:
            return None
        return a - l / s

    @staticmethod
    def ByGraph(graph, schedule: list, speed: float = 1.5, name: str = "Agent", dictionary: dict = None, edgeKey: str = "Length", silent: bool = False):
        """
        Creates an agent that follows the input schedule over the input graph.

        Each event is placed at the graph's active vertex nearest its location (of two equally near
        vertices, the one with the lower index, as Graph.NearestVertex in TopologicPy 0.9.86). For each pair of
        consecutive events the agent's leg is the shortest path between them (TGraph.ShortestPath),
        its time to leave T = A - L / S, and its arrival. A leg that cannot be walked in time
        leaves at the start of the event and arrives late (its "late" is the delay in seconds);
        a leg with no path leaves the agent where it is ("reachable" is False). A leg to a departure
        event (arriveBy False) leaves at the event's start time, or as soon after it as the agent is free
        (its "late" is that delay), and arrives when its walk ends.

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

        def fail(error):
            if not silent:
                print(f"Agent.ByGraph - Error: {error}. Returning None.")
            return None

        if not isinstance(graph, TGraph):
            return fail("The input graph is not a TGraph")
        events = Agent.ScheduleByEvents(schedule, silent=True)
        if events is None:
            return fail("The input schedule is not valid (see Agent.ScheduleByEvents)")
        speed = Agent._number(speed)
        if speed is None or speed <= 0:
            return fail("The input speed must be a number greater than zero")
        coords = {v["index"]: xyz for v in TGraph.Vertices(graph) if (xyz := Agent._xyz(v)) is not None}
        if not coords:
            return fail("The input graph has no active vertices with coordinates")

        def nearest(p):
            return min(coords, key=lambda i: math.dist(coords[i], p))

        first = here = nearest(events[0]["location"])
        ready, legs = events[0]["startTime"], []
        for i in range(1, len(events)):
            target, arrival = nearest(events[i]["location"]), events[i]["startTime"]
            path = [here] if target == here else TGraph.ShortestPath(graph, here, target, edgeKey=edgeKey, returnCost=True, silent=True)
            if isinstance(path, tuple):
                path = path[0] or None
            missing = [k for k in (path or []) if k not in coords]
            if missing:
                return fail(f"The path to event {i} passes vertex {missing[0]}, which has no coordinates")
            points = [coords[k] for k in path] if path else [coords[here]]
            cumulative = [0.0]
            for a, b in zip(points, points[1:]):
                cumulative.append(cumulative[-1] + math.dist(a, b))
            length = cumulative[-1]
            leave = arrive = late = None
            if path:
                if events[i].get("arriveBy", True):
                    leave = max(Agent.TimeToLeave(arrival, length, speed), events[i - 1]["startTime"], ready)
                    late = max(0.0, leave + length / speed - arrival)
                else:
                    leave = max(arrival, events[i - 1]["startTime"], ready)
                    late = leave - arrival
                arrive = leave + length / speed
                ready, here = arrive, target
            legs.append({"from": i - 1, "to": i, "reachable": bool(path), "vertices": path, "points": points,
                         "cumulative": cumulative, "length": length, "leave": leave, "arrive": arrive, "late": late})
        return {"name": name, "speed": speed, "events": events, "start": coords[first], "legs": legs,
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
        t = Agent._number(time)
        if not isinstance(agent, dict) or "legs" not in agent or "start" not in agent or t is None:
            if not silent:
                print("Agent.Position - Error: The input agent or time is not valid. Returning None.")
            return None
        p = agent["start"]
        for leg in agent["legs"]:
            # A leg with no path leaves the agent where it is; it goes on with its later events from there.
            if not leg["reachable"] or t >= leg["arrive"]:
                p = leg["points"][-1]
                continue
            if t >= leg["leave"]:
                p = Agent._along(leg["points"], leg["cumulative"], (t - leg["leave"]) * agent["speed"])
            else:
                p = leg["points"][0]
            break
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
            The last time in seconds. It must not be before the first time. Default is None, the agent's last arrival (or its last event's start).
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
        valid = isinstance(agent, dict) and all(k in agent for k in ("events", "legs", "start"))
        step = Agent._number(timeStep)
        t0 = t1 = None
        if valid:
            t0 = agent["events"][0]["startTime"] if startTime is None else Agent._number(startTime)
            ends = [leg["arrive"] for leg in agent["legs"] if leg["arrive"] is not None] + [agent["events"][-1]["startTime"]]
            t1 = max(ends) if endTime is None else Agent._number(endTime)
        if not valid or step is None or step <= 0 or t0 is None or t1 is None or t1 < t0:
            if not silent:
                print("Agent.Trajectory - Error: The input agent, times or timeStep are not valid. Returning None.")
            return None
        times = [t0 + k * step for k in range(int(math.floor((t1 - t0) / step + 1e-9)) + 1)]
        if times[-1] < t1 - 1e-9:
            times.append(t1)
        return [[round(t, mantissa)] + Agent.Position(agent, t, mantissa=mantissa, silent=silent) for t in times]

    @staticmethod
    def Lateness(agent: dict, silent: bool = False):
        """
        Returns how late the agent is for each of its events after the first, in seconds: how late it arrives, or for a departure
        (arriveBy False) how long after the start time it sets off. It is 0 when on time and None when the event cannot be reached.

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
