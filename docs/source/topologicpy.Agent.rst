topologicpy.Agent module
========================

Agents that move over a TGraph by a schedule of events, after Jabi, Xue, Woolley
and Kaouri (2025), doi:10.1080/00038628.2025.2603534. An event is a location
with a start time; an agent waits at the vertex nearest its event until it must
leave for the next one, T = A - L / S, then walks the shortest path at its speed.
Agents, events and legs are plain dictionaries (JSON-ready); only
``asTopologic=True`` needs PythonOCC. The notebook
``notebooks/Agent_Schedules.ipynb`` shows the module end to end.

.. automodule:: topologicpy.Agent
   :members:
   :undoc-members:
   :show-inheritance:
