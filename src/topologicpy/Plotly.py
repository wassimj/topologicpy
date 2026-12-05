# Copyright (C) 2026
# Wassim Jabi <wassim.jabi@gmail.com>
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

from __future__ import annotations

import os
import warnings

try:
    import plotly
    import plotly.graph_objects as go
    import plotly.offline as ofl
except Exception:
    warnings.warn("Plotly - Error: Could not import plotly. Please install plotly manually.")
    plotly = None
    go = None
    ofl = None

class Plotly:
    @staticmethod
    def _plotly_available(silent: bool = True):
        """Returns True if Plotly was imported successfully."""
        if plotly is not None and go is not None:
            return True
        if not silent:
            print("Plotly - Error: Plotly is not available. Please install plotly manually. Returning None.")
        return False

    @staticmethod
    def _color_to_hex(value, default="rgba(0,0,0,0)"):
        """Converts a TopologicPy colour input to a Plotly-compatible colour string."""
        try:
            from topologicpy.Color import Color
            return Color.AnyToHex(value)
        except Exception:
            return value if isinstance(value, str) and value else default

    @staticmethod
    def AddColorBar(figure, values=None, nTicks=5, xPosition=-0.15, width=15,
                    outlineWidth=0, title="", subTitle="", units="",
                    colorScale="viridis", mantissa: int = 6):
        """
        Adds a scalar colour bar to a Plotly figure without adding visible data.

        Parameters
        ----------
        figure : plotly.graph_objs._figure.Figure
            The input Plotly figure.
        values : list, optional
            Numeric values used to derive the colour-bar range. If omitted or
            empty, the method returns the input figure unchanged.
        nTicks : int, optional
            Number of tick labels to draw. Values below 2 are clamped to 2.
        xPosition : float, optional
            Horizontal colour-bar position in Plotly paper coordinates.
        width : int, optional
            Colour-bar thickness in pixels.
        outlineWidth : int, optional
            Colour-bar outline width in pixels.
        title, subTitle, units : str, optional
            Text displayed above the colour bar.
        colorScale : str, optional
            Plotly colour scale name or one of TopologicPy's colour-blind
            friendly aliases: protanopia, deuteranopia, tritanopia.
        mantissa : int, optional
            Number of decimal places used for tick labels.

        Returns
        -------
        plotly.graph_objects.Figure or None
            The updated figure, or None if the input is not a Plotly figure.
        """
        if not Plotly._plotly_available(silent=True):
            return None
        try:
            figure_class = go.Figure
        except Exception:
            return None
        if not isinstance(figure, figure_class):
            return None

        if values is None:
            return figure

        clean_values = []
        for value in values:
            try:
                clean_values.append(float(value))
            except Exception:
                pass
        if not clean_values:
            return figure

        nTicks = max(2, int(nTicks or 2))
        minValue = min(clean_values)
        maxValue = max(clean_values)
        if maxValue == minValue:
            tickvals = [round(minValue, mantissa)]
        else:
            step = (maxValue - minValue) / float(nTicks - 1)
            tickvals = [round(minValue + i * step, mantissa) for i in range(nTicks)]
            tickvals[-1] = round(maxValue, mantissa)
        ticktext = [str(x) for x in tickvals]

        title_parts = []
        if title:
            title_parts.append("<b>" + str(title) + "</b>")
        if subTitle:
            title_parts.append(str(subTitle))
        if units:
            title_parts.append("Units: " + str(units))
        colorbar_title = "<br>".join(title_parts)

        # Use a marker with transparent colour and no visible size. This is the
        # lightest reliable way to attach an independent colour bar to a figure.
        colorbar_trace = go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            showlegend=False,
            hoverinfo="skip",
            marker=dict(
                size=0,
                colorscale=Plotly.ColorScale(colorScale),
                cmin=minValue,
                cmax=maxValue,
                color=[minValue],
                opacity=0,
                colorbar=dict(
                    x=xPosition,
                    title=colorbar_title,
                    ticks="outside",
                    tickvals=tickvals,
                    ticktext=ticktext,
                    tickmode="array",
                    thickness=width,
                    outlinewidth=outlineWidth,
                ),
            ),
        )
        figure.add_trace(colorbar_trace)
        return figure
    
    @staticmethod
    def Colors():
        """
        Returns the list of named CSS colors that plotly can use.

        Returns
        -------
        list
            The list of named CSS colors.
        """
        return ["aliceblue","antiquewhite","aqua",
                "aquamarine","azure","beige",
                "bisque","black","blanchedalmond",
                "blue","blueviolet","brown",
                "burlywood","cadetblue",
                "chartreuse","chocolate",
                "coral","cornflowerblue","cornsilk",
                "crimson","cyan","darkblue",
                "darkcyan","darkgoldenrod","darkgray",
                "darkgrey","darkgreen","darkkhaki",
                "darkmagenta","darkolivegreen","darkorange",
                "darkorchid","darkred","darksalmon",
                "darkseagreen","darkslateblue","darkslategray",
                "darkslategrey","darkturquoise","darkviolet",
                "deeppink","deepskyblue","dimgray",
                "dimgrey","dodgerblue","firebrick",
                "floralwhite","forestgreen","fuchsia",
                "gainsboro","ghostwhite","gold",
                "goldenrod","gray","grey",
                "green","greenyellow","honeydew",
                "hotpink","indianred","indigo",
                "ivory","khaki","lavender",
                "lavenderblush","lawngreen","lemonchiffon",
                "lightblue","lightcoral","lightcyan",
                "lightgoldenrodyellow","lightgray","lightgrey",
                "lightgreen","lightpink","lightsalmon",
                "lightseagreen","lightskyblue","lightslategray",
                "lightslategrey","lightsteelblue","lightyellow",
                "lime","limegreen","linen",
                "magenta","maroon","mediumaquamarine",
                "mediumblue","mediumorchid","mediumpurple",
                "mediumseagreen","mediumslateblue","mediumspringgreen",
                "mediumturquoise","mediumvioletred","midnightblue",
                "mintcream","mistyrose","moccasin",
                "navajowhite","navy","oldlace",
                "olive","olivedrab","orange",
                "orangered","orchid","palegoldenrod",
                "palegreen","paleturquoise","palevioletred",
                "papayawhip","peachpuff","peru",
                "pink","plum","powderblue",
                "purple","red","rosybrown",
                "royalblue","rebeccapurple","saddlebrown",
                "salmon","sandybrown","seagreen",
                "seashell","sienna","silver",
                "skyblue","slateblue","slategray",
                "slategrey","snow","springgreen",
                "steelblue","tan","teal",
                "thistle","tomato","turquoise",
                "violet","wheat","white",
                "whitesmoke","yellow","yellowgreen"]

    @staticmethod
    def ColorScale(colorScale="viridis"):
        """Resolve a named or custom Plotly scale, including TopologicPy palettes.

        Retain the legacy colour-vision accessibility palettes. Resolve only
        syntax and syntax_r through Color.ColorScale; pass standard Plotly
        names and custom scales through unchanged.
        """
        name = colorScale.strip().lower() if isinstance(colorScale, str) else ""

        # Colors recommended by various sources for color-blind-friendly palettes
        protanopia_colors = [
            "#E69F00", # orange
            "#56B4E9", # sky blue
            "#009E73", # bluish green
            "#F0E442", # yellow
            "#0072B2", # blue
            "#D55E00", # vermillion
            "#CC79A7", # reddish purple
        ]

        deuteranopia_colors = [
            "#377EB8", # blue
            "#FF7F00", # orange
            "#4DAF4A", # green
            "#F781BF", # pink
            "#A65628", # brown
            "#984EA3", # purple
            "#999999", # grey
        ]

        tritanopia_colors = [
            "#E69F00", # orange
            "#56B4E9", # sky blue
            "#009E73", # bluish green
            "#F0E442", # yellow
            "#0072B2", # blue
            "#D55E00", # vermillion
            "#CC79A7", # reddish purple
        ]

        # Create colorscales for Plotly
        def create_colorscale(colors):
            colorscale = []
            num_colors = len(colors)
            for i, color in enumerate(colors):
                position = i / (num_colors - 1)
                colorscale.append((position, color))
            return colorscale
        
        if "prota" in name:
            return create_colorscale(protanopia_colors)
        elif "deutera" in name:
            return create_colorscale(deuteranopia_colors)
        elif "trita" in name:
            return create_colorscale(tritanopia_colors)
        elif name in ("syntax", "syntax_r"):
            from topologicpy.Color import Color
            return Color.ColorScale(name)
        return colorScale
    
    @staticmethod
    def DataByGraph(graph,
                    sagitta: float = 0,
                    absolute: bool = False,
                    sides: int = 8,
                    angle: float = 0,
                    directed: bool = False,
                    arrowSize: int = 0.1,
                    arrowSizeKey: str = None,
                    vertexColor: str = "black",
                    vertexColorKey: str = None,
                    vertexSize: float = 10,
                    vertexSizeKey: str = None,
                    vertexLabelKey: str = None,
                    vertexBorderColor: str = "black",
                    vertexBorderWidth: float = 0,
                    vertexBorderColorKey: str = None,
                    vertexBorderWidthKey: float = None,
                    vertexGroupKey: str = None,
                    vertexGroups: list = [],
                    vertexMinGroup = None,
                    vertexMaxGroup = None,
                    showVertices: bool = True,
                    showVertexLabel: bool = False,
                    vertexLabelFontSize: int = 5,
                    showVertexLegend: bool = False,
                    vertexLegendLabel="Graph Vertices",
                    vertexLegendRank=4, 
                    vertexLegendGroup=4,
                    edgeColor: str = "red",
                    edgeColorKey: str = None,
                    edgeWidth: float = 1,
                    edgeWidthKey: str = None,
                    edgeDash: bool = False,
                    edgeDashKey: str = None,
                    edgeLabelKey: str = None,
                    edgeGroupKey: str = None,
                    edgeGroups: list = [],
                    edgeMinGroup = None,
                    edgeMaxGroup = None,
                    showEdges: bool = True,
                    showEdgeLabel: bool = False,
                    showEdgeLegend: bool = False,
                    edgeLegendLabel="Graph Edges",
                    edgeLegendRank=5, 
                    edgeLegendGroup=5,
                    colorScale: str = "viridis",
                    mantissa: int = 6,
                    silent: bool = False):
        """
        Creates plotly vertex and edge data from the input graph.

        Parameters
        ----------
        graph : topologic_core.Graph
            The input graph.
        sagitta : float , optional
            The length of the sagitta. In mathematics, the sagitta is the line connecting the center of a chord to the apex (or highest point) of the arc subtended by that chord. Default is 0 which means a straight edge is drawn instead of an arc. Default is 0.
        absolute : bool , optional
            If set to True, the sagitta length is treated as an absolute value. Otherwise, it is treated as a ratio based on the length of the edge. Default is False.
            For example, if the length of the edge is 10, the sagitta is set to 0.5, and absolute is set to False, the sagitta length will be 5. Default is True.
        sides : int , optional
            The number of sides of the arc. Default is 8.
        directed : bool , optional
            If set to True, arrowheads are drawn to show direction. Default is False.
        arrowSize : int, optional
            The desired size of arrowheads for directed graphs. Default is 0.1.
        arrowSizeKey: str , optional
            The edge dictionary key under which to find the arrowhead size. Default is None.
        vertexColor : str , optional
            The desired color of the output vertices. This can be any plotly color string and may be specified as:
            - A hex string (e.g. '#ff0000')
            - An rgb/rgba string (e.g. 'rgb(255,0,0)')
            - An hsl/hsla string (e.g. 'hsl(0,100%,50%)')
            - An hsv/hsva string (e.g. 'hsv(0,100%,100%)')
            - A named CSS color.
            The default is "black".
        vertexColorKey : str , optional
            The dictionary key under which to find the vertex color. Default is None.
        vertexSize : float , optional
            The desired size of the vertices. Default is 6.
        vertexLabelKey : str , optional
            The dictionary key to use to display the vertex label. Default is None.
        vertexGroupKey : str , optional
            The dictionary key to use to display the vertex group. Default is None.
        vertexGroups : list , optional
            The list of vertex groups against which to index the color of the vertex. Default is [].
        vertexMinGroup : int or float , optional
            For numeric vertexGroups, vertexMinGroup is the desired minimum value for the scaling of colors. This should match the type of value associated with the vertexGroupKey. If set to None, it is set to the minimum value in vertexGroups. Default is None.
        vertexMaxGroup : int or float , optional
            For numeric vertexGroups, vertexMaxGroup is the desired maximum value for the scaling of colors. This should match the type of value associated with the vertexGroupKey. If set to None, it is set to the maximum value in vertexGroups. Default is None.
        showVertices : bool , optional
            If set to True the vertices will be drawn. Otherwise, they will not be drawn. Default is True.
        showVertexLabel : bool , optional
            If set to True, the vertex labels are shown permenantely on screen. Otherwise, they are not. Default is False.
        showVertexLegend : bool , optional
            If set to True the vertex legend will be drawn. Otherwise, it will not be drawn. Default is False.
        vertexLegendLabel : str , optional
            The legend label string used to identify vertices. Default is "Topology Vertices".
        vertexLegendRank : int , optional
            The legend rank order of the vertices of this topology. Default is 1.
        vertexLegendGroup : int , optional
            The number of the vertex legend group to which the vertices of this topology belong. Default is 1.
        edgeColor : str , optional
            The desired color of the output edges. This can be any plotly color string and may be specified as:
            - A hex string (e.g. '#ff0000')
            - An rgb/rgba string (e.g. 'rgb(255,0,0)')
            - An hsl/hsla string (e.g. 'hsl(0,100%,50%)')
            - An hsv/hsva string (e.g. 'hsv(0,100%,100%)')
            - A named CSS color.
            The default is "black".
        edgeColorKey : str , optional
            The dictionary key under which to find the edge color. Default is None.
        edgeWidth : float , optional
            The desired thickness of the output edges. Default is 1.
        edgeWidthKey : str , optional
            The dictionary key under which to find the edge width. Default is None.
        edgeLabelKey : str , optional
            The dictionary key to use to display the edge label. Default is None.
        edgeDash : bool , optional
            If set to True, the edges are drawn as dashed lines. Default is False.
        edgeDashKey : str , optional
            The key under which to find the boolean flag to draw edges as dashed lines. Default is None.
        edgeGroupKey : str , optional
            The dictionary key to use to display the edge group. Default is None.
        edgeGroups : list , optional
            The list of groups to use for indexing the color of edges. Default is None.
        showEdges : bool , optional
            If set to True the edges will be drawn. Otherwise, they will not be drawn. Default is True.
        showEdgeLabels : bool , optional
            If set to True, the edge labels are shown permenantely on screen. Otherwise, they are not. Default is False.
        showEdgeLegend : bool , optional
            If set to True the edge legend will be drawn. Otherwise, it will not be drawn. Default is False.
        colorScale : str , optional
            The desired type of plotly color scales to use (e.g. "Viridis", "Plasma"). Default is "Viridis". For a full list of names, see https://plotly.com/python/builtin-colorscales/.
        silent : bool , optional
            If set to True, error and warning messages are suppressed. Default is False.
        
        Returns
        -------
        list
            The vertex and edge data list.

        """
        if graph is None:
            return None
        from topologicpy.Vertex import Vertex
        from topologicpy.Edge import Edge
        from topologicpy.Wire import Wire
        from topologicpy.Cluster import Cluster
        from topologicpy.Dictionary import Dictionary
        from topologicpy.Topology import Topology
        from topologicpy.Graph import Graph
        from topologicpy.Color import Color
        import plotly.graph_objs as go

        if not Topology.IsInstance(graph, "Graph"):
            return None
        data = []
        
        if showEdges:
            e_dictionaries = []
            edges = Graph.Edges(graph)
            new_edges = []
            # if sagitta > 0:
            for edge in edges:
                d = Topology.Dictionary(edge)
                if sagitta > 0:
                    arc = Wire.ArcByEdge(edge, sagitta=sagitta, absolute=absolute, sides=sides, close=False, silent=silent)
                    if Topology.IsInstance(arc, "Wire"):
                        if not angle == 0:
                            direc = Edge.Direction(edge)
                            arc = Topology.Rotate(arc, origin=Topology.Centroid(edge), axis=direc, angle=angle)
                        arc_edges = Topology.Edges(arc)
                        for arc_edge in arc_edges:
                            arc_edge = Topology.SetDictionary(arc_edge, d, silent=True)
                            new_edges.append(arc_edge)
                            e_dictionaries.append(d)
                    else:
                        new_edges.append(edge)
                        e_dictionaries.append(d)

                else:
                    new_edges = edges
                    e_dictionaries.append(d)
            if len(new_edges) > 0:
                e_cluster = Cluster.ByTopologies(new_edges)
                geo = Topology.Geometry(e_cluster, mantissa=mantissa)
                vertices = geo['vertices']
                edges = geo['edges']
                data.extend(Plotly.edgeData(vertices, edges, dictionaries=e_dictionaries, color=edgeColor, colorKey=edgeColorKey, width=edgeWidth, widthKey=edgeWidthKey, dash=edgeDash, dashKey=edgeDashKey, directed=directed, arrowSize=arrowSize, arrowSizeKey=arrowSizeKey, labelKey=edgeLabelKey, showEdgeLabel=showEdgeLabel, groupKey=edgeGroupKey, minGroup=edgeMinGroup, maxGroup=edgeMaxGroup, groups=edgeGroups, legendLabel=edgeLegendLabel, legendGroup=edgeLegendGroup, legendRank=edgeLegendRank, showLegend=showEdgeLegend, colorScale=colorScale))        
        
        if showVertices:
            vertices = Graph.Vertices(graph)
            v_dictionaries = [Topology.Dictionary(v) for v in vertices]
            e_cluster = Cluster.ByTopologies(vertices)
            geo = Topology.Geometry(e_cluster, mantissa=mantissa)
            vertices = geo['vertices']
            if len(vertices) > 0:
                v_data = Plotly.vertexData(vertices,
                                   dictionaries=v_dictionaries,
                                   color=vertexColor,
                                   colorKey=vertexColorKey,
                                   size=vertexSize,
                                   sizeKey=vertexSizeKey,
                                   borderColor=vertexBorderColor,
                                   borderWidth=vertexBorderWidth,
                                   borderColorKey=vertexBorderColorKey,
                                   borderWidthKey=vertexBorderWidthKey,
                                   labelKey=vertexLabelKey,
                                   showVertexLabel=showVertexLabel,
                                   vertexLabelFontSize=vertexLabelFontSize,
                                   groupKey=vertexGroupKey,
                                   minGroup=vertexMinGroup,
                                   maxGroup=vertexMaxGroup,
                                   groups=vertexGroups,
                                   legendLabel=vertexLegendLabel,
                                   legendGroup=vertexLegendGroup,
                                   legendRank=vertexLegendRank,
                                   showLegend=showVertexLegend,
                                   colorScale=colorScale)
                data += v_data
        return data

    @staticmethod
    def DataByTGraph(
        graph,
        sagitta: float = 0,
        absolute: bool = False,
        sides: int = 16,
        angle: float = 0,
        directed: bool = None,
        showBidirectionalArrows: bool = True,
        arrowSize: float = 0.15,
        arrowSizeKey: str = None,
        vertexColor: str = "black",
        vertexColorKey: str = "color",
        vertexSize: float = 10,
        vertexSizeKey: str = "size",
        vertexShape: str = "circle",
        vertexShapeKey: str = None,
        vertexLabelKey: str = None,
        vertexBorderColor: str = "black",
        vertexBorderWidth: float = 0,
        vertexBorderColorKey: str = None,
        vertexBorderWidthKey: str = None,
        vertexGroupKey: str = None,
        vertexGroups: list = None,
        vertexMinGroup=None,
        vertexMaxGroup=None,
        showVertices: bool = True,
        showVertexLabel: bool = False,
        vertexLabelFontSize: int = 10,
        showVertexLegend: bool = False,
        vertexLegendLabel: str = "TGraph Vertices",
        vertexLegendRank: int = 4,
        vertexLegendGroup: int = 4,
        edgeColor: str = "red",
        edgeColorKey: str = "color",
        edgeWidth: float = 2,
        edgeWidthKey: str = "width",
        edgeDash: bool = False,
        edgeDashKey: str = None,
        edgeLabelKey: str = None,
        edgeGroupKey: str = None,
        edgeGroups: list = None,
        edgeMinGroup=None,
        edgeMaxGroup=None,
        showEdges: bool = True,
        showEdgeLabel: bool = False,
        edgeLabelFontSize: int = 10,
        showEdgeLegend: bool = False,
        edgeLegendLabel: str = "TGraph Edges",
        edgeLegendRank: int = 5,
        edgeLegendGroup: int = 5,
        colorScale: str = "viridis",
        selfLoopMode: str = "circle",
        selfLoopRadius: float = 0.25,
        selfLoopMajorRadius: float = None,
        selfLoopMinorRadius: float = None,
        selfLoopSides: int = 48,
        selfLoopNormal: list = None,
        selfLoopVertexSize: float = 0,
        splitVertexTracesByStyle: bool = False,
        mantissa: int = 6,
        tolerance: float = 0.0001,
        silent: bool = False,
        showVertexInfo=True, vertexInfoKey=None,
        showEdgeInfo=True, edgeInfoKey=None,
    ):
        """
        Creates Plotly traces from a ``topologicpy.TGraph``.

        The implementation is optimised for large graphs. Instead of creating
        one ``Scatter3d`` trace per edge, edges are bucketed by visual style and
        rendered in aggregated traces. Labels and cone arrowheads are emitted as
        separate traces only when requested. Self-loops are supported without
        conversion to topologic_core geometry.

        Parameters
        ----------
        graph : topologicpy.TGraph
            The input TGraph.
        sagitta : float, optional
            If non-zero, non-loop edges are drawn as quadratic arcs. If
            ``absolute`` is False, sagitta is interpreted as a ratio of chord
            length. If True, it is interpreted as model units.
        directed : bool or None, optional
            If None, each edge's directed flag is used. If True or False, the
            input value overrides edge-level directionality.
        splitVertexTracesByStyle : bool, optional
            If True, vertices are split by marker symbol and border style. This
            enables per-style borders but creates more traces.

        showVertexInfo, showEdgeInfo : bool, optional
            Enable hover text. Default is True.
        vertexInfoKey, edgeInfoKey : str or list, optional
            Select dictionary keys or "*" for all. None preserves existing
            graph hover behaviour.

        Returns
        -------
        list or None
            A list of Plotly graph objects, or None if the input is invalid.
        """
        import math
        import plotly.graph_objs as go
        try:
            from topologicpy.TGraph import TGraph
        except Exception:
            try:
                from TGraph import TGraph
            except Exception:
                TGraph = None

        if TGraph is None or not isinstance(graph, TGraph):
            if not silent:
                print("Plotly.DataByTGraph - Error: The input graph is not a valid TGraph. Returning None.")
            return None

        vertexGroups = list(vertexGroups) if vertexGroups is not None else []
        edgeGroups = list(edgeGroups) if edgeGroups is not None else []
        data = []

        # _005 semantic-key compatibility. These aliases are for visual lookup only;
        # RDF serialization remains the responsibility of Ontology/TGraph.
        _KEY_ALIASES = {
            "hasX": "x", "hasY": "y", "hasZ": "z",
            "hasLength": "length", "hasArea": "area", "hasVolume": "volume",
            "hasMantissa": "mantissa", "hasUnit": "unit", "hasWeight": "weight",
            "hasFeature": "feature", "hasFeatureVector": "feature_vector",
            "src": "srcId", "dst": "dstId",
            "IFC_global_id": "ifc_guid", "IFC_id": "ifc_step_id",
            "IFC_key": "ifc_step_key", "IFC_name": "ifc_name", "IFC_type": "ifc_type",
            "ifcGUID": "ifc_guid", "ifcClass": "ifc_class", "ifcName": "ifc_name",
            "ifcType": "ifc_type", "ifcStepId": "ifc_step_id", "ifcStepKey": "ifc_step_key",
            "ontologyClass": "ontology_class", "ontologyURI": "ontology_uri",
            "generatedBy": "generated_by", "generatedByMethod": "generated_by",
            "derivedFrom": "derived_from", "createdAt": "created_at", "modifiedAt": "modified_at",
        }
        _INTERNAL_KEYS = {
            "active", "directed", "color", "colour", "dictionary_mode", "dictionaryMode",
            "import_mode", "importMode", "ontology_predicate", "ontologyPredicate",
            "inverse_predicate", "inversePredicate", "ifc_relationship", "ifcRelationship",
            "relationship_predicate", "relationshipPredicate",
        }

        def _value(d, key, default=None):
            if key is None or not isinstance(d, dict):
                return default
            if key in d:
                return d.get(key, default)
            alias = _KEY_ALIASES.get(str(key))
            if alias is not None and alias in d:
                return d.get(alias, default)
            # Common snake/camel fallback for IFC/ontology keys.
            alt = str(key).replace("IFC_", "ifc_")
            if alt in d:
                return d.get(alt, default)
            return default

        def _format_hover_dict(d, fallback=""):
            if not isinstance(d, dict) or not d:
                return str(fallback)
            parts = []
            for k in sorted(d.keys(), key=lambda x: str(x)):
                if str(k) in _INTERNAL_KEYS:
                    continue
                try:
                    v = d[k]
                    if isinstance(v, dict):
                        v = "; ".join(f"{kk}: {vv}" for kk, vv in v.items())
                    elif isinstance(v, (list, tuple, set)):
                        v = ", ".join(str(x) for x in v)
                    parts.append(f"{k}: {v}")
                except Exception:
                    pass
            return "<br>".join(parts) if parts else str(fallback)

        def _number(value, default):
            try:
                if value is None:
                    return default
                return float(value)
            except Exception:
                return default

        def _bool(value, default=False):
            if value is None:
                return default
            if isinstance(value, bool):
                return value
            if isinstance(value, (int, float)):
                return bool(value)
            if isinstance(value, str):
                return value.strip().lower() in ("true", "1", "yes", "y", "t")
            return default

        def _label(d, key, default=""):
            if key is None or not isinstance(d, dict):
                return default
            value = _value(d, key, default)
            return "" if value is None else str(value)

        def _unit(vector, default=None):
            if default is None:
                default = [0.0, 0.0, 1.0]
            try:
                x, y, z = float(vector[0]), float(vector[1]), float(vector[2])
            except Exception:
                x, y, z = float(default[0]), float(default[1]), float(default[2])
            length = math.sqrt(x*x + y*y + z*z)
            if length <= 1e-12:
                return [float(default[0]), float(default[1]), float(default[2])]
            return [x/length, y/length, z/length]

        def _cross(a, b):
            return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]

        def _dot(a, b):
            return float(a[0]*b[0] + a[1]*b[1] + a[2]*b[2])

        def _frame_from_normal(normal=None):
            n = _unit(normal if normal is not None else [0, 0, 1], [0, 0, 1])
            ref = [1, 0, 0] if abs(_dot(n, [1, 0, 0])) <= 0.9 else [0, 1, 0]
            u = _unit(_cross(n, ref), [1, 0, 0])
            v = _unit(_cross(n, u), [0, 1, 0])
            return u, v, n

        def _distance(a, b):
            return math.sqrt((b[0]-a[0])**2 + (b[1]-a[1])**2 + (b[2]-a[2])**2)

        def _plotly_symbol(symbol):
            if symbol is None:
                return "circle"
            table = {
                "sphere": "circle", "dot": "circle", "box": "square",
                "triangle": "diamond", "triangle-up": "diamond",
                "triangle-down": "diamond", "star": "diamond",
            }
            s = str(symbol).lower().strip()
            return table.get(s, s)

        def _sample_line(a, b, n=2):
            n = max(2, int(n))
            return [[a[0]*(1-t)+b[0]*t, a[1]*(1-t)+b[1]*t, a[2]*(1-t)+b[2]*t]
                    for t in [i / float(n - 1) for i in range(n)]]

        def _dashed_xyz(points):
            x, y, z = [], [], []
            for i in range(len(points) - 1):
                if i % 2 == 0:
                    a, b = points[i], points[i + 1]
                    x.extend([a[0], b[0], None]); y.extend([a[1], b[1], None]); z.extend([a[2], b[2], None])
            return x, y, z

        def _solid_xyz(points):
            x, y, z = [], [], []
            for p in points:
                x.append(p[0]); y.append(p[1]); z.append(p[2])
            x.append(None); y.append(None); z.append(None)
            return x, y, z

        def _colour_from_group(value, groups, minGroup=None, maxGroup=None, default="black"):
            if value is None:
                return default
            palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                       "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
            try:
                import plotly.colors as pc
                numeric_value = float(value)
                numeric_groups = []
                for item in groups or []:
                    try:
                        numeric_groups.append(float(item))
                    except Exception:
                        pass
                mn = float(minGroup) if minGroup is not None else (min(numeric_groups) if numeric_groups else 0.0)
                mx = float(maxGroup) if maxGroup is not None else (max(numeric_groups) if numeric_groups else 1.0)
                t = 0.0 if abs(mx - mn) <= 1e-12 else (numeric_value - mn) / (mx - mn)
                return pc.sample_colorscale(Plotly.ColorScale(colorScale), [max(0.0, min(1.0, t))])[0]
            except Exception:
                pass
            if groups and value in groups:
                return palette[groups.index(value) % len(palette)]
            try:
                return palette[abs(hash(value)) % len(palette)]
            except Exception:
                return default

        vertex_records = TGraph.Vertices(graph, asTopologic=False, active=True) or []
        edge_records = TGraph.Edges(graph, asTopologic=False, active=True) or []

        coords_by_index = {}
        fallback_n = max(1, len(vertex_records))
        for i, record in enumerate(vertex_records):
            idx = record.get("index")
            coords = TGraph.Coordinates(graph, idx, default=None)
            if coords is None:
                a = 2.0 * math.pi * float(i) / float(fallback_n)
                coords = [math.cos(a), math.sin(a), 0.0]
            coords_by_index[idx] = [round(float(coords[0]), mantissa), round(float(coords[1]), mantissa), round(float(coords[2]), mantissa)]

        def _self_loop_points(anchor, edge_dict):
            d = edge_dict if isinstance(edge_dict, dict) else {}
            mode = str(d.get("self_loop_mode", d.get("mode", selfLoopMode))).lower()
            if mode in ("selfloop", "self_loop", "loop"):
                mode = str(d.get("shape", selfLoopMode)).lower()
            if mode not in ("circle", "ellipse"):
                mode = selfLoopMode
            radius = _number(d.get("self_loop_radius", d.get("radius", None)), selfLoopRadius)
            major = _number(d.get("self_loop_major_radius", d.get("major_radius", d.get("majorRadius", None))), selfLoopMajorRadius if selfLoopMajorRadius is not None else radius)
            minor = _number(d.get("self_loop_minor_radius", d.get("minor_radius", d.get("minorRadius", None))), selfLoopMinorRadius if selfLoopMinorRadius is not None else radius * 0.65)
            if mode == "circle":
                major = radius; minor = radius
            loop_sides = max(8, int(_number(d.get("self_loop_sides", d.get("sides", None)), selfLoopSides)))
            normal = d.get("self_loop_normal", d.get("normal", selfLoopNormal))
            u, v, _ = _frame_from_normal(normal)
            centre = [anchor[0] + major*u[0], anchor[1] + major*u[1], anchor[2] + major*u[2]]
            pts = []
            for k in range(loop_sides + 1):
                a = math.pi + 2.0 * math.pi * float(k) / float(loop_sides)
                ca, sa = math.cos(a), math.sin(a)
                pts.append([centre[0] + major*ca*u[0] + minor*sa*v[0],
                            centre[1] + major*ca*u[1] + minor*sa*v[1],
                            centre[2] + major*ca*u[2] + minor*sa*v[2]])
            return pts

        def _arc_points(a, b, edge_dict):
            d = edge_dict if isinstance(edge_dict, dict) else {}
            edge_sagitta = _number(d.get("sagitta", sagitta), 0.0)
            if abs(edge_sagitta) <= tolerance:
                return _sample_line(a, b, max(2, sides if edgeDash else 2))
            length = _distance(a, b)
            if length <= tolerance:
                return [a, b]
            actual_sagitta = edge_sagitta if absolute else edge_sagitta * length
            tangent = _unit([b[0]-a[0], b[1]-a[1], b[2]-a[2]], [1, 0, 0])
            normal = _unit(d.get("normal", d.get("arc_normal", [0, 0, 1])), [0, 0, 1])
            perp = _cross(normal, tangent)
            if math.sqrt(sum(x*x for x in perp)) <= tolerance:
                _, perp, _ = _frame_from_normal(normal)
            perp = _unit(perp, [0, 1, 0])
            mid = [(a[0]+b[0])*0.5 + actual_sagitta*perp[0],
                   (a[1]+b[1])*0.5 + actual_sagitta*perp[1],
                   (a[2]+b[2])*0.5 + actual_sagitta*perp[2]]
            arc_sides = max(4, int(sides))
            pts = []
            for k in range(arc_sides + 1):
                t = float(k) / float(arc_sides); omt = 1.0 - t
                pts.append([omt*omt*a[0] + 2*omt*t*mid[0] + t*t*b[0],
                            omt*omt*a[1] + 2*omt*t*mid[1] + t*t*b[1],
                            omt*omt*a[2] + 2*omt*t*mid[2] + t*t*b[2]])
            if abs(float(angle or 0)) > 1e-12:
                theta = math.radians(float(angle)); ca, sa = math.cos(theta), math.sin(theta)
                origin = [(a[0]+b[0])*0.5, (a[1]+b[1])*0.5, (a[2]+b[2])*0.5]
                axis = tangent
                rotated = []
                for p in pts:
                    x = [p[0]-origin[0], p[1]-origin[1], p[2]-origin[2]]
                    cr = _cross(axis, x); dt = _dot(axis, x)
                    r = [x[0]*ca + cr[0]*sa + axis[0]*dt*(1-ca),
                         x[1]*ca + cr[1]*sa + axis[1]*dt*(1-ca),
                         x[2]*ca + cr[2]*sa + axis[2]*dt*(1-ca)]
                    rotated.append([origin[0]+r[0], origin[1]+r[1], origin[2]+r[2]])
                pts = rotated
            return pts

        def _edge_points(record):
            src, dst = record.get("src"), record.get("dst")
            d = record.get("dictionary", {}) if isinstance(record, dict) else {}
            a, b = coords_by_index.get(src), coords_by_index.get(dst)
            if a is None or b is None:
                return []
            return _self_loop_points(a, d) if src == dst else _arc_points(a, b, d)

        def _direction(points, reverse=False):
            if len(points) < 2:
                return [1, 0, 0]
            a, b = (points[1], points[0]) if reverse else (points[-2], points[-1])
            return _unit([b[0]-a[0], b[1]-a[1], b[2]-a[2]], [1, 0, 0])

        if showEdges:
            edge_buckets = {}
            arrow_buckets = {}
            label_x, label_y, label_z, label_text, label_color = [], [], [], [], []
            for record in edge_records:
                d = record.get("dictionary", {}) if isinstance(record, dict) else {}
                points = _edge_points(record)
                if len(points) < 2:
                    continue
                this_color = _value(d, edgeColorKey, None)
                if this_color is None and edgeGroupKey is not None:
                    this_color = _colour_from_group(_value(d, edgeGroupKey, None), edgeGroups, edgeMinGroup, edgeMaxGroup, default=edgeColor)
                if this_color is None:
                    this_color = edgeColor
                this_width = _number(_value(d, edgeWidthKey, None), edgeWidth)
                this_dash = _bool(_value(d, edgeDashKey, None), edgeDash)
                key = (str(this_color), float(this_width), bool(this_dash))
                bucket = edge_buckets.setdefault(key, {"x": [], "y": [], "z": [], "text": []})
                if this_dash:
                    x, y, z = _dashed_xyz(points if len(points) > 2 else _sample_line(points[0], points[1], max(8, int(sides) * 2)))
                else:
                    x, y, z = _solid_xyz(_sample_line(points[0], points[1], 5) if showEdgeInfo and len(points)==2 else points)
                bucket["x"].extend(x); bucket["y"].extend(y); bucket["z"].extend(z)
                edge_label = _label(d, edgeLabelKey, "")
                edge_hover = (Plotly._InfoText(d, edgeInfoKey, f"Edge {record.get('index', '')}", valueGetter=_value)
                              if edgeInfoKey is not None else
                              (edge_label if edge_label else _format_hover_dict(d, fallback=f"edge {record.get('index', '')}"))) if showEdgeInfo else ""
                bucket["text"].extend([edge_hover] * len(x))
                if showEdgeLabel and edgeLabelKey is not None and edge_label:
                    mp = points[len(points)//2]
                    label_x.append(mp[0]); label_y.append(mp[1]); label_z.append(mp[2]); label_text.append(edge_label); label_color.append(this_color)
                edge_is_directed = bool(record.get("directed", getattr(graph, "_directed", False)))
                draw_directed = edge_is_directed if directed is None else bool(directed)
                draw_both = (not edge_is_directed) and bool(directed) and bool(showBidirectionalArrows)
                if draw_directed or draw_both:
                    this_arrow_size = _number(_value(d, arrowSizeKey, None), arrowSize)
                    akey = (str(this_color), float(this_arrow_size))
                    ab = arrow_buckets.setdefault(akey, {"x": [], "y": [], "z": [], "u": [], "v": [], "w": []})
                    end = points[-1]; vec = _direction(points, reverse=False)
                    ab["x"].append(end[0]); ab["y"].append(end[1]); ab["z"].append(end[2]); ab["u"].append(vec[0]); ab["v"].append(vec[1]); ab["w"].append(vec[2])
                    if draw_both:
                        start = points[0]; vec = _direction(points, reverse=True)
                        ab["x"].append(start[0]); ab["y"].append(start[1]); ab["z"].append(start[2]); ab["u"].append(vec[0]); ab["v"].append(vec[1]); ab["w"].append(vec[2])
            first = True
            for (this_color, this_width, _), bucket in edge_buckets.items():
                data.append(go.Scatter3d(x=bucket["x"], y=bucket["y"], z=bucket["z"], mode="lines",
                                         line=dict(color=this_color, width=this_width), name=edgeLegendLabel,
                                         legendgroup=str(edgeLegendGroup), legendrank=edgeLegendRank,
                                         showlegend=bool(showEdgeLegend and first), hoverinfo="text" if showEdgeInfo else "skip",
                                         hovertext=bucket["text"] if showEdgeInfo else None,
                                         hovertemplate="%{hovertext}<extra></extra>" if showEdgeInfo else None))
                first = False
            if showEdgeLabel and label_text:
                data.append(go.Scatter3d(x=label_x, y=label_y, z=label_z, mode="text", text=label_text,
                                         textfont=dict(size=edgeLabelFontSize), showlegend=False, hoverinfo="skip"))
            for (this_color, this_arrow_size), bucket in arrow_buckets.items():
                data.append(go.Cone(x=bucket["x"], y=bucket["y"], z=bucket["z"],
                                    u=bucket["u"], v=bucket["v"], w=bucket["w"],
                                    sizemode="absolute", sizeref=this_arrow_size, anchor="tip",
                                    showscale=False, colorscale=[[0, this_color], [1, this_color]],
                                    showlegend=False, hoverinfo="skip"))

        if showVertices and vertex_records:
            vertex_items = []
            for record in vertex_records:
                idx = record.get("index")
                d = record.get("dictionary", {}) if isinstance(record, dict) else {}
                c = coords_by_index.get(idx)
                if c is None:
                    continue
                this_color = _value(d, vertexColorKey, None)
                if this_color is None and vertexGroupKey is not None:
                    this_color = _colour_from_group(_value(d, vertexGroupKey, None), vertexGroups, vertexMinGroup, vertexMaxGroup, default=vertexColor)
                if this_color is None:
                    this_color = vertexColor
                vertex_items.append({
                    "x": c[0], "y": c[1], "z": c[2],
                    "label": _label(d, vertexLabelKey, str(idx) if vertexLabelKey is None else ""),
                    "hover": (Plotly._InfoText(d, vertexInfoKey, f"Vertex {idx}", valueGetter=_value) if vertexInfoKey is not None else _format_hover_dict(d, fallback=str(idx))) if showVertexInfo else "",
                    "color": this_color,
                    "size": _number(_value(d, vertexSizeKey, None), vertexSize),
                    "symbol": _plotly_symbol(_value(d, vertexShapeKey, vertexShape)),
                    "border_color": _value(d, vertexBorderColorKey, vertexBorderColor) if splitVertexTracesByStyle else vertexBorderColor,
                    "border_width": _number(_value(d, vertexBorderWidthKey, None), vertexBorderWidth) if splitVertexTracesByStyle else vertexBorderWidth,
                })
            if vertex_items and not splitVertexTracesByStyle:
                data.append(go.Scatter3d(
                    x=[i["x"] for i in vertex_items], y=[i["y"] for i in vertex_items], z=[i["z"] for i in vertex_items],
                    mode="markers+text" if showVertexLabel else "markers",
                    marker=dict(size=[i["size"] for i in vertex_items], color=[i["color"] for i in vertex_items],
                                symbol=[i["symbol"] for i in vertex_items], line=dict(color=vertexBorderColor, width=vertexBorderWidth)),
                    text=[i["label"] for i in vertex_items] if showVertexLabel else None,
                    textfont=dict(size=vertexLabelFontSize), hoverinfo="text" if showVertexInfo else "skip", hovertext=[i["hover"] for i in vertex_items] if showVertexInfo else None,
                    hovertemplate="%{hovertext}<extra></extra>" if showVertexInfo else None,
                    name=vertexLegendLabel, legendgroup=str(vertexLegendGroup), legendrank=vertexLegendRank,
                    showlegend=showVertexLegend))
            elif vertex_items:
                buckets = {}
                for item in vertex_items:
                    buckets.setdefault((item["symbol"], item["border_color"], float(item["border_width"])), []).append(item)
                first = True
                for (symbol, border_color, border_width), items in buckets.items():
                    data.append(go.Scatter3d(
                        x=[i["x"] for i in items], y=[i["y"] for i in items], z=[i["z"] for i in items],
                        mode="markers+text" if showVertexLabel else "markers",
                        marker=dict(size=[i["size"] for i in items], color=[i["color"] for i in items], symbol=symbol,
                                    line=dict(color=border_color, width=border_width)),
                        text=[i["label"] for i in items] if showVertexLabel else None,
                        textfont=dict(size=vertexLabelFontSize), hoverinfo="text" if showVertexInfo else "skip", hovertext=[i["hover"] for i in items] if showVertexInfo else None,
                        hovertemplate="%{hovertext}<extra></extra>" if showVertexInfo else None,
                        name=vertexLegendLabel, legendgroup=str(vertexLegendGroup), legendrank=vertexLegendRank,
                        showlegend=bool(showVertexLegend and first)))
                    first = False

        return data


    @staticmethod
    def DataByProofGraph(
        proofGraphData=None,
        result=None,
        triple=None,
        graph=None,
        layout: str = "tree",
        useExistingCoordinates: bool = True,
        showNodes: bool = True,
        showEdges: bool = True,
        showNodeLabel: bool = True,
        showEdgeLabel: bool = False,
        nodeLabelKey: str = "label",
        edgeLabelKey: str = "label",
        nodeTypeKey: str = "type",
        edgeTypeKey: str = "type",
        nodeSize: float = 12,
        ruleNodeSize: float = 15,
        factNodeSize: float = 12,
        literalNodeSize: float = 9,
        edgeWidth: float = 3,
        levelSpacing: float = 1.8,
        nodeSpacing: float = 1.35,
        radialRadiusStep: float = 1.5,
        forceIterations: int = 120,
        forceScale: float = 1.0,
        showLegend: bool = True,
        hover: bool = True,
        mantissa: int = 6,
        silent: bool = False,
    ):
        """
        Creates Plotly traces for a proof graph.

        This method is designed for the explainable reasoning workflow in
        ``topologicpy.Reasoner``. It accepts a proof-graph data dictionary,
        a proof ``TGraph``, or an inference ``result`` and ``triple`` from
        which proof-graph data can be requested.

        The expected dictionary format is intentionally permissive:

        ``{"nodes": [...], "edges": [...]}``

        where each node may contain ``id``, ``label``, ``type``/``kind``,
        ``depth``/``level``, ``x``, ``y``, and ``z``; and each edge may contain
        ``source``/``src``/``from``, ``target``/``dst``/``to``, ``label``, and
        ``type``/``role``. This loose contract allows the method to consume
        proof data from ``Reasoner``, ``KnowledgeGraph``, or user-authored
        dictionaries.

        Parameters
        ----------
        proofGraphData : dict or topologicpy.TGraph , optional
            The proof graph data or proof TGraph. Default is None.
        result : object , optional
            An inference result returned by Reasoner.Infer or
            TGraph.InferOntology. Used only when proofGraphData is None.
        triple : tuple or list , optional
            The inferred triple to explain. Used only when proofGraphData is
            None.
        graph : object , optional
            Optional source TGraph/RDF graph to pass to Reasoner when deriving
            proofGraphData. Default is None.
        layout : str , optional
            The layout to use. Options include "tree", "radial", and "force".
            Default is "tree".
        useExistingCoordinates : bool , optional
            If True, existing node coordinates in proofGraphData are used when
            available. Default is True.
        showNodes, showEdges : bool , optional
            Controls visibility of proof graph nodes and edges.
        showNodeLabel, showEdgeLabel : bool , optional
            Controls permanent text labels.
        nodeLabelKey, edgeLabelKey : str , optional
            Dictionary keys used for node and edge labels.
        nodeTypeKey, edgeTypeKey : str , optional
            Dictionary keys used for node and edge type classification.
        nodeSize, ruleNodeSize, factNodeSize, literalNodeSize : float , optional
            Marker sizes.
        edgeWidth : float , optional
            Line width for proof graph edges.
        levelSpacing, nodeSpacing, radialRadiusStep : float , optional
            Layout spacing controls.
        forceIterations : int , optional
            Number of iterations for the force-directed layout.
        forceScale : float , optional
            Scale factor for force-directed layout coordinates.
        showLegend : bool , optional
            If True, show node/edge legends.
        hover : bool , optional
            If True, attach dictionary metadata to hover text.
        mantissa : int , optional
            Number of decimal places to round coordinates.
        silent : bool , optional
            If True, suppress warnings.

        Returns
        -------
        list or None
            A list of Plotly traces, or None if proof graph data cannot be
            derived.
        """
        import math
        import plotly.graph_objs as go

        def _is_tgraph(obj):
            try:
                from topologicpy.TGraph import TGraph
                return isinstance(obj, TGraph)
            except Exception:
                try:
                    from TGraph import TGraph
                    return isinstance(obj, TGraph)
                except Exception:
                    return False

        def _call_reasoner_for_data():
            if proofGraphData is not None:
                return proofGraphData
            # Prefer the new Reasoner plotting-neutral proof data path.
            try:
                from topologicpy.Reasoner import Reasoner
            except Exception:
                try:
                    from Reasoner import Reasoner
                except Exception:
                    Reasoner = None
            if Reasoner is not None and hasattr(Reasoner, "ProofGraphData"):
                # Reasoner_005 uses resultOrGraph as the first argument. Older
                # drafts accepted result= as a loose keyword, but that keyword was
                # ignored by the plotting-neutral proof-data function and could
                # silently produce an empty/not-found proof graph.
                call_variants = []
                if result is not None:
                    call_variants.extend([
                        (result, dict(triple=triple, layout=layout)),
                        (result, dict(triple=triple)),
                    ])
                if graph is not None:
                    call_variants.extend([
                        (graph, dict(triple=triple, layout=layout)),
                        (graph, dict(triple=triple)),
                    ])
                call_variants.extend([
                    (None, dict(triple=triple, layout=layout)),
                    (None, dict(triple=triple)),
                ])
                for first_arg, kwargs in call_variants:
                    try:
                        if first_arg is None:
                            candidate = Reasoner.ProofGraphData(**kwargs)
                        else:
                            candidate = Reasoner.ProofGraphData(first_arg, **kwargs)
                        if isinstance(candidate, dict):
                            return candidate
                    except TypeError:
                        continue
                    except Exception:
                        continue
            # Some result containers may expose their own proof graph data.
            if result is not None:
                for attr in ["ProofGraphData", "proofGraphData", "proof_graph_data", "ProofData", "proofData"]:
                    obj = getattr(result, attr, None)
                    if callable(obj):
                        try:
                            return obj(triple=triple, layout=layout)
                        except TypeError:
                            try:
                                return obj(triple)
                            except Exception:
                                pass
                        except Exception:
                            pass
                    elif obj is not None:
                        return obj
            return None

        data = _call_reasoner_for_data()

        if data is None:
            if not silent:
                print("Plotly.DataByProofGraph - Error: Could not derive proof graph data. Returning None.")
            return None

        if _is_tgraph(data):
            return Plotly.DataByTGraph(
                data,
                directed=True,
                vertexColorKey="color",
                vertexSizeKey="size",
                vertexShapeKey="shape",
                vertexLabelKey=nodeLabelKey,
                showVertexLabel=showNodeLabel,
                edgeColorKey="color",
                edgeWidthKey="width",
                edgeLabelKey=edgeLabelKey,
                showEdgeLabel=showEdgeLabel,
                edgeWidth=edgeWidth,
                vertexSize=nodeSize,
                showVertexLegend=showLegend,
                showEdgeLegend=showLegend,
                silent=silent,
            )

        if not isinstance(data, dict):
            if not silent:
                print("Plotly.DataByProofGraph - Error: The proof graph data must be a dictionary or TGraph. Returning None.")
            return None

        raw_nodes = data.get("nodes", data.get("vertices", []))
        raw_edges = data.get("edges", data.get("links", data.get("relationships", [])))

        if not isinstance(raw_nodes, list):
            raw_nodes = []
        if not isinstance(raw_edges, list):
            raw_edges = []

        nodes = []
        node_index = {}

        def _as_dict_node(item, i):
            if isinstance(item, dict):
                d = dict(item)
            else:
                d = {"id": str(item), "label": str(item)}
            node_id = d.get("id", d.get("key", d.get("uri", d.get("name", i))))
            node_id = str(node_id)
            d["id"] = node_id
            d.setdefault("label", d.get(nodeLabelKey, node_id))
            ntype = d.get(nodeTypeKey, d.get("kind", d.get("category", d.get("role", "node"))))
            d[nodeTypeKey] = str(ntype if ntype is not None else "node")
            return d

        for i, item in enumerate(raw_nodes):
            d = _as_dict_node(item, i)
            if d["id"] in node_index:
                continue
            node_index[d["id"]] = len(nodes)
            nodes.append(d)

        def _edge_source(edge):
            if not isinstance(edge, dict):
                if isinstance(edge, (list, tuple)) and len(edge) >= 2:
                    return str(edge[0])
                return None
            return edge.get("source", edge.get("src", edge.get("srcId", edge.get("from", edge.get("subject", edge.get("s"))))))

        def _edge_target(edge):
            if not isinstance(edge, dict):
                if isinstance(edge, (list, tuple)) and len(edge) >= 2:
                    return str(edge[1])
                return None
            return edge.get("target", edge.get("dst", edge.get("dstId", edge.get("to", edge.get("object", edge.get("o"))))))

        edges = []
        for i, item in enumerate(raw_edges):
            if isinstance(item, dict):
                e = dict(item)
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                e = {"source": item[0], "target": item[1]}
                if len(item) >= 3:
                    e["label"] = item[2]
            else:
                continue
            s = _edge_source(e)
            t = _edge_target(e)
            if s is None or t is None:
                continue
            s = str(s)
            t = str(t)
            for node_id in [s, t]:
                if node_id not in node_index:
                    node_index[node_id] = len(nodes)
                    nodes.append({"id": node_id, "label": node_id, nodeTypeKey: "node"})
            e["source"] = s
            e["target"] = t
            e.setdefault("label", e.get(edgeLabelKey, e.get("role", e.get("predicate", ""))))
            e.setdefault(edgeTypeKey, e.get("kind", e.get("role", "edge")))
            edges.append(e)

        if not nodes:
            if not silent:
                print("Plotly.DataByProofGraph - Error: The proof graph contains no nodes. Returning None.")
            return None

        def _num(value, default=0.0):
            try:
                if value is None:
                    return float(default)
                return float(value)
            except Exception:
                return float(default)

        def _type(value):
            return str(value if value is not None else "node").strip().lower()

        def _display_label(d, key, fallback):
            value = d.get(key, d.get("label", fallback))
            if value is None:
                value = fallback
            return str(value)

        _INTERNAL_PROOF_KEYS = {
            "active", "directed", "color", "colour", "dictionary_mode", "dictionaryMode",
            "import_mode", "importMode", "ontology_predicate", "ontologyPredicate",
            "inverse_predicate", "inversePredicate", "ifc_relationship", "ifcRelationship",
            "relationship_predicate", "relationshipPredicate",
        }

        def _hover(d):
            if not hover:
                return ""
            parts = []
            for k in sorted(d.keys(), key=lambda x: str(x)):
                if str(k) in _INTERNAL_PROOF_KEYS:
                    continue
                try:
                    v = d[k]
                    if isinstance(v, (list, tuple, set)):
                        v = ", ".join(str(x) for x in v)
                    elif isinstance(v, dict):
                        v = "; ".join(f"{kk}: {vv}" for kk, vv in v.items())
                    parts.append(f"<b>{k}</b>: {v}")
                except Exception:
                    pass
            return "<br>".join(parts)

        node_palette = {
            "conclusion": "#D55E00",
            "target": "#D55E00",
            "inferred": "#0072B2",
            "inferred_fact": "#0072B2",
            "fact": "#0072B2",
            "asserted": "#009E73",
            "asserted_fact": "#009E73",
            "premise": "#56B4E9",
            "rule": "#CC79A7",
            "inference_rule": "#CC79A7",
            "class": "#E69F00",
            "ontology_class": "#E69F00",
            "property": "#999999",
            "predicate": "#999999",
            "literal": "#666666",
            "node": "#7f7f7f",
        }

        edge_palette = {
            "derived_by": "#CC79A7",
            "derived-by": "#CC79A7",
            "supports": "#0072B2",
            "premise": "#56B4E9",
            "uses": "#56B4E9",
            "subclass": "#E69F00",
            "subclassof": "#E69F00",
            "subproperty": "#999999",
            "edge": "#999999",
        }

        def _node_color(d):
            explicit = d.get("color", d.get("colour", None))
            if explicit:
                return str(explicit)
            t = _type(d.get(nodeTypeKey, d.get("kind", d.get("category", "node"))))
            if t in node_palette:
                return node_palette[t]
            if "rule" in t:
                return node_palette["rule"]
            if "assert" in t:
                return node_palette["asserted"]
            if "infer" in t or "fact" in t:
                return node_palette["inferred"]
            if "literal" in t:
                return node_palette["literal"]
            return node_palette["node"]

        def _edge_color(e):
            explicit = e.get("color", e.get("colour", None))
            if explicit:
                return str(explicit)
            t = _type(e.get(edgeTypeKey, e.get("kind", e.get("role", "edge"))))
            compact = t.replace("_", "").replace("-", "").replace(" ", "")
            if t in edge_palette:
                return edge_palette[t]
            if compact in edge_palette:
                return edge_palette[compact]
            if "premise" in compact or "support" in compact:
                return edge_palette["premise"]
            if "derive" in compact:
                return edge_palette["derived_by"]
            return edge_palette["edge"]

        def _node_symbol(d):
            explicit = d.get("symbol", d.get("shape", None))
            if explicit is not None:
                s = str(explicit).lower()
                if s in ["circle", "square", "diamond", "cross", "x", "circle-open", "square-open", "diamond-open"]:
                    return s
            t = _type(d.get(nodeTypeKey, d.get("kind", d.get("category", "node"))))
            if "rule" in t:
                return "diamond"
            if "literal" in t:
                return "square"
            if "class" in t:
                return "square"
            if "assert" in t:
                return "circle-open"
            return "circle"

        def _node_size(d):
            explicit = d.get("size", None)
            if explicit is not None:
                return max(1.0, _num(explicit, nodeSize))
            t = _type(d.get(nodeTypeKey, d.get("kind", d.get("category", "node"))))
            if "rule" in t:
                return ruleNodeSize
            if "literal" in t:
                return literalNodeSize
            if "fact" in t or "infer" in t or "assert" in t:
                return factNodeSize
            return nodeSize

        def _has_coordinates():
            if not useExistingCoordinates:
                return False
            for d in nodes:
                if not all(k in d for k in ["x", "y", "z"]):
                    return False
                try:
                    float(d["x"]); float(d["y"]); float(d["z"])
                except Exception:
                    return False
            return True

        coords = {}

        if _has_coordinates():
            for d in nodes:
                coords[d["id"]] = [round(_num(d.get("x")), mantissa), round(_num(d.get("y")), mantissa), round(_num(d.get("z")), mantissa)]
        else:
            layout_l = str(layout or "tree").strip().lower()

            # Establish levels. Prefer explicit depth/level; otherwise derive
            # them from directed edge incidence.
            levels = {}
            for d in nodes:
                val = d.get("level", d.get("depth", None))
                if val is not None:
                    try:
                        levels[d["id"]] = int(float(val))
                    except Exception:
                        pass

            if len(levels) < len(nodes):
                indeg = {d["id"]: 0 for d in nodes}
                out = {d["id"]: [] for d in nodes}
                for e in edges:
                    s, t = e["source"], e["target"]
                    out.setdefault(s, []).append(t)
                    indeg[t] = indeg.get(t, 0) + 1
                    indeg.setdefault(s, 0)
                roots = [node_id for node_id, deg in indeg.items() if deg == 0]
                if not roots:
                    roots = [nodes[0]["id"]]
                queue = [(r, 0) for r in roots]
                seen = set()
                while queue:
                    node_id, lev = queue.pop(0)
                    if node_id in seen:
                        continue
                    seen.add(node_id)
                    if node_id not in levels:
                        levels[node_id] = lev
                    for nb in out.get(node_id, []):
                        queue.append((nb, lev + 1))
                for d in nodes:
                    levels.setdefault(d["id"], 0)

            if "rad" in layout_l:
                by_level = {}
                for d in nodes:
                    by_level.setdefault(levels.get(d["id"], 0), []).append(d["id"])
                for lev, ids in by_level.items():
                    radius = max(0.1, (lev + 1) * radialRadiusStep)
                    count = max(1, len(ids))
                    for i, node_id in enumerate(ids):
                        angle = 2.0 * math.pi * float(i) / float(count)
                        coords[node_id] = [
                            round(radius * math.cos(angle), mantissa),
                            round(radius * math.sin(angle), mantissa),
                            round(-0.15 * lev, mantissa),
                        ]
            elif "force" in layout_l or "spring" in layout_l:
                n = len(nodes)
                index = {d["id"]: i for i, d in enumerate(nodes)}
                pos = {}
                for i, d in enumerate(nodes):
                    a = 2.0 * math.pi * float(i) / float(max(1, n))
                    pos[d["id"]] = [math.cos(a) * forceScale, math.sin(a) * forceScale, 0.0]
                edge_pairs = [(e["source"], e["target"]) for e in edges]
                k = math.sqrt(1.0 / float(max(1, n))) * forceScale
                iterations = max(1, int(forceIterations))
                for it in range(iterations):
                    disp = {d["id"]: [0.0, 0.0, 0.0] for d in nodes}
                    temperature = forceScale * (1.0 - float(it) / float(iterations + 1))
                    ids = [d["id"] for d in nodes]
                    for i in range(n):
                        vi = ids[i]
                        for j in range(i + 1, n):
                            vj = ids[j]
                            dx = pos[vi][0] - pos[vj][0]
                            dy = pos[vi][1] - pos[vj][1]
                            dist = max(1e-6, math.sqrt(dx * dx + dy * dy))
                            force = (k * k) / dist
                            ux, uy = dx / dist, dy / dist
                            disp[vi][0] += ux * force
                            disp[vi][1] += uy * force
                            disp[vj][0] -= ux * force
                            disp[vj][1] -= uy * force
                    for s, t in edge_pairs:
                        if s not in pos or t not in pos:
                            continue
                        dx = pos[s][0] - pos[t][0]
                        dy = pos[s][1] - pos[t][1]
                        dist = max(1e-6, math.sqrt(dx * dx + dy * dy))
                        force = (dist * dist) / max(k, 1e-6)
                        ux, uy = dx / dist, dy / dist
                        disp[s][0] -= ux * force
                        disp[s][1] -= uy * force
                        disp[t][0] += ux * force
                        disp[t][1] += uy * force
                    for node_id in pos:
                        dx, dy = disp[node_id][0], disp[node_id][1]
                        dist = max(1e-6, math.sqrt(dx * dx + dy * dy))
                        step = min(dist, temperature)
                        pos[node_id][0] += (dx / dist) * step
                        pos[node_id][1] += (dy / dist) * step
                for d in nodes:
                    lev = levels.get(d["id"], 0)
                    coords[d["id"]] = [round(pos[d["id"]][0], mantissa), round(pos[d["id"]][1], mantissa), round(-0.05 * lev, mantissa)]
            else:
                # Layered tree layout. Edges usually flow from premises to
                # conclusion; deeper levels are placed lower on the y-axis.
                by_level = {}
                for d in nodes:
                    by_level.setdefault(levels.get(d["id"], 0), []).append(d["id"])
                for lev in sorted(by_level.keys()):
                    ids = by_level[lev]
                    count = len(ids)
                    for i, node_id in enumerate(ids):
                        x = (float(i) - float(count - 1) * 0.5) * nodeSpacing
                        y = -float(lev) * levelSpacing
                        coords[node_id] = [round(x, mantissa), round(y, mantissa), 0.0]

        traces = []

        if showEdges and edges:
            edge_buckets = {}
            label_x, label_y, label_z, label_text = [], [], [], []
            for e in edges:
                s = e.get("source")
                t = e.get("target")
                if s not in coords or t not in coords:
                    continue
                c1 = coords[s]
                c2 = coords[t]
                this_color = _edge_color(e)
                this_width = _num(e.get("width", edgeWidth), edgeWidth)
                key = (this_color, this_width)
                bucket = edge_buckets.setdefault(key, {"x": [], "y": [], "z": [], "text": []})
                bucket["x"].extend([c1[0], c2[0], None])
                bucket["y"].extend([c1[1], c2[1], None])
                bucket["z"].extend([c1[2], c2[2], None])
                elabel = _display_label(e, edgeLabelKey, e.get("role", ""))
                bucket["text"].extend([elabel, elabel, None])
                if showEdgeLabel and elabel:
                    label_x.append((c1[0] + c2[0]) * 0.5)
                    label_y.append((c1[1] + c2[1]) * 0.5)
                    label_z.append((c1[2] + c2[2]) * 0.5)
                    label_text.append(elabel)

            first = True
            for (this_color, this_width), bucket in edge_buckets.items():
                traces.append(go.Scatter3d(
                    x=bucket["x"], y=bucket["y"], z=bucket["z"],
                    mode="lines",
                    line=dict(color=this_color, width=this_width),
                    hoverinfo="text" if hover else "skip",
                    hovertext=bucket["text"],
                    name="Proof dependencies",
                    legendgroup="proof_edges",
                    showlegend=bool(showLegend and first),
                ))
                first = False

            if showEdgeLabel and label_text:
                traces.append(go.Scatter3d(
                    x=label_x, y=label_y, z=label_z,
                    mode="text",
                    text=label_text,
                    textfont=dict(size=10),
                    hoverinfo="skip",
                    showlegend=False,
                ))

        if showNodes:
            buckets = {}
            for d in nodes:
                node_id = d["id"]
                if node_id not in coords:
                    continue
                ntype = _type(d.get(nodeTypeKey, d.get("kind", d.get("category", "node"))))
                color = _node_color(d)
                symbol = _node_symbol(d)
                buckets.setdefault((ntype, color, symbol), []).append(d)

            for (ntype, color, symbol), items in buckets.items():
                xs, ys, zs, labels, hovers, sizes = [], [], [], [], [], []
                for d in items:
                    c = coords[d["id"]]
                    xs.append(c[0]); ys.append(c[1]); zs.append(c[2])
                    labels.append(_display_label(d, nodeLabelKey, d["id"]))
                    hovers.append(_hover(d))
                    sizes.append(_node_size(d))
                traces.append(go.Scatter3d(
                    x=xs, y=ys, z=zs,
                    mode="markers+text" if showNodeLabel else "markers",
                    marker=dict(
                        size=sizes,
                        color=color,
                        symbol=symbol,
                        line=dict(color="rgba(0,0,0,0.35)", width=1),
                    ),
                    text=labels if showNodeLabel else None,
                    textposition="top center",
                    textfont=dict(size=10),
                    hoverinfo="text" if hover else "skip",
                    hovertext=hovers,
                    name=ntype.replace("_", " ").title(),
                    legendgroup="proof_nodes_" + ntype,
                    showlegend=showLegend,
                ))

        return traces

    @staticmethod
    def FigureByProofGraph(
        proofGraphData=None,
        result=None,
        triple=None,
        graph=None,
        layout: str = "tree",
        title: str = "Proof Graph",
        width: int = 950,
        height: int = 700,
        backgroundColor="rgba(0,0,0,0)",
        showNodeLabel: bool = True,
        showEdgeLabel: bool = False,
        showLegend: bool = True,
        xAxis: bool = False,
        yAxis: bool = False,
        zAxis: bool = False,
        marginLeft: int = 0,
        marginRight: int = 0,
        marginTop: int = 40,
        marginBottom: int = 0,
        silent: bool = False,
        **kwargs,
    ):
        """
        Creates a Plotly figure for a proof graph.

        Parameters
        ----------
        proofGraphData : dict or topologicpy.TGraph , optional
            The proof graph data or proof TGraph.
        result : object , optional
            An inference result returned by Reasoner.Infer or TGraph.InferOntology.
        triple : tuple or list , optional
            The inferred triple to explain.
        graph : object , optional
            Optional source graph passed to Reasoner when deriving proof data.
        layout : str , optional
            Layout type: "tree", "radial", or "force".
        title : str , optional
            Figure title.
        width, height : int , optional
            Figure size in pixels.
        backgroundColor : str or list , optional
            Figure background colour.
        showNodeLabel, showEdgeLabel, showLegend : bool , optional
            Display controls.
        xAxis, yAxis, zAxis : bool , optional
            Axis visibility controls.
        marginLeft, marginRight, marginTop, marginBottom : int , optional
            Figure margins.
        silent : bool , optional
            If True, suppress warnings.
        **kwargs : dict
            Additional arguments passed to Plotly.DataByProofGraph.

        Returns
        -------
        plotly.graph_objects.Figure or None
            The resulting figure.
        """
        try:
            from topologicpy.Color import Color
            background = Color.AnyToHex(backgroundColor)
        except Exception:
            background = backgroundColor

        data = Plotly.DataByProofGraph(
            proofGraphData=proofGraphData,
            result=result,
            triple=triple,
            graph=graph,
            layout=layout,
            showNodeLabel=showNodeLabel,
            showEdgeLabel=showEdgeLabel,
            showLegend=showLegend,
            silent=silent,
            **kwargs,
        )

        if data is None:
            return None

        # Prefer the established Plotly.py figure pathway so proof graph
        # visualisation behaves like the rest of TopologicPy's Plotly output.
        # Fall back to a direct go.Figure when Topologic geometry helpers are
        # unavailable, for example in a lightweight reasoning-only environment.
        try:
            figure = Plotly.FigureByData(
                data=data,
                width=width,
                height=height,
                xAxis=xAxis,
                yAxis=yAxis,
                zAxis=zAxis,
                axisSize=1,
                backgroundColor=background,
                marginLeft=marginLeft,
                marginRight=marginRight,
                marginTop=marginTop,
                marginBottom=marginBottom,
            )
        except Exception:
            figure = None

        if figure is None:
            figure = go.Figure(data=data)
            figure.update_layout(
                width=width,
                height=height,
                scene=dict(
                    xaxis=dict(visible=bool(xAxis)),
                    yaxis=dict(visible=bool(yAxis)),
                    zaxis=dict(visible=bool(zAxis)),
                    aspectmode="data",
                ),
                paper_bgcolor=background,
                plot_bgcolor=background,
                margin=dict(l=marginLeft, r=marginRight, t=marginTop, b=marginBottom),
            )

        figure.update_layout(title=title, showlegend=showLegend)
        figure.update_xaxes(showgrid=False, zeroline=False, visible=False)
        figure.update_yaxes(showgrid=False, zeroline=False, visible=False)
        return figure

    @staticmethod
    def ProofGraphHTML(
        proofGraphData=None,
        result=None,
        triple=None,
        graph=None,
        path: str = "proof_graph.html",
        layout: str = "tree",
        title: str = "Proof Graph",
        includePlotlyJS: str = "cdn",
        autoOpen: bool = False,
        silent: bool = False,
        **kwargs,
    ):
        """
        Exports a proof graph visualisation to an HTML file.

        Parameters
        ----------
        proofGraphData : dict or topologicpy.TGraph , optional
            The proof graph data or proof TGraph.
        result : object , optional
            An inference result returned by Reasoner.Infer or TGraph.InferOntology.
        triple : tuple or list , optional
            The inferred triple to explain.
        graph : object , optional
            Optional source graph passed to Reasoner when deriving proof data.
        path : str , optional
            The output HTML path. Default is "proof_graph.html".
        layout : str , optional
            Layout type: "tree", "radial", or "force".
        title : str , optional
            Figure title.
        includePlotlyJS : str or bool , optional
            Passed to plotly.io.write_html. Common values are "cdn", True, or
            False. Default is "cdn".
        autoOpen : bool , optional
            If True, open the HTML file after writing it.
        silent : bool , optional
            If True, suppress warnings.
        **kwargs : dict
            Additional arguments passed to Plotly.FigureByProofGraph.

        Returns
        -------
        str or None
            The output path if successful; otherwise None.
        """
        if not isinstance(path, str) or len(path.strip()) == 0:
            if not silent:
                print("Plotly.ProofGraphHTML - Error: The input path is invalid. Returning None.")
            return None

        figure = Plotly.FigureByProofGraph(
            proofGraphData=proofGraphData,
            result=result,
            triple=triple,
            graph=graph,
            layout=layout,
            title=title,
            silent=silent,
            **kwargs,
        )

        if figure is None:
            return None

        try:
            import plotly.io as pio
            pio.write_html(figure, file=path, include_plotlyjs=includePlotlyJS, auto_open=autoOpen, full_html=True)
            return path
        except Exception as exc:
            if not silent:
                print("Plotly.ProofGraphHTML - Error: Could not write the HTML file. Returning None.")
                print("Error:", exc)
            return None


    @staticmethod
    def _InfoText(dictionary, key=None, fallback="", labelKey=None, valueGetter=None):
        """Format escaped, entity-specific hover text; never mutate dictionaries.

        None uses labelKey or the entity identifier. A string selects one key,
        a sequence selects multiple keys, and '*' selects all available keys.
        Missing keys are omitted; zero, False and empty strings are retained.
        """
        from html import escape
        import json
        if isinstance(dictionary, dict):
            d = dictionary
        elif dictionary is not None:
            from topologicpy.Dictionary import Dictionary
            d = Dictionary.PythonDictionary(dictionary, silent=True) or {}
        else:
            d = {}
        if key is None:
            key = labelKey
        if key == "*":
            keys = sorted(d, key=str)
        elif isinstance(key, str):
            keys = [key]
        elif isinstance(key, (tuple, list)):
            keys = list(dict.fromkeys(k for k in key if isinstance(k, str)))
        else:
            keys = []
        parts = [escape(str(fallback))] if fallback else []
        for k in keys:
            v = valueGetter(d, k, None) if valueGetter is not None else d.get(k)
            if v is None:
                continue
            if isinstance(v, (dict, list, tuple)):
                v = json.dumps(v, ensure_ascii=False, default=str)
            parts.append(escape(str(k)) + ": " + escape(str(v)).replace("\n", "<br>"))
        return "<br>".join(parts)

    @staticmethod
    def _DisplayAttachments(topology, showApertures=False, showContents=False, silent=False):
        """Collect distinct direct contents on the root and all its subtopologies.

        Aperture classification is based on the native aperture tag, not on
        dictionary keys or geometric coincidence. No geometry is modified.
        """
        from topologicpy.Topology import Topology
        if not (showApertures or showContents):
            return []
        # The same native face can occur in multiple cells. Hash buckets are
        # only an accelerator; exact native identity resolves collisions.
        def add(buckets, item):
            try:
                shape = Topology.OCCTShape(item, silent=True)
                key = hash(shape) if shape is not None else None
            except Exception:
                key = None
            bucket = buckets.setdefault(key, [])
            if any(item is other or Topology.IsSame(item, other, silent=True) for other in bucket):
                return False
            bucket.append(item)
            return True
        hosts = [topology]
        for kind in ("cellcomplex", "cell", "shell", "face", "wire", "edge", "vertex", "cluster"):
            try:
                hosts.extend(Topology.SubTopologies(topology, kind, silent=True) or [])
            except Exception as exc:
                if not silent:
                    print(f"Plotly.DataByTopology - Warning: Could not enumerate {kind} hosts: {exc}")
        host_seen, attached_seen = {}, {}
        result = []
        for host in hosts:
            if not add(host_seen, host):
                continue
            try:
                children = Topology.Contents(host, silent=True) or []
            except Exception as exc:
                if not silent:
                    print(f"Plotly.DataByTopology - Warning: Could not read host contents: {exc}")
                continue
            if not children:
                continue
            for child in children:
                if not Topology.IsInstance(child, "Topology"):
                    continue
                # Use the public API, not an inferred semantic dictionary key.
                # A content topology may have an ordinary geometry type even
                # when it is tagged as an aperture.
                is_aperture = bool(Topology.IsInstance(child, "Aperture", silent=True))
                if not (showApertures if is_aperture else showContents):
                    continue
                if not add(attached_seen, child):
                    continue
                # Avoid redisplaying the root if an accidental cycle exists.
                if child is topology or Topology.IsSame(child, topology, silent=True):
                    continue
                result.append((child, is_aperture))
        return result

    @staticmethod
    def vertexData(vertices,
                   dictionaries=None,
                   color="black",
                   colorKey=None,
                   size=1.1,
                   sizeKey=None,
                   borderColor="black",
                   borderWidth=0,
                   borderColorKey=None,
                   borderWidthKey=None,
                   labelKey=None,
                   showVertexLabel=False,
                   vertexLabelFontSize=5,
                   groupKey=None,
                   minGroup=None,
                   maxGroup=None,
                   groups=None,
                   legendLabel="Topology Vertices",
                   legendGroup=1,
                   legendRank=1,
                   showLegend=True,
                   colorScale="Viridis", showInfo=True, infoKey=None):
        """
        Creates efficient Plotly Scatter3d traces for vertices.

        The method keeps the legacy API but avoids shared mutable defaults,
        handles missing dictionaries safely, and guards against group values not
        present in the supplied group list. When vertex borders are requested,
        an underlay marker trace is emitted before the main marker trace.
        """
        from topologicpy.Dictionary import Dictionary
        from topologicpy.Color import Color

        if not vertices:
            return []
        dictionaries = list(dictionaries) if dictionaries is not None else []
        groups = list(groups) if groups is not None else []

        def _value(d, key, default=None):
            if key is None or not d:
                return default
            try:
                return Dictionary.ValueAtKey(d, key=key, defaultValue=default)
            except TypeError:
                return Dictionary.ValueAtKey(d, key, default)
            except Exception:
                return default

        def _float(value, default):
            try:
                return float(value)
            except Exception:
                return default

        def _hex(value, default="black"):
            try:
                return Color.AnyToHex(value)
            except Exception:
                try:
                    return Color.AnyToHex(default)
                except Exception:
                    return default

        def _group_color(value, default):
            if value is None:
                return default
            try:
                numeric_value = float(value)
                numeric_groups = []
                for g in groups:
                    try:
                        numeric_groups.append(float(g))
                    except Exception:
                        pass
                mn = float(minGroup) if minGroup is not None else (min(numeric_groups) if numeric_groups else 0.0)
                mx = float(maxGroup) if maxGroup is not None else (max(numeric_groups) if numeric_groups else 1.0)
                numeric_value = max(mn, min(mx, numeric_value))
                return _hex(Color.ByValueInRange(numeric_value, minValue=mn, maxValue=mx, colorScale=colorScale), default)
            except Exception:
                pass
            if groups and value in groups:
                mn = 0 if minGroup is None else minGroup
                mx = max(len(groups) - 1, 1) if maxGroup is None else maxGroup
                return _hex(Color.ByValueInRange(groups.index(value), minValue=mn, maxValue=mx, colorScale=colorScale), default)
            return default

        x, y, z = [], [], []
        sizes, labels, colors, hovers = [], [], [], []
        border_colors, border_sizes = [], []
        default_color = _hex(color)
        default_border_color = _hex(borderColor)
        default_size = max(_float(size, 1.1), 0.1)
        default_border_width = max(_float(borderWidth, 0), 0)
        n = len(str(len(vertices)))

        for i, v in enumerate(vertices):
            try:
                x.append(v[0]); y.append(v[1]); z.append(v[2])
            except Exception:
                continue
            d = dictionaries[i] if i < len(dictionaries) else None
            if labelKey:
                label = str(_value(d, labelKey, ""))
            else:
                label = ""
            this_size = max(_float(_value(d, sizeKey, default_size), default_size), 0.1)
            this_color = _hex(_value(d, colorKey, default_color), default_color) if colorKey else default_color
            if groupKey is not None:
                this_color = _group_color(_value(d, groupKey, None), this_color)
            this_border_color = _hex(_value(d, borderColorKey, default_border_color), default_border_color) if borderColorKey else default_border_color
            this_border_width = max(_float(_value(d, borderWidthKey, default_border_width), default_border_width), 0)
            labels.append(label)
            hovers.append(Plotly._InfoText(d, infoKey, f"{legendLabel + ': ' if legendLabel in ('Apertures', 'Contents') else ''}Vertex {i+1}", labelKey) if showInfo else "")
            sizes.append(this_size)
            colors.append(this_color)
            border_colors.append(this_border_color)
            border_sizes.append(this_size + this_border_width * 2 if this_border_width > 0 else 0)

        if not x:
            return []

        mode = "markers+text" if showVertexLabel else "markers"
        traces = []
        if borderWidth > 0 or borderWidthKey:
            traces.append(go.Scatter3d(
                x=x, y=y, z=z,
                name=legendLabel,
                showlegend=False,
                marker=dict(color=border_colors, size=border_sizes, symbol="circle", opacity=1, line=dict(width=0), sizemode="diameter"),
                mode="markers",
                hoverinfo="skip",
                legendgroup=str(legendGroup),
                legendrank=legendRank,
            ))

        traces.append(go.Scatter3d(
            x=x, y=y, z=z,
            name=legendLabel,
            showlegend=showLegend,
            marker=dict(color=colors, size=sizes, symbol="circle", opacity=1, line=dict(width=0), sizemode="diameter"),
            mode=mode,
            customdata=labels,
            legendgroup=str(legendGroup),
            legendrank=legendRank,
            text=labels if showVertexLabel else None,
            textfont=dict(size=vertexLabelFontSize),
            hoverinfo="text" if showInfo else "skip",
            hovertext=hovers if showInfo else None,
            hovertemplate="%{hovertext}<extra></extra>" if showInfo else None,
        ))
        return traces

    @staticmethod
    def edgeData(vertices, edges, dictionaries=None, color="black", colorKey=None,
                 width=1, widthKey=None, dash=False, dashKey=None, directed=False,
                 arrowSize=0.1, arrowSizeKey=None, labelKey=None,
                 showEdgeLabel=False, groupKey=None, minGroup=None, maxGroup=None,
                 groups=None, legendLabel="Topology Edges", legendGroup=2,
                 legendRank=2, showLegend=True, colorScale="Viridis", showInfo=True, infoKey=None):
        """
        Creates efficient Plotly Scatter3d traces for topology or graph edges.

        Edges are grouped by visual style (colour, width, dash state, and arrow
        size) so large graphs are drawn with far fewer traces. This greatly
        improves browser-side rendering speed compared with one trace per edge.

        Parameters are intentionally compatible with the legacy implementation.
        """
        import math
        from topologicpy.Color import Color
        from topologicpy.Dictionary import Dictionary

        if vertices is None or edges is None:
            return []
        groups = list(groups) if groups is not None else []
        dictionaries = list(dictionaries) if dictionaries is not None else []

        def _value(d, key, default=None):
            if key is None or not d:
                return default
            try:
                return Dictionary.ValueAtKey(d, key=key, defaultValue=default)
            except TypeError:
                return Dictionary.ValueAtKey(d, key, default)
            except Exception:
                return default

        def _float(value, default):
            try:
                return float(value)
            except Exception:
                return default

        def _bool(value, default=False):
            if isinstance(value, bool):
                return value
            if isinstance(value, (int, float)):
                return bool(value)
            if isinstance(value, str):
                return value.strip().lower() in ("true", "1", "yes", "y", "t")
            return default

        def _hex(value, default="black"):
            try:
                return Color.AnyToHex(value)
            except Exception:
                try:
                    return Color.AnyToHex(default)
                except Exception:
                    return default

        def _group_color(value, default):
            if value is None:
                return default
            try:
                numeric_value = float(value)
                numeric_groups = []
                for item in groups:
                    try:
                        numeric_groups.append(float(item))
                    except Exception:
                        pass
                mn = float(minGroup) if minGroup is not None else (min(numeric_groups) if numeric_groups else 0.0)
                mx = float(maxGroup) if maxGroup is not None else (max(numeric_groups) if numeric_groups else 1.0)
                numeric_value = max(mn, min(mx, numeric_value))
                return _hex(Color.ByValueInRange(numeric_value, minValue=mn, maxValue=mx, colorScale=colorScale), default)
            except Exception:
                pass
            if groups and value in groups:
                mn = 0 if minGroup is None else minGroup
                mx = max(len(groups) - 1, 1) if maxGroup is None else maxGroup
                return _hex(Color.ByValueInRange(groups.index(value), minValue=mn, maxValue=mx, colorScale=colorScale), default)
            return default

        def _dash_xyz(points):
            x, y, z = [], [], []
            for a, b in zip(points[:-1], points[1:]):
                x.extend([a[0], b[0], None])
                y.extend([a[1], b[1], None])
                z.extend([a[2], b[2], None])
            return x, y, z

        def _unit(a, b):
            u = b[0] - a[0]
            v = b[1] - a[1]
            w = b[2] - a[2]
            length = math.sqrt(u*u + v*v + w*w)
            if length <= 1e-12:
                return None
            return (u / length, v / length, w / length)

        trace_buckets = {}
        arrow_buckets = {}
        label_x, label_y, label_z, label_text = [], [], [], []

        default_color = _hex(color)
        for index, edge in enumerate(edges):
            try:
                sv = vertices[edge[0]]
                ev = vertices[edge[1]]
            except Exception:
                continue

            d = dictionaries[index] if index < len(dictionaries) else None
            this_color = _hex(_value(d, colorKey, default_color), default_color) if colorKey else default_color
            if groupKey is not None:
                this_color = _group_color(_value(d, groupKey, None), this_color)
            this_width = _float(_value(d, widthKey, width), width) if widthKey else _float(width, 1.0)
            this_dash = _bool(_value(d, dashKey, dash), dash) if dashKey else bool(dash)
            this_arrow_size = _float(_value(d, arrowSizeKey, arrowSize), arrowSize) if arrowSizeKey else _float(arrowSize, 0.1)

            key = (this_color, this_width, this_dash)
            bucket = trace_buckets.setdefault(key, {"x": [], "y": [], "z": [], "text": []})
            # Scatter3d line hover is point-based. Add intermediate points
            # along the rendered edge, without adding any topology vertices.
            fractions = (0, .25, .5, .75, 1) if showInfo else (0, 1)
            for axis, k in enumerate(("x", "y", "z")):
                bucket[k].extend([sv[axis]+(ev[axis]-sv[axis])*f for f in fractions]+[None])
            edge_label = str(_value(d, labelKey, "")) if labelKey else ""
            hover = Plotly._InfoText(d, infoKey, f"{legendLabel + ': ' if legendLabel in ('Apertures', 'Contents') else ''}Edge {index+1}", labelKey) if showInfo else ""
            bucket["text"].extend([hover]*len(fractions)+[None])

            if showEdgeLabel and edge_label:
                label_x.append((sv[0] + ev[0]) * 0.5)
                label_y.append((sv[1] + ev[1]) * 0.5)
                label_z.append((sv[2] + ev[2]) * 0.5)
                label_text.append(edge_label)

            if directed:
                direction = _unit(sv, ev)
                if direction:
                    akey = (this_color, this_arrow_size)
                    ab = arrow_buckets.setdefault(akey, {"x": [], "y": [], "z": [], "u": [], "v": [], "w": []})
                    ab["x"].append(ev[0]); ab["y"].append(ev[1]); ab["z"].append(ev[2])
                    ab["u"].append(direction[0]); ab["v"].append(direction[1]); ab["w"].append(direction[2])

        traces = []
        first_trace = True
        for (this_color, this_width, this_dash), bucket in trace_buckets.items():
            line = dict(color=this_color, width=this_width)
            # Scatter3d does not reliably support line.dash across Plotly
            # versions, so dashed lines are represented as dotted markers plus
            # line segments where possible.
            mode = "lines+markers" if this_dash else "lines"
            marker = dict(size=max(1, this_width * 0.25), color=this_color) if this_dash else None
            traces.append(go.Scatter3d(
                x=bucket["x"], y=bucket["y"], z=bucket["z"],
                mode=mode,
                line=line,
                marker=marker,
                name=legendLabel,
                showlegend=bool(showLegend and first_trace),
                legendgroup=str(legendGroup),
                legendrank=legendRank,
                hoverinfo="text" if showInfo else "skip",
                hovertext=bucket["text"] if showInfo else None,
                hovertemplate="%{hovertext}<extra></extra>" if showInfo else None,
            ))
            first_trace = False

        if showEdgeLabel and label_text:
            traces.append(go.Scatter3d(
                x=label_x, y=label_y, z=label_z,
                mode="text",
                text=label_text,
                showlegend=False,
                hoverinfo="skip",
            ))

        for (this_color, this_arrow_size), bucket in arrow_buckets.items():
            traces.append(go.Cone(
                x=bucket["x"], y=bucket["y"], z=bucket["z"],
                u=bucket["u"], v=bucket["v"], w=bucket["w"],
                sizemode="absolute",
                sizeref=this_arrow_size,
                anchor="tip",
                showscale=False,
                colorscale=[[0, this_color], [1, this_color]],
                showlegend=False,
                hoverinfo="skip",
            ))

        return traces

    @staticmethod
    def DataByTopology(topology,
                    showVertices=True,
                    vertexSize=2.8,
                    vertexSizeKey=None,
                    vertexColor="black",
                    vertexColorKey=None,
                    vertexLabelKey=None,
                    vertexBorderColor: str = "black",
                    vertexBorderWidth: float = 0,
                    vertexBorderColorKey: str = None,
                    vertexBorderWidthKey: float = None,
                    showVertexLabel=False,
                    vertexLabelFontSize=5,
                    vertexGroupKey=None,
                    vertexGroups=[],
                    vertexMinGroup=None,
                    vertexMaxGroup=None,
                    showVertexLegend=False,
                    vertexLegendLabel="Topology Vertices",
                    vertexLegendRank=1,
                    vertexLegendGroup=1,
                    directed=False,
                    arrowSize=0.1,
                    arrowSizeKey=None,
                    showEdges=True,
                    edgeWidth=1,
                    edgeWidthKey=None,
                    edgeColor="black",
                    edgeColorKey=None,
                    edgeDash=False,
                    edgeDashKey=None,
                    edgeLabelKey=None,
                    showEdgeLabel=False,
                    edgeGroupKey=None,
                    edgeGroups=[],
                    edgeMinGroup=None,
                    edgeMaxGroup=None,
                    showEdgeLegend=False,
                    edgeLegendLabel="Topology Edges",
                    edgeLegendRank=2,
                    edgeLegendGroup=2,
                    showFaces=True,
                    faceOpacity=0.5,
                    faceOpacityKey=None,
                    faceColor="#FAFAFA",
                    faceColorKey=None,
                    faceLabelKey=None,
                    faceGroupKey=None,
                    faceGroups=[],
                    faceMinGroup=None,
                    faceMaxGroup=None,
                    showFaceLegend=False,
                    faceLegendLabel="Topology Faces",
                    faceLegendRank=3,
                    faceLegendGroup=3,
                    intensityKey=None,
                    intensities=[],
                    material="default",
                    materialKey=None,
                    flatShading=True,
                    ambient=None,
                    ambientKey=None,
                    diffuse=None,
                    diffuseKey=None,
                    specular=None,
                    specularKey=None,
                    roughness=None,
                    roughnessKey=None,
                    colorScale="viridis",
                    mantissa=6,
                    tolerance=0.0001,
                    silent=False,
                    showFaceInfo=True, faceInfoKey=None,
             showEdgeInfo=True, edgeInfoKey=None,
             showVertexInfo=True, vertexInfoKey=None,
             showApertures=False, showContents=False):
        """Creates Plotly vertex, edge, and face data from a Topologic topology.

        Parameters
        ----------
        showFaceInfo, showEdgeInfo, showVertexInfo : bool, optional
            Enable hover information independently of permanent labels and
            geometry visibility. Default is True for each.
        faceInfoKey, edgeInfoKey, vertexInfoKey : str or list of str, optional
            One dictionary key, multiple keys, or "*" for all keys. None
            uses the corresponding LabelKey when provided, otherwise the
            original entity's display index. Missing values are omitted.
        showApertures, showContents : bool, optional
            Display tagged apertures and non-aperture contents independently
            on the root and all its subtopologies. Both default to False.
            Attachments use their own geometry dimension and color/opacity
            dictionaries (cyan for apertures, orange for other contents).
        """

        from topologicpy.Vertex import Vertex
        from topologicpy.Edge import Edge
        from topologicpy.Face import Face
        from topologicpy.Wire import Wire
        from topologicpy.Topology import Topology
        from topologicpy.Dictionary import Dictionary
        from topologicpy.Color import Color

        try:
            import plotly.graph_objects as go
        except Exception:
            try:
                from plotly import graph_objects as go
            except Exception:
                if not silent:
                    print("Plotly.DataByTopology - Error: Could not import plotly.graph_objects. Returning None.")
                return None

        if not Topology.IsInstance(topology, "Topology"):
            if not silent:
                print("Plotly.DataByTopology - Error: The input is not a valid topology. Returning None.")
            return None

        if not isinstance(colorScale, (str, list, tuple)):
            colorScale = "viridis"

        materials = {
            "chalk": (1.0, 0.4, 0.0, 1.0),
            "concrete": (0.85, 0.75, 0.05, 0.9),
            "eggshell": (0.65, 0.85, 0.25, 0.45),
            "glossy": (0.5, 0.9, 0.6, 0.1),
            "matte": (0.9, 0.7, 0.0, 1.0),
            "metallic": (0.3, 0.8, 0.9, 0.2),
            "plastic": (0.6, 0.9, 0.2, 0.4),
            "default": (None, None, None, None),
        }

        def dvalue(d, key, default=None):
            if d is None or key is None:
                return default
            if isinstance(d, dict):
                v = d.get(key, default)
                return default if v is None else v
            try:
                v = Dictionary.ValueAtKey(d, key=key, defaultValue=default)
            except TypeError:
                try:
                    v = Dictionary.ValueAtKey(d, key)
                except Exception:
                    return default
            except Exception:
                return default
            return default if v is None else v

        def tdict(tp):
            try:
                return Topology.Dictionary(tp, silent=True)
            except TypeError:
                try:
                    return Topology.Dictionary(tp)
                except Exception:
                    return None
            except Exception:
                return None

        def vcoord(v):
            try:
                c = Vertex.Coordinates(v, mantissa=mantissa)
                if isinstance(c, (list, tuple)) and len(c) >= 3:
                    k = (float(c[0]), float(c[1]), float(c[2]))
                    return [k[0], k[1], k[2]], k
            except Exception:
                pass
            try:
                k = (float(Vertex.X(v, mantissa=mantissa)),
                     float(Vertex.Y(v, mantissa=mantissa)),
                     float(Vertex.Z(v, mantissa=mantissa)))
                return [k[0], k[1], k[2]], k
            except Exception:
                return None, None

        def get_vertices(tp):
            if Topology.IsInstance(tp, "Vertex"):
                return [tp]
            try:
                r = Topology.Vertices(tp, silent=True)
            except TypeError:
                try:
                    r = Topology.Vertices(tp)
                except Exception:
                    r = []
            except Exception:
                r = []
            return r if isinstance(r, list) else []

        def get_edges(tp):
            if Topology.IsInstance(tp, "Edge"):
                return [tp]
            try:
                r = Topology.Edges(tp, silent=True)
            except TypeError:
                try:
                    r = Topology.Edges(tp)
                except Exception:
                    r = []
            except Exception:
                r = []
            return r if isinstance(r, list) else []

        def get_faces(tp):
            if Topology.IsInstance(tp, "Face"):
                return [tp]
            try:
                r = Topology.Faces(tp, silent=True)
            except TypeError:
                try:
                    r = Topology.Faces(tp)
                except Exception:
                    r = []
            except Exception:
                r = []
            return r if isinstance(r, list) else []

        def wire_vertices(w):
            try:
                r = Wire.Vertices(w)
                return r if isinstance(r, list) else []
            except Exception:
                return get_vertices(w)

        def external_vertices(f):
            try:
                return wire_vertices(Face.ExternalBoundary(f))
            except Exception:
                return []

        def boundary_loops(f):
            loops = []
            ev = external_vertices(f)
            if len(ev) >= 3:
                loops.append(ev)
            try:
                ib = Face.InternalBoundaries(f)
                if isinstance(ib, list):
                    for w in ib:
                        vv = wire_vertices(w)
                        if len(vv) >= 3:
                            loops.append(vv)
            except Exception:
                pass
            return loops

        def edge_ends(e):
            try:
                a = Edge.StartVertex(e)
                b = Edge.EndVertex(e)
                if a is not None and b is not None:
                    return a, b
            except Exception:
                pass
            vv = get_vertices(e)
            return (vv[0], vv[-1]) if len(vv) >= 2 else (None, None)

        tol2 = tolerance * tolerance

        def tri_area2(vertices, tri):
            a, b, c = vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]
            ux, uy, uz = b[0]-a[0], b[1]-a[1], b[2]-a[2]
            vx, vy, vz = c[0]-a[0], c[1]-a[1], c[2]-a[2]
            cx = uy*vz - uz*vy
            cy = uz*vx - ux*vz
            cz = ux*vy - uy*vx
            return cx*cx + cy*cy + cz*cz

        def clean(indices):
            out = []
            for i in indices:
                if i is not None and (not out or out[-1] != i):
                    out.append(i)
            if len(out) > 1 and out[0] == out[-1]:
                out.pop()
            return out

        def triangulate_polygon(indices, vertices):
            indices = clean(indices)
            n = len(indices)
            if n < 3:
                return None
            if n == 3:
                tri = [indices[0], indices[1], indices[2]]
                return [tri] if len(set(tri)) == 3 and tri_area2(vertices, tri) > tol2 else None

            nx = ny = nz = 0.0
            for p in range(n):
                a = vertices[indices[p]]
                b = vertices[indices[(p+1) % n]]
                nx += (a[1]-b[1])*(a[2]+b[2])
                ny += (a[2]-b[2])*(a[0]+b[0])
                nz += (a[0]-b[0])*(a[1]+b[1])
            if nx*nx + ny*ny + nz*nz <= 1e-24:
                return None

            if abs(nx) >= abs(ny) and abs(nx) >= abs(nz):
                pts = [(vertices[i][1], vertices[i][2]) for i in indices]
            elif abs(ny) >= abs(nz):
                pts = [(vertices[i][0], vertices[i][2]) for i in indices]
            else:
                pts = [(vertices[i][0], vertices[i][1]) for i in indices]

            area = 0.0
            for p in range(n):
                x1, y1 = pts[p]
                x2, y2 = pts[(p+1) % n]
                area += x1*y2 - x2*y1
            if abs(area) <= 1e-18:
                return None

            sign = 1.0 if area > 0 else -1.0
            eps = 1e-12

            def cross(a, b, c):
                return (b[0]-a[0])*(c[1]-b[1]) - (b[1]-a[1])*(c[0]-b[0])

            if all(sign*cross(pts[p-1], pts[p], pts[(p+1) % n]) >= -eps for p in range(n)):
                tris = []
                root = indices[0]
                for p in range(1, n-1):
                    tri = [root, indices[p], indices[p+1]]
                    if tri_area2(vertices, tri) > tol2:
                        tris.append(tri)
                return tris or None

            wi = list(indices)
            wp = list(pts)
            tris = []

            def inside(p, a, b, c):
                c1 = ((b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0]))*sign
                c2 = ((c[0]-b[0])*(p[1]-b[1]) - (c[1]-b[1])*(p[0]-b[0]))*sign
                c3 = ((a[0]-c[0])*(p[1]-c[1]) - (a[1]-c[1])*(p[0]-c[0]))*sign
                return c1 >= -eps and c2 >= -eps and c3 >= -eps

            guard = n*n
            while len(wi) > 3 and guard > 0:
                guard -= 1
                found = False
                m = len(wi)
                for p in range(m):
                    a, b, c = (p-1) % m, p, (p+1) % m
                    if sign*cross(wp[a], wp[b], wp[c]) <= eps:
                        continue
                    tri = [wi[a], wi[b], wi[c]]
                    if tri_area2(vertices, tri) <= tol2:
                        continue
                    if any(q not in (a, b, c) and inside(wp[q], wp[a], wp[b], wp[c]) for q in range(m)):
                        continue
                    tris.append(tri)
                    del wi[b]
                    del wp[b]
                    found = True
                    break
                if not found:
                    return None

            if len(wi) == 3:
                tri = [wi[0], wi[1], wi[2]]
                if tri_area2(vertices, tri) > tol2:
                    tris.append(tri)

            return tris or None

        def make_face_trace(vertices, faces, dictionaries, source_ids, intensities_data):
            if not vertices or not faces:
                return None

            try:
                base_color = Color.AnyToHex(faceColor)
            except Exception:
                base_color = "#FAFAFA"

            use_meta = faceColorKey is not None or faceLabelKey is not None or faceGroupKey is not None

            if faceGroups:
                if isinstance(faceGroups[0], (int, float)):
                    lo = min(faceGroups) if faceMinGroup is None else faceMinGroup
                    hi = max(faceGroups) if faceMaxGroup is None else faceMaxGroup
                else:
                    lo = 0 if faceMinGroup is None else faceMinGroup
                    hi = max(1, len(faceGroups)-1) if faceMaxGroup is None else faceMaxGroup
            else:
                lo = 0 if faceMinGroup is None else faceMinGroup
                hi = 1 if faceMaxGroup is None else faceMaxGroup

            ii = []
            jj = []
            kk = []
            labels = []
            colors = [] if use_meta else None
            # Mesh3d text is per mesh vertex, not per triangle. Duplicate
            # vertices only across source faces, keeping a single batched mesh.
            mesh_vertices, mesh_intensities, mesh_map = [], [], {}
            source_hover = {}

            for m, f in enumerate(faces):
                if len(f) < 3 or f[0] == f[1] or f[1] == f[2] or f[2] == f[0]:
                    continue

                source_id = source_ids[m]
                label = f"Face {source_id}"
                fc = base_color
                d = dictionaries[m] if dictionaries and m < len(dictionaries) else None

                if use_meta and d is not None:
                    if faceColorKey is not None:
                        v = dvalue(d, faceColorKey, None)
                        if v is not None:
                            try:
                                fc = Color.AnyToHex(v)
                            except Exception:
                                pass

                    if faceLabelKey is not None:
                        v = dvalue(d, faceLabelKey, None)
                        if v is not None:
                            label = str(v)

                    if faceGroupKey is not None:
                        g = dvalue(d, faceGroupKey, None)
                        if g is not None:
                            try:
                                if isinstance(g, (int, float)):
                                    g = min(max(float(g), lo), hi)
                                    fc = Color.AnyToHex(
                                        Color.ByValueInRange(
                                            g,
                                            minValue=lo,
                                            maxValue=hi,
                                            colorScale=colorScale
                                        )
                                    )
                                elif faceGroups and g in faceGroups:
                                    gi = faceGroups.index(g)
                                    fc = Color.AnyToHex(
                                        Color.ByValueInRange(
                                            gi,
                                            minValue=lo,
                                            maxValue=hi,
                                            colorScale=colorScale
                                        )
                                    )
                            except Exception:
                                pass

                if showFaceInfo:
                    if source_id not in source_hover:
                        source_hover[source_id] = Plotly._InfoText(d, faceInfoKey, f"{faceLegendLabel + ': ' if faceLegendLabel in ('Apertures', 'Contents') else ''}Face {source_id}", faceLabelKey)
                    new_indices = []
                    for vi in f[:3]:
                        key = (source_id, vi)
                        if key not in mesh_map:
                            mesh_map[key] = len(mesh_vertices)
                            mesh_vertices.append(vertices[vi])
                            labels.append(source_hover[source_id])
                            if intensities_data is not None:
                                mesh_intensities.append(intensities_data[vi])
                        new_indices.append(mesh_map[key])
                    a, b, c = new_indices
                else:
                    a, b, c = f[:3]
                ii.append(a); jj.append(b); kk.append(c)
                if colors is not None:
                    colors.append(fc)

            if not ii:
                return None

            lighting = {"facenormalsepsilon": 0} if material == "default" else {
                "ambient": ambient,
                "diffuse": diffuse,
                "specular": specular,
                "roughness": roughness,
            }

            if showFaceInfo:
                vertices = mesh_vertices
                if intensities_data is not None:
                    intensities_data = mesh_intensities
            return go.Mesh3d(
                x=[v[0] for v in vertices],
                y=[v[1] for v in vertices],
                z=[v[2] for v in vertices],
                i=ii,
                j=jj,
                k=kk,
                name=faceLegendLabel,
                showlegend=showFaceLegend,
                legendgroup=faceLegendGroup,
                legendrank=faceLegendRank,
                color=base_color,
                facecolor=colors,
                colorscale=Plotly.ColorScale(colorScale),
                cmin=0,
                cmax=1,
                intensity=intensities_data,
                opacity=faceOpacity,
                hoverinfo="text" if showFaceInfo else "skip",
                text=labels if showFaceInfo else None,
                hovertext=labels if showFaceInfo else None,
                hovertemplate="%{text}<extra></extra>" if showFaceInfo else None,
                showscale=False,
                flatshading=flatShading,
                lighting=lighting,
            )

        topology_type = Topology.Type(topology)
        vertex_type = Topology.TypeID("Vertex")
        edge_type = Topology.TypeID("Edge")
        wire_type = Topology.TypeID("Wire")
        face_type = Topology.TypeID("Face")
        shell_type = Topology.TypeID("Shell")
        cell_type = Topology.TypeID("Cell")
        cellcomplex_type = Topology.TypeID("CellComplex")

        face_container = topology_type in (
            face_type,
            shell_type,
            cell_type,
            cellcomplex_type
        )

        vertex_meta = any(k is not None for k in (
            vertexColorKey,
            vertexSizeKey,
            vertexBorderColorKey,
            vertexBorderWidthKey,
            vertexLabelKey,
            vertexGroupKey,
            vertexInfoKey if showVertexInfo else None
        ))

        edge_meta = any(k is not None for k in (
            edgeColorKey,
            edgeWidthKey,
            edgeLabelKey,
            edgeGroupKey,
            edgeDashKey,
            arrowSizeKey,
            edgeInfoKey if showEdgeInfo else None
        ))

        face_meta = any(k is not None for k in (
            faceColorKey,
            faceLabelKey,
            faceGroupKey,
            faceInfoKey if showFaceInfo else None
        ))

        g_vertices = []
        g_vmap = {}
        source_vertex_indices = []
        source_seen = set()
        g_faces = []
        g_face_dicts = []
        g_face_source_ids = []
        derived_edges = []
        derived_edge_seen = set()
        face_edges_complete = True

        def add_gv(v, source=False):
            c, k = vcoord(v)
            if k is None:
                return None

            idx = g_vmap.get(k)
            if idx is None:
                idx = len(g_vertices)
                g_vmap[k] = idx
                g_vertices.append(c)

            if source and idx not in source_seen:
                source_seen.add(idx)
                source_vertex_indices.append(idx)

            return idx

        def add_derived_edge(a, b):
            if a is None or b is None or a == b:
                return

            k = (a, b) if a < b else (b, a)

            if k not in derived_edge_seen:
                derived_edge_seen.add(k)
                derived_edges.append([a, b])

        need_face_pass = (
            topology_type >= face_type and
            (
                showFaces or
                (face_container and (showEdges or showVertices))
            )
        )

        if need_face_pass:
            for source_id, f in enumerate(get_faces(topology), 1):
                fd = tdict(f) if face_meta else None
                loops = boundary_loops(f)
                loop_indices = []

                if loops:
                    for loop in loops:
                        ids = clean([add_gv(v, source=True) for v in loop])

                        if len(ids) >= 2:
                            loop_indices.append(ids)

                            if showEdges and face_container:
                                for p in range(len(ids)):
                                    add_derived_edge(
                                        ids[p],
                                        ids[(p+1) % len(ids)]
                                    )
                else:
                    face_edges_complete = False

                    try:
                        fv = Face.Vertices(f)
                    except Exception:
                        fv = get_vertices(f)

                    for v in fv if isinstance(fv, list) else []:
                        add_gv(v, source=True)

                if not showFaces:
                    continue

                tris = (
                    triangulate_polygon(loop_indices[0], g_vertices)
                    if len(loop_indices) == 1
                    else None
                )

                if tris:
                    g_faces.extend(tris)
                    g_face_source_ids.extend([source_id]*len(tris))

                    if face_meta:
                        g_face_dicts.extend([fd] * len(tris))

                    continue

                try:
                    tf = Face.Triangulate(
                        f,
                        tolerance=tolerance,
                        silent=True
                    )
                except Exception as e:
                    if not silent:
                        print("Plotly.DataByTopology - Warning: Face triangulation failed. Skipping face.")
                        print("Error:", e)
                    continue

                if not isinstance(tf, list):
                    continue

                for t in tf:
                    vv = external_vertices(t)

                    if not vv:
                        try:
                            vv = Face.Vertices(t)
                        except Exception:
                            vv = get_vertices(t)

                    ids = clean([
                        add_gv(v)
                        for v in vv
                        if v is not None
                    ])

                    ttris = triangulate_polygon(ids, g_vertices)

                    if ttris:
                        g_faces.extend(ttris)
                        g_face_source_ids.extend([source_id]*len(ttris))

                        if face_meta:
                            g_face_dicts.extend([fd] * len(ttris))

        e_vertices = None
        e_indices = None
        e_dicts = []

        use_derived = (
            showEdges and
            face_container and
            face_edges_complete and
            not edge_meta and
            not showEdgeInfo and
            not directed
        )

        if showEdges and topology_type > vertex_type:
            if use_derived:
                e_vertices = g_vertices
                e_indices = derived_edges
            else:
                e_vertices = []
                e_indices = []
                emap = {}

                for e in get_edges(topology):
                    sv, ev = edge_ends(e)

                    if sv is None or ev is None:
                        continue

                    pair = []

                    for v in (sv, ev):
                        c, k = vcoord(v)

                        if k is None:
                            pair = []
                            break

                        idx = emap.get(k)

                        if idx is None:
                            idx = len(e_vertices)
                            emap[k] = idx
                            e_vertices.append(c)

                        pair.append(idx)

                    if len(pair) == 2 and pair[0] != pair[1]:
                        e_indices.append(pair)

                        if edge_meta:
                            e_dicts.append(tdict(e))

        v_coords = []
        v_dicts = []
        vertex_records = None

        def records():
            nonlocal vertex_records

            if vertex_records is None:
                need_d = (
                    vertex_meta or
                    (showFaces and intensityKey is not None)
                )

                vertex_records = []

                for v in get_vertices(topology):
                    c, k = vcoord(v)

                    if k is not None:
                        vertex_records.append(
                            (
                                c,
                                k,
                                tdict(v) if need_d else None
                            )
                        )

            return vertex_records

        if showVertices:
            if (
                face_container and
                source_vertex_indices and
                not vertex_meta and
                not showVertexInfo
            ):
                v_coords = [
                    g_vertices[i]
                    for i in source_vertex_indices
                ]

            elif (
                not vertex_meta and
                not showVertexInfo and
                e_vertices is not None and
                topology_type in (edge_type, wire_type)
            ):
                v_coords = e_vertices

            else:
                for c, _, d in records():
                    v_coords.append(c)

                    if vertex_meta:
                        v_dicts.append(d)

        mesh_intensities = None

        if (
            showFaces and
            intensityKey is not None and
            g_faces and
            g_vertices
        ):
            imap = {}
            vals = []

            for _, k, d in records():
                v = dvalue(d, intensityKey, 0)

                try:
                    v = float(v)
                except Exception:
                    v = 0.0

                imap[k] = v
                vals.append(v)

            if vals:
                scale = []

                if isinstance(intensities, list) and intensities:
                    for v in intensities:
                        try:
                            scale.append(float(v))
                        except Exception:
                            pass
                else:
                    scale = sorted(set(vals))

                if scale:
                    lo = min(scale)
                    hi = max(scale)

                    if hi != lo:
                        mesh_intensities = []

                        for c in g_vertices:
                            raw = imap.get(tuple(c), 0.0)
                            nearest = min(
                                scale,
                                key=lambda x: abs(x-raw)
                            )
                            mesh_intensities.append(
                                (nearest-lo)/(hi-lo)
                            )

                        if all(v == 0 for v in mesh_intensities):
                            mesh_intensities = None

        if showFaces and g_faces:
            need_top_dict = any(k is not None for k in (
                faceColorKey,
                faceOpacityKey,
                materialKey,
                ambientKey,
                diffuseKey,
                specularKey,
                roughnessKey
            ))

            td = tdict(topology) if need_top_dict else None

            if faceColorKey is not None:
                faceColor = dvalue(
                    td,
                    faceColorKey,
                    faceColor
                )

            if faceOpacityKey is not None:
                v = dvalue(
                    td,
                    faceOpacityKey,
                    None
                )

                if (
                    isinstance(v, (int, float)) and
                    0 <= v <= 1
                ):
                    faceOpacity = v

            if materialKey is not None:
                v = dvalue(
                    td,
                    materialKey,
                    None
                )

                if (
                    isinstance(v, str) and
                    v.lower() in materials
                ):
                    material = v.lower()

            material = (
                material.lower()
                if isinstance(material, str)
                else "default"
            )

            if material not in materials:
                material = "plastic"

            for key, name in (
                (ambientKey, "ambient"),
                (diffuseKey, "diffuse"),
                (specularKey, "specular"),
                (roughnessKey, "roughness")
            ):
                if key is None:
                    continue

                v = dvalue(
                    td,
                    key,
                    None
                )

                if (
                    isinstance(v, (int, float)) and
                    0 <= v <= 1
                ):
                    if name == "ambient":
                        ambient = v
                    elif name == "diffuse":
                        diffuse = v
                    elif name == "specular":
                        specular = v
                    else:
                        roughness = v

            ma, md, ms, mr = materials[material]

            if ambient is None:
                ambient = ma
            if diffuse is None:
                diffuse = md
            if specular is None:
                specular = ms
            if roughness is None:
                roughness = mr

        data = []

        if showVertices and v_coords:
            data.extend(
                Plotly.vertexData(
                    v_coords,
                    dictionaries=v_dicts,
                    color=vertexColor,
                    colorKey=vertexColorKey,
                    size=vertexSize,
                    sizeKey=vertexSizeKey,
                    borderColor=vertexBorderColor,
                    borderWidth=vertexBorderWidth,
                    borderColorKey=vertexBorderColorKey,
                    borderWidthKey=vertexBorderWidthKey,
                    labelKey=vertexLabelKey,
                    showVertexLabel=showVertexLabel,
                    vertexLabelFontSize=vertexLabelFontSize,
                    groupKey=vertexGroupKey,
                    minGroup=vertexMinGroup,
                    maxGroup=vertexMaxGroup,
                    groups=vertexGroups,
                    legendLabel=vertexLegendLabel,
                    legendGroup=vertexLegendGroup,
                    legendRank=vertexLegendRank,
                    showLegend=showVertexLegend,
                    colorScale=colorScale,
                    showInfo=showVertexInfo, infoKey=vertexInfoKey
                )
            )

        if showEdges and e_vertices and e_indices:
            try:
                data.extend(
                    Plotly.edgeData(
                        e_vertices,
                        e_indices,
                        dictionaries=e_dicts,
                        color=edgeColor,
                        colorKey=edgeColorKey,
                        width=edgeWidth,
                        widthKey=edgeWidthKey,
                        dash=edgeDash,
                        dashKey=edgeDashKey,
                        directed=directed,
                        arrowSize=arrowSize,
                        arrowSizeKey=arrowSizeKey,
                        labelKey=edgeLabelKey,
                        showEdgeLabel=showEdgeLabel,
                        groupKey=edgeGroupKey,
                        minGroup=edgeMinGroup,
                        maxGroup=edgeMaxGroup,
                        groups=edgeGroups,
                        legendLabel=edgeLegendLabel,
                        legendGroup=edgeLegendGroup,
                        legendRank=edgeLegendRank,
                        showLegend=showEdgeLegend,
                        colorScale=colorScale,
                        showInfo=showEdgeInfo, infoKey=edgeInfoKey
                    )
                )
            except Exception as e:
                if not silent:
                    print("Plotly.DataByTopology - Warning: Could not create edge data. Skipping edges.")
                    print("Error:", e)

        if showFaces and g_faces:
            fd = make_face_trace(
                g_vertices,
                g_faces,
                g_face_dicts,
                g_face_source_ids,
                mesh_intensities
            )

            if fd is not None:
                data.append(fd)

        # Direct attachments are rendered independently of host dimension
        # visibility. Never cluster or mutate them (identity/provenance matters).
        for child, is_aperture in Plotly._DisplayAttachments(topology, showApertures, showContents, silent):
            try:
                child_dict = tdict(child)
                kind = "Apertures" if is_aperture else "Contents"
                default_color = "cyan" if is_aperture else "orange"
                child_color = dvalue(child_dict, "color", default_color)
                child_opacity = dvalue(child_dict, "opacity", 1.0)
                if not isinstance(child_opacity, (float, int)) or not 0 <= child_opacity <= 1:
                    child_opacity = 1.0
                has_faces = bool(get_faces(child))
                has_edges = bool(get_edges(child))
                has_vertices = bool(get_vertices(child))
                child_data = Plotly.DataByTopology(
                    child, showVertices=has_vertices and not (has_edges or has_faces),
                    vertexColor=child_color, vertexSize=vertexSize,
                    vertexColorKey=vertexColorKey, vertexSizeKey=vertexSizeKey,
                    vertexLabelKey=vertexLabelKey, showVertexLabel=showVertexLabel,
                    vertexLabelFontSize=vertexLabelFontSize,
                    showEdges=has_edges, edgeColor=child_color, edgeWidth=max(2, edgeWidth or 1),
                    edgeColorKey=edgeColorKey, edgeWidthKey=edgeWidthKey,
                    edgeLabelKey=edgeLabelKey, showEdgeLabel=showEdgeLabel,
                    showFaces=has_faces, faceColor=child_color, faceOpacity=child_opacity,
                    faceColorKey=faceColorKey, faceOpacityKey=faceOpacityKey,
                    faceLabelKey=faceLabelKey, material=material, flatShading=flatShading,
                    vertexLegendLabel=kind, edgeLegendLabel=kind, faceLegendLabel=kind,
                    showVertexLegend=False, showEdgeLegend=False, showFaceLegend=False,
                    showFaceInfo=showFaceInfo, faceInfoKey=faceInfoKey,
                    showEdgeInfo=showEdgeInfo, edgeInfoKey=edgeInfoKey,
                    showVertexInfo=showVertexInfo, vertexInfoKey=vertexInfoKey,
                    showApertures=False, showContents=False,
                    colorScale=colorScale, mantissa=mantissa, tolerance=tolerance, silent=silent)
                data.extend(child_data or [])
            except Exception as exc:
                if not silent:
                    print(f"Plotly.DataByTopology - Warning: Could not display attachment: {exc}")
        return data
    
    # @staticmethod
    # def DataByTopology_old(topology,
    #                 showVertices=True,
    #                 vertexSize=2.8,
    #                 vertexSizeKey=None,
    #                 vertexColor="black",
    #                 vertexColorKey=None,
    #                 vertexLabelKey=None,
    #                 vertexBorderColor: str = "black",
    #                 vertexBorderWidth: float = 0,
    #                 vertexBorderColorKey: str = None,
    #                 vertexBorderWidthKey: float = None,
    #                 showVertexLabel=False,
    #                 vertexLabelFontSize=5,
    #                 vertexGroupKey=None,
    #                 vertexGroups=[],
    #                 vertexMinGroup=None,
    #                 vertexMaxGroup=None,
    #                 showVertexLegend=False,
    #                 vertexLegendLabel="Topology Vertices",
    #                 vertexLegendRank=1,
    #                 vertexLegendGroup=1,
    #                 directed=False,
    #                 arrowSize=0.1,
    #                 arrowSizeKey=None,
    #                 showEdges=True,
    #                 edgeWidth=1,
    #                 edgeWidthKey=None,
    #                 edgeColor="black",
    #                 edgeColorKey=None,
    #                 edgeDash=False,
    #                 edgeDashKey=None,
    #                 edgeLabelKey=None,
    #                 showEdgeLabel=False,
    #                 edgeGroupKey=None,
    #                 edgeGroups=[],
    #                 edgeMinGroup=None,
    #                 edgeMaxGroup=None,
    #                 showEdgeLegend=False,
    #                 edgeLegendLabel="Topology Edges",
    #                 edgeLegendRank=2,
    #                 edgeLegendGroup=2,
    #                 showFaces=True,
    #                 faceOpacity=0.5,
    #                 faceOpacityKey=None,
    #                 faceColor="#FAFAFA",
    #                 faceColorKey=None,
    #                 faceLabelKey=None,
    #                 faceGroupKey=None,
    #                 faceGroups=[],
    #                 faceMinGroup=None,
    #                 faceMaxGroup=None,
    #                 showFaceLegend=False,
    #                 faceLegendLabel="Topology Faces",
    #                 faceLegendRank=3,
    #                 faceLegendGroup=3,
    #                 intensityKey=None,
    #                 intensities=[],
    #                 material="default",
    #                 materialKey=None,
    #                 flatShading=True,
    #                 ambient=None,
    #                 ambientKey=None,
    #                 diffuse=None,
    #                 diffuseKey=None,
    #                 specular=None,
    #                 specularKey=None,
    #                 roughness=None,
    #                 roughnessKey=None,
    #                 colorScale="viridis",
    #                 mantissa=6,
    #                 tolerance=0.0001,
    #                 silent=False):
    #     """
    #     Creates Plotly vertex, edge, and face data from a Topologic topology.

    #     This replacement keeps the original public API, but improves performance and
    #     robustness for large face-heavy topologies.

    #     Main changes
    #     ------------
    #     1. Vertices are extracted only when needed.
    #     2. Edges are extracted only when showEdges is True.
    #     3. Face rendering avoids the expensive generated-triangles -> Cluster ->
    #     Topology.Geometry pathway.
    #     4. Direct fast triangulation is used only for triangles and convex quads.
    #     5. Arbitrary n-gons, concave faces, faces with holes, and problematic faces
    #     fall back to Face.Triangulate.
    #     6. Face dictionaries are fetched once per source face and assigned to the
    #     generated Plotly triangles.
    #     7. Failed triangulations are skipped instead of failing the whole render.
    #     """

    #     from topologicpy.Vertex import Vertex
    #     from topologicpy.Face import Face
    #     from topologicpy.Wire import Wire
    #     from topologicpy.Cluster import Cluster
    #     from topologicpy.Topology import Topology
    #     from topologicpy.Dictionary import Dictionary
    #     from topologicpy.Color import Color

    #     try:
    #         import plotly.graph_objects as go
    #     except Exception:
    #         try:
    #             from plotly import graph_objects as go
    #         except Exception:
    #             if not silent:
    #                 print("Plotly.DataByTopology - Error: Could not import plotly.graph_objects. Returning None.")
    #             return None

    #     if not Topology.IsInstance(topology, "Topology"):
    #         if not silent:
    #             print("Plotly.DataByTopology - Error: The input is not a valid topology. Returning None.")
    #         return None

    #     materials = {
    #         "chalk": {"ambient": 1.0, "diffuse": 0.4, "specular": 0.0, "roughness": 1.0},
    #         "concrete": {"ambient": 0.85, "diffuse": 0.75, "specular": 0.05, "roughness": 0.9},
    #         "eggshell": {"ambient": 0.65, "diffuse": 0.85, "specular": 0.25, "roughness": 0.45},
    #         "glossy": {"ambient": 0.5, "diffuse": 0.9, "specular": 0.6, "roughness": 0.1},
    #         "matte": {"ambient": 0.9, "diffuse": 0.7, "specular": 0.0, "roughness": 1.0},
    #         "metallic": {"ambient": 0.3, "diffuse": 0.8, "specular": 0.9, "roughness": 0.2},
    #         "plastic": {"ambient": 0.6, "diffuse": 0.9, "specular": 0.2, "roughness": 0.4},
    #         "default": {"ambient": None, "diffuse": None, "specular": None, "roughness": None},
    #     }

    #     # -------------------------------------------------------------------------
    #     # Basic helpers
    #     # -------------------------------------------------------------------------

    #     def _dict_value(d, key, default=None):
    #         if d is None or key is None:
    #             return default

    #         if isinstance(d, dict):
    #             value = d.get(key, default)
    #             return default if value is None else value

    #         try:
    #             value = Dictionary.ValueAtKey(d, key=key, defaultValue=default)
    #             return default if value is None else value
    #         except TypeError:
    #             try:
    #                 value = Dictionary.ValueAtKey(d, key)
    #                 return default if value is None else value
    #             except Exception:
    #                 return default
    #         except Exception:
    #             return default

    #     def _topology_dictionary(tp):
    #         try:
    #             return Topology.Dictionary(tp, silent=True)
    #         except TypeError:
    #             try:
    #                 return Topology.Dictionary(tp)
    #             except Exception:
    #                 return None
    #         except Exception:
    #             return None

    #     def _vertex_coordinates(v):
    #         try:
    #             c = Vertex.Coordinates(v, mantissa=mantissa)
    #             if isinstance(c, (list, tuple)) and len(c) >= 3:
    #                 return [float(c[0]), float(c[1]), float(c[2])]
    #         except Exception:
    #             pass

    #         try:
    #             return [
    #                 float(Vertex.X(v, mantissa=mantissa)),
    #                 float(Vertex.Y(v, mantissa=mantissa)),
    #                 float(Vertex.Z(v, mantissa=mantissa)),
    #             ]
    #         except Exception:
    #             return None

    #     def _point_key_from_vertex(v):
    #         c = _vertex_coordinates(v)

    #         if c is None:
    #             return None

    #         try:
    #             return (
    #                 round(float(c[0]), mantissa),
    #                 round(float(c[1]), mantissa),
    #                 round(float(c[2]), mantissa),
    #             )
    #         except Exception:
    #             return None

    #     def _clean_polygon_indices(indices):
    #         if not indices:
    #             return []

    #         clean = []

    #         for idx in indices:
    #             if idx is None:
    #                 continue

    #             if not clean or clean[-1] != idx:
    #                 clean.append(idx)

    #         if len(clean) > 1 and clean[0] == clean[-1]:
    #             clean.pop()

    #         return clean

    #     def _triangle_area_squared_from_indices(vertices, tri):
    #         try:
    #             a = vertices[tri[0]]
    #             b = vertices[tri[1]]
    #             c = vertices[tri[2]]
    #         except Exception:
    #             return 0.0

    #         ux = b[0] - a[0]
    #         uy = b[1] - a[1]
    #         uz = b[2] - a[2]

    #         vx = c[0] - a[0]
    #         vy = c[1] - a[1]
    #         vz = c[2] - a[2]

    #         cx = uy * vz - uz * vy
    #         cy = uz * vx - ux * vz
    #         cz = ux * vy - uy * vx

    #         return cx * cx + cy * cy + cz * cz

    #     def _polygon_normal(points):
    #         """
    #         Computes an approximate polygon normal using Newell's method.
    #         """
    #         if not isinstance(points, list) or len(points) < 3:
    #             return None

    #         nx = 0.0
    #         ny = 0.0
    #         nz = 0.0
    #         n = len(points)

    #         for i in range(n):
    #             x1, y1, z1 = points[i]
    #             x2, y2, z2 = points[(i + 1) % n]

    #             nx += (y1 - y2) * (z1 + z2)
    #             ny += (z1 - z2) * (x1 + x2)
    #             nz += (x1 - x2) * (y1 + y2)

    #         length = (nx * nx + ny * ny + nz * nz) ** 0.5

    #         if length <= 1e-12:
    #             return None

    #         return (nx / length, ny / length, nz / length)

    #     def _is_convex_quad(points, eps=1e-9):
    #         """
    #         Returns True only if the four ordered points form a simple convex quad.
    #         """
    #         if not isinstance(points, list) or len(points) != 4:
    #             return False

    #         normal = _polygon_normal(points)

    #         if normal is None:
    #             return False

    #         signs = []

    #         for i in range(4):
    #             p0 = points[i]
    #             p1 = points[(i + 1) % 4]
    #             p2 = points[(i + 2) % 4]

    #             ux = p1[0] - p0[0]
    #             uy = p1[1] - p0[1]
    #             uz = p1[2] - p0[2]

    #             vx = p2[0] - p1[0]
    #             vy = p2[1] - p1[1]
    #             vz = p2[2] - p1[2]

    #             cx = uy * vz - uz * vy
    #             cy = uz * vx - ux * vz
    #             cz = ux * vy - uy * vx

    #             dot = cx * normal[0] + cy * normal[1] + cz * normal[2]

    #             if abs(dot) <= eps:
    #                 return False

    #             signs.append(dot > 0)

    #         return all(signs) or not any(signs)

    #     def _safe_direct_triangles(indices, vertices, tolerance=0.0001):
    #         """
    #         Conservative direct triangulation.

    #         Accepts only:
    #         - true triangles
    #         - convex quads

    #         Returns None for all arbitrary n-gons, concave faces, or degenerate
    #         cases so that the caller can fall back to Face.Triangulate.
    #         """
    #         indices = _clean_polygon_indices(indices)

    #         if len(indices) < 3:
    #             return None

    #         tol2 = tolerance * tolerance

    #         if len(indices) == 3:
    #             tri = [indices[0], indices[1], indices[2]]

    #             if len(set(tri)) != 3:
    #                 return None

    #             if _triangle_area_squared_from_indices(vertices, tri) <= tol2:
    #                 return None

    #             return [tri]

    #         if len(indices) == 4:
    #             if len(set(indices)) != 4:
    #                 return None

    #             points = [vertices[i] for i in indices]

    #             if not _is_convex_quad(points):
    #                 return None

    #             tri1 = [indices[0], indices[1], indices[2]]
    #             tri2 = [indices[0], indices[2], indices[3]]

    #             if _triangle_area_squared_from_indices(vertices, tri1) <= tol2:
    #                 return None

    #             if _triangle_area_squared_from_indices(vertices, tri2) <= tol2:
    #                 return None

    #             return [tri1, tri2]

    #         return None

    #     def _face_has_internal_boundaries(face):
    #         try:
    #             ib = Face.InternalBoundaries(face)
    #             return isinstance(ib, list) and len(ib) > 0
    #         except Exception:
    #             return False

    #     def _face_external_vertices_ordered(face):
    #         """
    #         Returns ordered external-boundary vertices.

    #         This is safer than Face.Vertices(face), because Face.Vertices may return
    #         a set-like collection that is not always boundary ordered.
    #         """
    #         try:
    #             eb = Face.ExternalBoundary(face)
    #             if eb is not None:
    #                 verts = Wire.Vertices(eb)
    #                 if isinstance(verts, list) and len(verts) > 0:
    #                     return verts
    #         except Exception:
    #             pass

    #         try:
    #             verts = Face.Vertices(face)
    #             if isinstance(verts, list) and len(verts) > 0:
    #                 return verts
    #         except Exception:
    #             pass

    #         try:
    #             verts = Topology.Vertices(face, silent=True)
    #             if isinstance(verts, list):
    #                 return verts
    #         except TypeError:
    #             try:
    #                 verts = Topology.Vertices(face)
    #                 if isinstance(verts, list):
    #                     return verts
    #             except Exception:
    #                 pass
    #         except Exception:
    #             pass

    #         return []

    #     def _closest_index(input_value, values):
    #         return int(min(range(len(values)), key=lambda i: abs(values[i] - input_value)))

    #     # -------------------------------------------------------------------------
    #     # Plotly face trace helper
    #     # -------------------------------------------------------------------------

    #     def faceData(vertices, faces, dictionaries=None,
    #                 color="#FAFAFA",
    #                 colorKey=None,
    #                 opacity=0.5,
    #                 opacityKey=None,
    #                 ambient=0.6,
    #                 diffuse=0.9,
    #                 specular=0.2,
    #                 roughness=0.4,
    #                 labelKey=None,
    #                 groupKey=None,
    #                 minGroup=None,
    #                 maxGroup=None,
    #                 groups=[],
    #                 legendLabel="Topology Faces",
    #                 legendGroup=3,
    #                 legendRank=3,
    #                 showLegend=True,
    #                 intensities=None,
    #                 colorScale="viridis"):

    #         if dictionaries is None:
    #             dictionaries = []

    #         if not isinstance(vertices, list) or not isinstance(faces, list):
    #             return None

    #         if len(vertices) == 0 or len(faces) == 0:
    #             return None

    #         x = []
    #         y = []
    #         z = []

    #         for v in vertices:
    #             x.append(v[0])
    #             y.append(v[1])
    #             z.append(v[2])

    #         i = []
    #         j = []
    #         k = []

    #         labels = []
    #         groupList = []

    #         try:
    #             base_color = Color.AnyToHex(color)
    #         except Exception:
    #             base_color = "#FAFAFA"

    #         use_face_metadata = (
    #             colorKey is not None or
    #             labelKey is not None or
    #             groupKey is not None or
    #             opacityKey is not None
    #         )

    #         if groups and len(groups) > 0:
    #             if isinstance(groups[0], (int, float)):
    #                 if minGroup is None:
    #                     minGroup = min(groups)
    #                 if maxGroup is None:
    #                     maxGroup = max(groups)
    #             else:
    #                 if minGroup is None:
    #                     minGroup = 0
    #                 if maxGroup is None:
    #                     maxGroup = max(1, len(groups) - 1)
    #         else:
    #             if minGroup is None:
    #                 minGroup = 0
    #             if maxGroup is None:
    #                 maxGroup = 1

    #         n_digits = len(str(max(1, len(faces))))

    #         for m, f in enumerate(faces):
    #             if not isinstance(f, (list, tuple)) or len(f) < 3:
    #                 continue

    #             if f[0] == f[1] or f[1] == f[2] or f[2] == f[0]:
    #                 continue

    #             i.append(f[0])
    #             j.append(f[1])
    #             k.append(f[2])

    #             label = "Face_" + str(m + 1).zfill(n_digits)
    #             face_color = base_color

    #             d = dictionaries[m] if m < len(dictionaries) else None

    #             if use_face_metadata and d is not None:
    #                 if colorKey is not None:
    #                     d_color = _dict_value(d, colorKey, None)
    #                     if d_color is not None:
    #                         try:
    #                             face_color = Color.AnyToHex(d_color)
    #                         except Exception:
    #                             face_color = base_color

    #                 if labelKey is not None:
    #                     d_label = _dict_value(d, labelKey, None)
    #                     if d_label is not None:
    #                         label = str(d_label)

    #                 if groupKey is not None:
    #                     group = _dict_value(d, groupKey, None)

    #                     if group is not None:
    #                         try:
    #                             if isinstance(group, (int, float)):
    #                                 g = float(group)

    #                                 if g < minGroup:
    #                                     g = minGroup
    #                                 if g > maxGroup:
    #                                     g = maxGroup

    #                                 face_color = Color.AnyToHex(
    #                                     Color.ByValueInRange(
    #                                         g,
    #                                         minValue=minGroup,
    #                                         maxValue=maxGroup,
    #                                         colorScale=colorScale,
    #                                     )
    #                                 )
    #                             else:
    #                                 if groups and group in groups:
    #                                     g_index = groups.index(group)
    #                                     face_color = Color.AnyToHex(
    #                                         Color.ByValueInRange(
    #                                             g_index,
    #                                             minValue=minGroup,
    #                                             maxValue=maxGroup,
    #                                             colorScale=colorScale,
    #                                         )
    #                                     )
    #                         except Exception:
    #                             pass

    #             labels.append(label)
    #             groupList.append(face_color)

    #         if len(i) == 0:
    #             return None

    #         facecolor = groupList if (use_face_metadata or groupKey is not None) else None
    #         text = labels if len(labels) > 0 else ""

    #         if material == "default":
    #             lighting = {"facenormalsepsilon": 0}
    #         else:
    #             lighting = dict(
    #                 ambient=ambient,
    #                 diffuse=diffuse,
    #                 specular=specular,
    #                 roughness=roughness,
    #             )

    #         return go.Mesh3d(
    #             x=x,
    #             y=y,
    #             z=z,
    #             i=i,
    #             j=j,
    #             k=k,
    #             name=legendLabel,
    #             showlegend=showLegend,
    #             legendgroup=legendGroup,
    #             legendrank=legendRank,
    #             color=base_color,
    #             facecolor=facecolor,
    #             colorscale=Plotly.ColorScale(colorScale),
    #             cmin=0,
    #             cmax=1,
    #             intensity=intensities,
    #             opacity=opacity,
    #             hoverinfo="text",
    #             text=text,
    #             hovertext=text,
    #             showscale=False,
    #             flatshading=flatShading,
    #             lighting=lighting,
    #         )

    #     # -------------------------------------------------------------------------
    #     # Conservative face mesh extraction
    #     # -------------------------------------------------------------------------

    #     def _mesh_from_faces_fast(tp_faces, mantissa=6, tolerance=0.0001, silent=False):
    #         """
    #         Builds Plotly-ready vertices/faces from Topologic faces.

    #         Fast path:
    #             - boundary-ordered triangles
    #             - boundary-ordered convex quads

    #         Fallback:
    #             - Face.Triangulate for n-gons, concave faces, faces with holes,
    #             malformed faces, or anything not confidently handled by the fast
    #             path.

    #         This keeps most of the speed benefit by avoiding Cluster.ByTopologies
    #         and Topology.Geometry on generated triangles.
    #         """
    #         vertices = []
    #         faces = []
    #         dictionaries = []
    #         vertex_map = {}

    #         def add_vertex(v):
    #             key = _point_key_from_vertex(v)

    #             if key is None:
    #                 return None

    #             if key in vertex_map:
    #                 return vertex_map[key]

    #             idx = len(vertices)
    #             vertex_map[key] = idx
    #             vertices.append([key[0], key[1], key[2]])
    #             return idx

    #         def add_triangle_from_vertices(tri_vertices, source_dictionary):
    #             if not isinstance(tri_vertices, list) or len(tri_vertices) < 3:
    #                 return

    #             indices = [add_vertex(v) for v in tri_vertices]

    #             if any(idx is None for idx in indices):
    #                 return

    #             indices = _clean_polygon_indices(indices)

    #             if len(indices) != 3:
    #                 tris = _safe_direct_triangles(indices, vertices, tolerance=tolerance)
    #                 if not tris:
    #                     return
    #             else:
    #                 tris = [indices]

    #             tol2 = tolerance * tolerance

    #             for tri in tris:
    #                 if len(set(tri)) != 3:
    #                     continue

    #                 if _triangle_area_squared_from_indices(vertices, tri) <= tol2:
    #                     continue

    #                 faces.append(tri)
    #                 dictionaries.append(source_dictionary)

    #         for tp_face in tp_faces:
    #             d = _topology_dictionary(tp_face)

    #             use_fallback = _face_has_internal_boundaries(tp_face)

    #             if not use_fallback:
    #                 ordered_vertices = _face_external_vertices_ordered(tp_face)
    #                 indices = [add_vertex(v) for v in ordered_vertices]

    #                 if not any(idx is None for idx in indices):
    #                     direct_tris = _safe_direct_triangles(indices, vertices, tolerance=tolerance)

    #                     if direct_tris:
    #                         for tri in direct_tris:
    #                             faces.append(tri)
    #                             dictionaries.append(d)
    #                         continue

    #             # Fallback path for anything not safely handled above.
    #             try:
    #                 triangles = Face.Triangulate(tp_face, tolerance=tolerance, silent=True)
    #             except Exception as e:
    #                 if not silent:
    #                     print("Plotly.DataByTopology - Warning: Face triangulation failed. Skipping face.")
    #                     print("Error:", e)
    #                 continue

    #             if not isinstance(triangles, list):
    #                 continue

    #             for tri in triangles:
    #                 try:
    #                     tri_vertices = Topology.Vertices(tri, silent=True)
    #                 except TypeError:
    #                     try:
    #                         tri_vertices = Topology.Vertices(tri)
    #                     except Exception:
    #                         tri_vertices = []
    #                 except Exception:
    #                     tri_vertices = []

    #                 add_triangle_from_vertices(tri_vertices, d)

    #         return vertices, faces, dictionaries

    #     # -------------------------------------------------------------------------
    #     # Start processing
    #     # -------------------------------------------------------------------------

    #     data = []

    #     if not isinstance(colorScale, str):
    #         colorScale = "viridis"

    #     if isinstance(intensities, list) and len(intensities) == 0:
    #         intensities = None

    #     topology_type = Topology.Type(topology)
    #     vertex_type = Topology.TypeID("Vertex")
    #     edge_type = Topology.TypeID("Edge")
    #     face_type = Topology.TypeID("Face")

    #     # -------------------------------------------------------------------------
    #     # Vertex data
    #     # -------------------------------------------------------------------------

    #     intensityList = None
    #     tp_vertices = []

    #     needs_vertices = bool(showVertices or intensityKey is not None)

    #     if needs_vertices:
    #         if topology_type == vertex_type:
    #             tp_vertices = [topology]
    #         else:
    #             try:
    #                 tp_vertices = Topology.Vertices(topology, silent=True)
    #             except TypeError:
    #                 try:
    #                     tp_vertices = Topology.Vertices(topology)
    #                 except Exception:
    #                     tp_vertices = []
    #             except Exception:
    #                 tp_vertices = []

    #         if tp_vertices is None:
    #             tp_vertices = []

    #     if len(tp_vertices) > 0:
    #         vertices = []
    #         v_dictionaries = []
    #         alt_intensities = []
    #         v_list = []

    #         if intensityKey is not None:
    #             for tp_v in tp_vertices:
    #                 c = _vertex_coordinates(tp_v)
    #                 if c is not None:
    #                     vertices.append(c)

    #                 d = _topology_dictionary(tp_v)
    #                 v = _dict_value(d, intensityKey, 0)

    #                 try:
    #                     v = float(v)
    #                 except Exception:
    #                     v = 0

    #                 alt_intensities.append(v)
    #                 v_list.append(v)

    #             alt_intensities = list(set(alt_intensities))
    #             alt_intensities.sort()

    #             if isinstance(intensities, list) and len(intensities) > 0:
    #                 alt_intensities = intensities

    #             if len(alt_intensities) > 0:
    #                 min_i = min(alt_intensities)
    #                 max_i = max(alt_intensities)
    #                 intensityList = []

    #                 for v in v_list:
    #                     ci = _closest_index(v, alt_intensities)
    #                     value = (
    #                         intensities[ci]
    #                         if isinstance(intensities, list) and len(intensities) > ci
    #                         else alt_intensities[ci]
    #                     )

    #                     if (max_i - min_i) == 0:
    #                         value = 0
    #                     else:
    #                         value = (value - min_i) / (max_i - min_i)

    #                     intensityList.append(value)

    #                 if all(x == 0 for x in intensityList):
    #                     intensityList = None

    #         if showVertices:
    #             if len(vertices) == 0:
    #                 for tp_v in tp_vertices:
    #                     if (
    #                         vertexColorKey is not None or
    #                         vertexSizeKey is not None or
    #                         vertexBorderColorKey is not None or
    #                         vertexBorderWidthKey is not None or
    #                         vertexLabelKey is not None or
    #                         vertexGroupKey is not None
    #                     ):
    #                         v_dictionaries.append(_topology_dictionary(tp_v))

    #                     c = _vertex_coordinates(tp_v)
    #                     if c is not None:
    #                         vertices.append(c)

    #             if len(vertices) > 0:
    #                 data.extend(
    #                     Plotly.vertexData(
    #                         vertices,
    #                         dictionaries=v_dictionaries,
    #                         color=vertexColor,
    #                         colorKey=vertexColorKey,
    #                         size=vertexSize,
    #                         sizeKey=vertexSizeKey,
    #                         borderColor=vertexBorderColor,
    #                         borderWidth=vertexBorderWidth,
    #                         borderColorKey=vertexBorderColorKey,
    #                         borderWidthKey=vertexBorderWidthKey,
    #                         labelKey=vertexLabelKey,
    #                         showVertexLabel=showVertexLabel,
    #                         vertexLabelFontSize=vertexLabelFontSize,
    #                         groupKey=vertexGroupKey,
    #                         minGroup=vertexMinGroup,
    #                         maxGroup=vertexMaxGroup,
    #                         groups=vertexGroups,
    #                         legendLabel=vertexLegendLabel,
    #                         legendGroup=vertexLegendGroup,
    #                         legendRank=vertexLegendRank,
    #                         showLegend=showVertexLegend,
    #                         colorScale=colorScale,
    #                     )
    #                 )

    #     # -------------------------------------------------------------------------
    #     # Edge data
    #     # -------------------------------------------------------------------------

    #     if showEdges and topology_type > vertex_type:
    #         if topology_type == edge_type:
    #             tp_edges = [topology]
    #         else:
    #             try:
    #                 tp_edges = Topology.Edges(topology, silent=True)
    #             except TypeError:
    #                 try:
    #                     tp_edges = Topology.Edges(topology)
    #                 except Exception:
    #                     tp_edges = []
    #             except Exception:
    #                 tp_edges = []

    #         if tp_edges is None:
    #             tp_edges = []

    #         if len(tp_edges) > 0:
    #             e_dictionaries = []

    #             if (
    #                 edgeColorKey is not None or
    #                 edgeWidthKey is not None or
    #                 edgeLabelKey is not None or
    #                 edgeGroupKey is not None or
    #                 edgeDashKey is not None or
    #                 arrowSizeKey is not None
    #             ):
    #                 for tp_edge in tp_edges:
    #                     e_dictionaries.append(_topology_dictionary(tp_edge))

    #             try:
    #                 e_cluster = Cluster.ByTopologies(tp_edges)
    #                 geo = Topology.Geometry(e_cluster, mantissa=mantissa)

    #                 e_vertices = geo.get("vertices", [])
    #                 e_edges = geo.get("edges", [])

    #                 if len(e_edges) > 0:
    #                     data.extend(
    #                         Plotly.edgeData(
    #                             e_vertices,
    #                             e_edges,
    #                             dictionaries=e_dictionaries,
    #                             color=edgeColor,
    #                             colorKey=edgeColorKey,
    #                             width=edgeWidth,
    #                             widthKey=edgeWidthKey,
    #                             dash=edgeDash,
    #                             dashKey=edgeDashKey,
    #                             directed=directed,
    #                             arrowSize=arrowSize,
    #                             arrowSizeKey=arrowSizeKey,
    #                             labelKey=edgeLabelKey,
    #                             showEdgeLabel=showEdgeLabel,
    #                             groupKey=edgeGroupKey,
    #                             minGroup=edgeMinGroup,
    #                             maxGroup=edgeMaxGroup,
    #                             groups=edgeGroups,
    #                             legendLabel=edgeLegendLabel,
    #                             legendGroup=edgeLegendGroup,
    #                             legendRank=edgeLegendRank,
    #                             showLegend=showEdgeLegend,
    #                             colorScale=colorScale,
    #                         )
    #                     )
    #             except Exception as e:
    #                 if not silent:
    #                     print("Plotly.DataByTopology - Warning: Could not create edge data. Skipping edges.")
    #                     print("Error:", e)

    #     # -------------------------------------------------------------------------
    #     # Face data
    #     # -------------------------------------------------------------------------

    #     if showFaces and topology_type >= face_type:
    #         d_topology = _topology_dictionary(topology)

    #         if faceColorKey is not None:
    #             faceColor = _dict_value(d_topology, faceColorKey, faceColor)

    #         if faceOpacityKey is not None:
    #             d_opacity = _dict_value(d_topology, faceOpacityKey, None)
    #             if isinstance(d_opacity, (int, float)) and 0 <= d_opacity <= 1:
    #                 faceOpacity = d_opacity

    #         if materialKey is not None:
    #             d_material = _dict_value(d_topology, materialKey, None)
    #             if isinstance(d_material, str) and d_material.lower() in materials:
    #                 material = d_material.lower()

    #         if material is not None and isinstance(material, str):
    #             material = material.lower()

    #         if material not in materials:
    #             material = "plastic"

    #         if ambientKey is not None:
    #             d_ambient = _dict_value(d_topology, ambientKey, None)
    #             if isinstance(d_ambient, (int, float)) and 0 <= d_ambient <= 1:
    #                 ambient = d_ambient

    #         if diffuseKey is not None:
    #             d_diffuse = _dict_value(d_topology, diffuseKey, None)
    #             if isinstance(d_diffuse, (int, float)) and 0 <= d_diffuse <= 1:
    #                 diffuse = d_diffuse

    #         if specularKey is not None:
    #             d_specular = _dict_value(d_topology, specularKey, None)
    #             if isinstance(d_specular, (int, float)) and 0 <= d_specular <= 1:
    #                 specular = d_specular

    #         if roughnessKey is not None:
    #             d_roughness = _dict_value(d_topology, roughnessKey, None)
    #             if isinstance(d_roughness, (int, float)) and 0 <= d_roughness <= 1:
    #                 roughness = d_roughness

    #         if ambient is None:
    #             ambient = materials[material]["ambient"]
    #         if diffuse is None:
    #             diffuse = materials[material]["diffuse"]
    #         if specular is None:
    #             specular = materials[material]["specular"]
    #         if roughness is None:
    #             roughness = materials[material]["roughness"]

    #         if Topology.IsInstance(topology, "Face"):
    #             tp_faces = [topology]
    #         else:
    #             try:
    #                 tp_faces = Topology.Faces(topology, silent=True)
    #             except TypeError:
    #                 try:
    #                     tp_faces = Topology.Faces(topology)
    #                 except Exception:
    #                     tp_faces = []
    #             except Exception:
    #                 tp_faces = []

    #         if tp_faces is None:
    #             tp_faces = []

    #         if len(tp_faces) > 0:
    #             f_vertices, f_faces, f_dictionaries = _mesh_from_faces_fast(
    #                 tp_faces,
    #                 mantissa=mantissa,
    #                 tolerance=tolerance,
    #                 silent=silent,
    #             )

    #             if len(f_faces) > 0:
    #                 f_data = faceData(
    #                     f_vertices,
    #                     f_faces,
    #                     dictionaries=f_dictionaries,
    #                     color=faceColor,
    #                     colorKey=faceColorKey,
    #                     opacity=faceOpacity,
    #                     opacityKey=faceOpacityKey,
    #                     ambient=ambient,
    #                     diffuse=diffuse,
    #                     specular=specular,
    #                     roughness=roughness,
    #                     labelKey=faceLabelKey,
    #                     groupKey=faceGroupKey,
    #                     minGroup=faceMinGroup,
    #                     maxGroup=faceMaxGroup,
    #                     groups=faceGroups,
    #                     legendLabel=faceLegendLabel,
    #                     legendGroup=faceLegendGroup,
    #                     legendRank=faceLegendRank,
    #                     showLegend=showFaceLegend,
    #                     intensities=None,
    #                     colorScale=colorScale,
    #                 )

    #                 if f_data is not None:
    #                     data.append(f_data)

    #     return data

    # @staticmethod
    # def DataByTopolog_orig(topology,
    #                    showVertices=True,
    #                    vertexSize=2.8,
    #                    vertexSizeKey=None,
    #                    vertexColor="black",
    #                    vertexColorKey=None,
    #                    vertexLabelKey=None,
    #                    vertexBorderColor: str = "black",
    #                    vertexBorderWidth: float = 0,
    #                    vertexBorderColorKey: str = None,
    #                    vertexBorderWidthKey: float = None,
    #                    showVertexLabel=False,
    #                    vertexLabelFontSize = 5,
    #                    vertexGroupKey=None,
    #                    vertexGroups=[], 
    #                    vertexMinGroup=None,
    #                    vertexMaxGroup=None, 
    #                    showVertexLegend=False,
    #                    vertexLegendLabel="Topology Vertices",
    #                    vertexLegendRank=1,
    #                    vertexLegendGroup=1,
    #                    directed=False,
    #                    arrowSize=0.1,
    #                    arrowSizeKey=None,
    #                    showEdges=True,
    #                    edgeWidth=1,
    #                    edgeWidthKey=None,
    #                    edgeColor="black",
    #                    edgeColorKey=None,
    #                    edgeDash=False,
    #                    edgeDashKey=None,
    #                    edgeLabelKey=None,
    #                    showEdgeLabel=False,
    #                    edgeGroupKey=None,
    #                    edgeGroups=[], 
    #                    edgeMinGroup=None,
    #                    edgeMaxGroup=None, 
    #                    showEdgeLegend=False,
    #                    edgeLegendLabel="Topology Edges",
    #                    edgeLegendRank=2, 
    #                    edgeLegendGroup=2,
    #                    showFaces=True,
    #                    faceOpacity=0.5,
    #                    faceOpacityKey=None,
    #                    faceColor="#FAFAFA",
    #                    faceColorKey=None,
    #                    faceLabelKey=None,
    #                    faceGroupKey=None,
    #                    faceGroups=[], 
    #                    faceMinGroup=None,
    #                    faceMaxGroup=None, 
    #                    showFaceLegend=False,
    #                    faceLegendLabel="Topology Faces",
    #                    faceLegendRank=3,
    #                    faceLegendGroup=3, 
    #                    intensityKey=None,
    #                    intensities=[],
    #                    material = "default",
    #                    materialKey=None,
    #                    flatShading = True,
    #                    ambient = None,
    #                    ambientKey=None,
    #                    diffuse = None,
    #                    diffuseKey=None,
    #                    specular = None,
    #                    specularKey=None,
    #                    roughness = None,
    #                    roughnessKey=None,
    #                    colorScale="viridis",
    #                    mantissa=6,
    #                    tolerance=0.0001,
    #                    silent=False):
    #     """
    #     Creates plotly face, edge, and vertex data.

    #     Parameters
    #     ----------
    #     topology : topologic_core.Topology
    #         The input topology. This must contain faces and or edges.

    #     showVertices : bool , optional
    #         If set to True the vertices will be drawn. Otherwise, they will not be drawn. Default is True.
    #     vertexSize : float , optional
    #         The desired size of the output vertices. Default is 1.1.
    #     vertexSizeKey : str , optional
    #         The dictionary key under which to find the vertex size.The default is None.
    #     vertexColor : str , optional
    #         The desired color of the output vertices. This can be any plotly color string and may be specified as:
    #         - A hex string (e.g. '#ff0000')
    #         - An rgb/rgba string (e.g. 'rgb(255,0,0)')
    #         - An hsl/hsla string (e.g. 'hsl(0,100%,50%)')
    #         - An hsv/hsva string (e.g. 'hsv(0,100%,100%)')
    #         - A named CSS color.
    #         The default is "black".
    #     vertexColorKey : str , optional
    #         The dictionary key under which to find the vertex color.The default is None.
    #     vertexBorderWidth : float , optional
    #         The desired width of the border of the output vertices. Default is 0.
    #     vertexBorderColor : str , optional
    #         The desired color of the border of the output vertices. This can be any plotly color string and may be specified as:
    #         - A hex string (e.g. '#ff0000')
    #         - An rgb/rgba string (e.g. 'rgb(255,0,0)')
    #         - An hsl/hsla string (e.g. 'hsl(0,100%,50%)')
    #         - An hsv/hsva string (e.g. 'hsv(0,100%,100%)')
    #         - A named CSS color.
    #         The default is "black".
    #     vertexLabelKey : str , optional
    #         The dictionary key to use to display the vertex label. Default is None.
    #     vertexLabelFontSize : int , optional
    #         The font size to use for vertex labels. Default is 5.
    #     vertexGroupKey : str , optional
    #         The dictionary key to use to display the vertex group. Default is None.
    #     vertexGroups : list , optional
    #         The list of vertex groups against which to index the color of the vertex. Default is [].
    #     vertexMinGroup : int or float , optional
    #         For numeric vertexGroups, vertexMinGroup is the desired minimum value for the scaling of colors. This should match the type of value associated with the vertexGroupKey. If set to None, it is set to the minimum value in vertexGroups. Default is None.
    #     vertexMaxGroup : int or float , optional
    #         For numeric vertexGroups, vertexMaxGroup is the desired maximum value for the scaling of colors. This should match the type of value associated with the vertexGroupKey. If set to None, it is set to the maximum value in vertexGroups. Default is None.
    #     showVertexLegend : bool, optional
    #         If set to True, the legend for the vertices of this topology is shown. Otherwise, it isn't. Default is False.
    #     vertexLegendLabel : str , optional
    #         The legend label string used to identify vertices. Default is "Topology Vertices".
    #     vertexLegendRank : int , optional
    #         The legend rank order of the vertices of this topology. Default is 1.
    #     vertexLegendGroup : int , optional
    #         The number of the vertex legend group to which the vertices of this topology belong. Default is 1.
    #     directed : bool , optional
    #         If set to True, arrowheads are drawn to show direction. Default is False.
    #     arrowSize : int, optional
    #         The desired size of arrowheads for directed graphs. Default is 0.1.
    #     arrowSizeKey: str , optional
    #         The edge dictionary key under which to find the arrowhead size. Default is None.
    #     showEdges : bool , optional
    #         If set to True the edges will be drawn. Otherwise, they will not be drawn. Default is True.
    #     edgeWidth : float , optional
    #         The desired thickness of the output edges. Default is 1.
    #     edgeWidthKey : str , optional
    #         The dictionary key under which to find the edge width.The default is None.
    #     edgeColor : str , optional
    #         The desired color of the output edges. This can be any plotly color string and may be specified as:
    #         - A hex string (e.g. '#ff0000')
    #         - An rgb/rgba string (e.g. 'rgb(255,0,0)')
    #         - An hsl/hsla string (e.g. 'hsl(0,100%,50%)')
    #         - An hsv/hsva string (e.g. 'hsv(0,100%,100%)')
    #         - A named CSS color.
    #         The default is "black".
    #     edgeColorKey : str , optional
    #         The dictionary key under which to find the edge color.The default is None.
    #     edgeDash : bool , optional
    #         If set to True, the edges are drawn as dashed lines. Default is False.
    #     edgeDashKey : str , optional
    #         The key under which to find the boolean flag to draw edges as dashed lines. Default is None.
    #     edgeLabelKey : str , optional
    #         The dictionary key to use to display the edge label. Default is None.
    #     edgeGroupKey : str , optional
    #         The dictionary key to use to display the edge group. Default is None.
    #     edgeGroups : list , optional
    #         The list of edge groups against which to index the color of the edge. Default is [].
    #     edgeMinGroup : int or float , optional
    #         For numeric edgeGroups, edgeMinGroup is the desired minimum value for the scaling of colors. This should match the type of value associated with the edgeGroupKey. If set to None, it is set to the minimum value in edgeGroups. Default is None.
    #     edgeMaxGroup : int or float , optional
    #         For numeric edgeGroups, edgeMaxGroup is the desired maximum value for the scaling of colors. This should match the type of value associated with the edgeGroupKey. If set to None, it is set to the maximum value in edgeGroups. Default is None.
    #     showEdgeLegend : bool, optional
    #         If set to True, the legend for the edges of this topology is shown. Otherwise, it isn't. Default is False.
    #     edgeLegendLabel : str , optional
    #         The legend label string used to identify edges. Default is "Topology Edges".
    #     edgeLegendRank : int , optional
    #         The legend rank order of the edges of this topology. Default is 2.
    #     edgeLegendGroup : int , optional
    #         The number of the edge legend group to which the edges of this topology belong. Default is 2.
    #     showFaces : bool , optional
    #         If set to True the faces will be drawn. Otherwise, they will not be drawn. Default is True.
    #     faceOpacity : float , optional
    #         The desired opacity of the output faces (0=transparent, 1=opaque). Default is 0.5.
    #     faceOpacityKey : str , optional
    #         The dictionary key under which to find the face opacity.The default is None.
    #     faceColor : str , optional
    #         The desired color of the output faces. This can be any plotly color string and may be specified as:
    #         - A hex string (e.g. '#ff0000')
    #         - An rgb/rgba string (e.g. 'rgb(255,0,0)')
    #         - An hsl/hsla string (e.g. 'hsl(0,100%,50%)')
    #         - An hsv/hsva string (e.g. 'hsv(0,100%,100%)')
    #         - A named CSS color.
    #         The default is "#FAFAFA".
    #     faceColorKey : str , optional
    #         The dictionary key under which to find the face color.The default is None.
    #     faceLabelKey : str , optional
    #         The dictionary key to use to display the face label. Default is None.
    #     faceGroupKey : str , optional
    #         The dictionary key to use to display the face group. Default is None.
    #     faceGroups : list , optional
    #         The list of face groups against which to index the color of the face. This can bhave numeric or string values. This should match the type of value associated with the faceGroupKey. Default is [].
    #     faceMinGroup : int or float , optional
    #         For numeric faceGroups, minGroup is the desired minimum value for the scaling of colors. This should match the type of value associated with the faceGroupKey. If set to None, it is set to the minimum value in faceGroups. Default is None.
    #     faceMaxGroup : int or float , optional
    #         For numeric faceGroups, maxGroup is the desired maximum value for the scaling of colors. This should match the type of value associated with the faceGroupKey. If set to None, it is set to the maximum value in faceGroups. Default is None.
    #     showFaceLegend : bool, optional
    #         If set to True, the legend for the faces of this topology is shown. Otherwise, it isn't. Default is False.
    #     faceLegendLabel : str , optional
    #         The legend label string used to idenitfy edges. Default is "Topology Faces".
    #     faceLegendRank : int , optional
    #         The legend rank order of the faces of this topology. Default is 3.
    #     faceLegendGroup : int , optional
    #         The number of the face legend group to which the faces of this topology belong. Default is 3.
    #     intensityKey : str, optional
    #         If not None, the dictionary of each vertex is searched for the value associated with the intensity key. This value is then used to color-code the vertex based on the colorScale. Default is None.
    #     intensities : list , optional
    #         The list of intensities against which to index the intensity of the vertex. Default is [].
    #     material : str , optional
    #         The type of object material. Supported pre-built materials are:
    #         Preset     Ambient  Diffuse  Specular  Roughness  Description
    #         --------------------------------------------------------------
    #         chalk        1.0      0.4       0.0        1.0     Very soft shading, low contrast
    #         concrete     0.85     0.75      0.05       0.9     Highly matte, micro-rough surface, minimal specular reflection
    #         eggshell     0.65     0.85      0.25       0.45    Slight sheen, soft highlights without gloss
    #         glossy       0.5      0.9       0.6        0.1     Highly polished appearance
    #         matte        0.9      0.7       0.0        1.0     Flat, non-reflective surfaces
    #         metallic     0.3      0.8       0.9        0.2     Strong, sharp reflections
    #         plastic      0.6      0.9       0.2        0.4     Soft highlights, good shape readability
    #         default      N/A      N/A       N/A        N/A     Flat shading is applied.
    #         Default is plastic.
    #     materialKey : str , optional
    #         The dictionary key under which the material string is stored. Default is None.
    #     flatShading : bool , optional
    #         If set to True, the model is rendered with flat shading with no clear light source. Default is True.
    #     ambient : float , optional
    #         Controls the strength of ambient light applied uniformly to the surface.
    #         Higher values reduce shading contrast by increasing overall brightness.
    #         Typical range is [0, 1]. This over-rides the material pre-sets. Default is 0.6.
    #     ambientKey : str , optional
    #         The dictionary key under which the ambient value (float) is stored. Default is None.
    #     diffuse : float , optional
    #         Controls the strength of diffuse (Lambertian) lighting based on the angle
    #         between the light direction and the surface normal.
    #         Higher values enhance shape perception through shading.
    #         Typical range is [0, 1]. This over-rides the material pre-sets. Default is None.
    #     diffuseKey : str , optional
    #         The dictionary key under which the diffuse value (float) is stored. Default is None.
    #     specular : float , optional
    #         Controls the intensity of specular (mirror-like) highlights on the surface.
    #         Higher values produce sharper and brighter highlights, giving a glossy appearance.
    #         Typical range is [0, 1]. This over-rides the material pre-sets. Default is None.
    #     specularKey : str , optional
    #         The dictionary key under which the specular value (float) is stored. Default is None.
    #     roughness : float , optional
    #         Controls the spread of specular highlights on the surface.
    #         Lower values result in sharp, concentrated highlights (smooth surfaces),
    #         while higher values produce broader, softer highlights (rough surfaces).
    #         Typical range is [0, 1]. This over-rides the material pre-sets. Default is None.
    #     roughnessKey : str , optional
    #         The dictionary key under which the roughness value (float) is stored. Default is None.
    #     colorScale : str , optional
    #         The desired type of plotly color scales to use (e.g. "Viridis", "Plasma"). Default is "Viridis". For a full list of names, see https://plotly.com/python/builtin-colorscales/.
    #     mantissa : int , optional
    #         The number of decimal places to round the result to. Default is 6.
    #     tolerance : float , optional
    #         The desired tolerance. Default is 0.0001.
        
    #     Returns
    #     -------
    #     list
    #         The vertex, edge, and face data list.

    #     """
    #     from topologicpy.Vertex import Vertex
    #     from topologicpy.Face import Face
    #     from topologicpy.Cluster import Cluster
    #     from topologicpy.Topology import Topology
    #     from topologicpy.Dictionary import Dictionary
    #     from topologicpy.Color import Color
    #     from topologicpy.Helper import Helper
    #     from time import time
        
    #     materials = {
    #         "chalk": {"ambient":1.0, "diffuse":0.4, "specular":0.0, "roughness":1.0},
    #         "concrete": {"ambient":0.85, "diffuse":0.75, "specular":0.05, "roughness":0.9},
    #         "eggshell": {"ambient":0.65, "diffuse":0.85, "specular":0.25, "roughness":0.45},
    #         "glossy": {"ambient":0.5, "diffuse":0.9, "specular":0.6, "roughness":0.1},
    #         "matte": {"ambient":0.9, "diffuse":0.7, "specular":0.0, "roughness":1.0},
    #         "metallic": {"ambient":0.3, "diffuse":0.8, "specular":0.9, "roughness":0.2},
    #         "plastic": {"ambient":0.6, "diffuse":0.9, "specular":0.2, "roughness":0.4},
    #         "default": {"ambient":None, "diffuse":None, "specular":None, "roughness":None}
    #     }
    #     def closest_index(input_value, values):
    #         return int(min(range(len(values)), key=lambda i: abs(values[i] - input_value)))


    #     def faceData(vertices, faces, dictionaries=None,
    #                  color="#FAFAFA",
    #                  colorKey=None,
    #                  opacity=0.5,
    #                  opacityKey=None,
    #                  ambient=0.6,
    #                  diffuse=0.9,
    #                  specular=0.2,
    #                  roughness=0.4,
    #                  labelKey=None, groupKey=None,
    #                  minGroup=None, maxGroup=None, groups=[], legendLabel="Topology Faces",
    #                  legendGroup=3, legendRank=3, showLegend=True, intensities=None, colorScale="viridis"):
    #         x = []
    #         y = []
    #         z = []
    #         for v in vertices:
    #             x.append(v[0])
    #             y.append(v[1])
    #             z.append(v[2])
    #         i = []
    #         j = []
    #         k = []
    #         labels = []
    #         groupList = []
    #         label = ""
    #         group = ""
    #         color = Color.AnyToHex(color)
    #         if colorKey or labelKey or groupKey:
    #             if groups:
    #                 if len(groups) > 0:
    #                     if type(groups[0]) == int or type(groups[0]) == float:
    #                         if not minGroup:
    #                             minGroup = min(groups)
    #                         if not maxGroup:
    #                             maxGroup = max(groups)
    #                     else:
    #                         minGroup = 0
    #                         maxGroup = len(groups) - 1
    #             else:
    #                 minGroup = 0
    #                 maxGroup = 1
    #             n = len(str(len(faces)))
    #             for m, f in enumerate(faces):
    #                 i.append(f[0])
    #                 j.append(f[1])
    #                 k.append(f[2])
    #                 label = ""
    #                 group = None
    #                 groupList.append(Color.AnyToHex(color)) # Store a default color for that face
    #                 labels.append("Face_"+str(m+1).zfill(n))
    #                 if len(dictionaries) > 0:
    #                     d = dictionaries[m]
    #                     if d:
    #                         if not colorKey == None:
    #                             d_color = Dictionary.ValueAtKey(d, key=colorKey) or color
    #                             groupList[m] = Color.AnyToHex(d_color) #Replace the default color by the dictionary color.
    #                         if not labelKey == None:
    #                             label = Dictionary.ValueAtKey(d, key=labelKey)
    #                             if not label == None:
    #                                 labels[m] = str(label) # Replace the default label with the dictionary label
    #                         if not groupKey == None:
    #                             group = Dictionary.ValueAtKey(d, key=groupKey) or None
                        
    #                     if group == None:
    #                         pass # do nothing because the default color will be used.
    #                     elif type(group) == int or type(group) == float:
    #                         if group < minGroup:
    #                             group = minGroup
    #                         if group > maxGroup:
    #                             group = maxGroup
    #                         f_color = Color.ByValueInRange(group, minValue=minGroup, maxValue=maxGroup, colorScale=colorScale)
    #                         groupList[m] = Color.AnyToHex(f_color) # Replace the default color by the group value.
    #                     else:
    #                         f_color = Color.ByValueInRange(groups.index(group), minValue=minGroup, maxValue=maxGroup, colorScale=colorScale)
    #                         groupList[m] = Color.AnyToHex(f_color)
    #         else:
    #             for f in faces:
    #                 i.append(f[0])
    #                 j.append(f[1])
    #                 k.append(f[2])

    #         if len(groupList) == 0:
    #             groupList = None
    #         if len(labels) == 0:
    #             labels = ""
    #         if material == "default":
    #             lighting = {"facenormalsepsilon": 0}
    #         else:
    #             lighting = dict(ambient=ambient, diffuse=diffuse, specular=specular, roughness=roughness)
    #         fData = go.Mesh3d(
    #                 x = x,
    #                 y = y,
    #                 z = z,
    #                 i = i,
    #                 j = j,
    #                 k = k,
    #                 name = legendLabel,
    #                 showlegend = showLegend,
    #                 legendgroup = legendGroup,
    #                 legendrank = legendRank,
    #                 color = color,
    #                 facecolor = groupList,
    #                 colorscale = Plotly.ColorScale(colorScale),
    #                 cmin = 0,
    #                 cmax = 1,
    #                 intensity = intensities,
    #                 opacity = opacity,
    #                 hoverinfo = 'text',
    #                 text = labels,
    #                 hovertext = labels,
    #                 showscale = False,
    #                 flatshading = flatShading,
    #                 lighting = lighting
    #             )
    #         return fData

    #     if not Topology.IsInstance(topology, "Topology"):
    #         return None
    
    #     intensityList = []
    #     alt_intensities = []
    #     data = []
    #     v_list = []
        
    #     if not isinstance(colorScale, str):
    #         colorScale = "viridis"
    #     if Topology.Type(topology) == Topology.TypeID("Vertex"):
    #         tp_vertices = [topology]
    #     else:
    #         tp_vertices = Topology.Vertices(topology, silent=True)
        
    #     if isinstance(intensities, list):
    #         if len(intensities) == 0:
    #             intensities = None
    
    #     if not (tp_vertices == None or tp_vertices == []):
    #         vertices = []
    #         v_dictionaries = []
    #         intensityList = []
            
    #         if intensityKey:
    #             for i, tp_v in enumerate(tp_vertices):
    #                 vertices.append([Vertex.X(tp_v, mantissa=mantissa), Vertex.Y(tp_v, mantissa=mantissa), Vertex.Z(tp_v, mantissa=mantissa)])
    #                 d = Topology.Dictionary(tp_v)
    #                 if d:
    #                     v = Dictionary.ValueAtKey(d, key=intensityKey)
    #                     if not v == None:
    #                         alt_intensities.append(v)
    #                         v_list.append(v)
    #                     else:
    #                         alt_intensities.append(0)
    #                         v_list.append(0)
    #                 else:
    #                     alt_intensities.append(0)
    #                     v_list.append(0)
    #             alt_intensities = list(set(alt_intensities))
    #             alt_intensities.sort()
    #             if isinstance(intensities, list):
    #                 if len(intensities) > 0:
    #                     alt_intensities = intensities
    #             min_i = min(alt_intensities)
    #             max_i = max(alt_intensities)
    #             for i, tp_v in enumerate(tp_vertices):
    #                 v = v_list[i]      
    #                 ci = closest_index(v_list[i], alt_intensities)
    #                 value = (intensities[ci] if isinstance(intensities, list) and len(intensities) > ci else alt_intensities[ci])
    #                 if (max_i - min_i) == 0:
    #                     value = 0
    #                 else:
    #                     value = (value - min_i)/(max_i - min_i)
    #                 intensityList.append(value)
    #         if all(x == 0 for x in intensityList):
    #             intensityList = None
    #         if showVertices:
    #             if len(vertices) == 0:
    #                 for i, tp_v in enumerate(tp_vertices):
    #                     if vertexColorKey or vertexSizeKey or vertexBorderColorKey or vertexBorderWidthKey or vertexLabelKey or vertexGroupKey:
    #                         d = Topology.Dictionary(tp_v)
    #                         v_dictionaries.append(d)
    #                     vertices.append([Vertex.X(tp_v, mantissa=mantissa), Vertex.Y(tp_v, mantissa=mantissa), Vertex.Z(tp_v, mantissa=mantissa)])
    #             data.extend(Plotly.vertexData(vertices,
    #                                           dictionaries=v_dictionaries,
    #                                           color=vertexColor,
    #                                           colorKey=vertexColorKey,
    #                                           size=vertexSize,
    #                                           sizeKey=vertexSizeKey,
    #                                           borderColor=vertexBorderColor,
    #                                           borderWidth=vertexBorderWidth,
    #                                           borderColorKey=vertexBorderColorKey,
    #                                           borderWidthKey=vertexBorderWidthKey,
    #                                           labelKey=vertexLabelKey,
    #                                           showVertexLabel=showVertexLabel,
    #                                           vertexLabelFontSize=vertexLabelFontSize,
    #                                           groupKey=vertexGroupKey,
    #                                           minGroup=vertexMinGroup,
    #                                           maxGroup=vertexMaxGroup,
    #                                           groups=vertexGroups,
    #                                           legendLabel=vertexLegendLabel,
    #                                           legendGroup=vertexLegendGroup,
    #                                           legendRank=vertexLegendRank,
    #                                           showLegend=showVertexLegend,
    #                                           colorScale=colorScale))
            
    #     if showEdges and Topology.Type(topology) > Topology.TypeID("Vertex"):
    #         if Topology.Type(topology) == Topology.TypeID("Edge"):
    #             tp_edges = [topology]
    #         else:
    #             tp_edges = Topology.Edges(topology)
    #         if not (tp_edges == None or tp_edges == []):
    #             e_dictionaries = []
    #             if edgeColorKey or edgeWidthKey or edgeLabelKey or edgeGroupKey:
    #                 for tp_edge in tp_edges:
    #                     e_dictionaries.append(Topology.Dictionary(tp_edge))
                        
    #             e_cluster = Cluster.ByTopologies(tp_edges)
    #             geo = Topology.Geometry(e_cluster, mantissa=mantissa)
    #             vertices = geo['vertices']
    #             edges = geo['edges']
    #             if len(edges) > 0:
    #                 data.extend(Plotly.edgeData(vertices, edges, dictionaries=e_dictionaries, color=edgeColor, colorKey=edgeColorKey, width=edgeWidth, widthKey=edgeWidthKey, dash=edgeDash, dashKey=edgeDashKey, directed=directed, arrowSize=arrowSize, arrowSizeKey=arrowSizeKey, labelKey=edgeLabelKey, showEdgeLabel=showEdgeLabel, groupKey=edgeGroupKey, minGroup=edgeMinGroup, maxGroup=edgeMaxGroup, groups=edgeGroups, legendLabel=edgeLegendLabel, legendGroup=edgeLegendGroup, legendRank=edgeLegendRank, showLegend=showEdgeLegend, colorScale=colorScale))
        
    #     if showFaces and Topology.Type(topology) >= Topology.TypeID("Face"):
    #         d = Topology.Dictionary(topology)
    #         if not faceColorKey == None:
    #             faceColor = Dictionary.ValueAtKey(d, faceColorKey, faceColor)
    #         if not faceOpacityKey == None:
    #             d_opacity = Dictionary.ValueAtKey(d, key=faceOpacityKey)
    #             if not d_opacity == None:
    #                 if 0 <= d_opacity <= 1:
    #                     faceOpacity = d_opacity

    #         if not materialKey == None:
    #             d_material = Dictionary.ValueAtKey(d, key=materialKey)
    #             if not d_material == None and isinstance(d_material, str):
    #                 if d_material.lower() in list(materials.keys()):
    #                     material = d_material
    #         if not material == None and isinstance(material, str):
    #             material = material.lower()
    #         if not material in list(materials.keys()):
    #             material = "plastic"
    #         if not ambientKey == None:
    #             d_ambient = Dictionary.ValueAtKey(d, key=ambientKey)
    #             if not d_ambient == None:
    #                 if 0 <= d_ambient <= 1:
    #                     ambient = d_ambient
    #         if not diffuseKey == None:
    #             d_diffuse = Dictionary.ValueAtKey(d, key=diffuseKey)
    #             if not d_diffuse == None:
    #                 if 0 <= d_diffuse <= 1:
    #                     diffuse = d_diffuse
    #         if not specularKey == None:
    #             d_specular = Dictionary.ValueAtKey(d, key=specularKey)
    #             if not d_specular == None:
    #                 if 0 <= d_specular <= 1:
    #                     specular = d_specular
    #         if not roughnessKey == None:
    #             d_roughness = Dictionary.ValueAtKey(d, key=roughnessKey)
    #             if not d_roughness == None:
    #                 if 0 <= d_roughness <= 1:
    #                     roughness = d_roughness
    #         if ambient == None:
    #             ambient = materials[material]['ambient']
    #         if diffuse == None:
    #             diffuse = materials[material]['diffuse']
    #         if specular == None:
    #             specular = materials[material]['specular']
    #         if roughness == None:
    #             roughness = materials[material]['roughness']
    #         if Topology.IsInstance(topology, "Face"):
    #             tp_faces = [topology]
    #         else:
    #             tp_faces = Topology.Faces(topology)
    #         if not(tp_faces == None or tp_faces == []):
    #             f_dictionaries = []
    #             all_triangles = []
    #             for tp_face in tp_faces:
    #                 triangles = Face.Triangulate(tp_face, tolerance=tolerance, silent=silent)
    #                 if isinstance(triangles, list):
    #                     for tri in triangles:
    #                         d = Topology.Dictionary(tp_face)
    #                         f_dictionaries.append(d)
    #                         if d:
    #                             tri = Topology.SetDictionary(tri, d, silent=True)
    #                         all_triangles.append(tri)
    #             if len(all_triangles) > 0:
    #                 f_cluster = Cluster.ByTopologies(all_triangles)
    #                 geo = Topology.Geometry(f_cluster, mantissa=mantissa)
    #                 vertices = geo['vertices']
    #                 faces = geo['faces']
    #                 if len(faces) > 0:
    #                     data.append(faceData(vertices, faces, dictionaries=f_dictionaries, color=faceColor, colorKey=faceColorKey, opacity=faceOpacity, opacityKey=faceOpacityKey,
    #                                          ambient=ambient, diffuse=diffuse, specular=specular, roughness=roughness,
    #                                          labelKey=faceLabelKey, groupKey=faceGroupKey, minGroup=faceMinGroup, maxGroup=faceMaxGroup, groups=faceGroups, legendLabel=faceLegendLabel, legendGroup=faceLegendGroup, legendRank=faceLegendRank, showLegend=showFaceLegend, intensities=intensityList, colorScale=colorScale))
    #     return data

    @staticmethod
    def FigureByConfusionMatrix(matrix,
            categories=None,
            minValue=None,
            maxValue=None,
            title="Confusion Matrix",
            xTitle = "Actual Categories",
            yTitle = "Predicted Categories",
            width=950,
            height=500,
            showScale = True,
            colorScale='viridis',
            colorSamples=10,
            backgroundColor='rgba(0,0,0,0)',
            marginLeft=0,
            marginRight=0,
            marginTop=40,
            marginBottom=0,
            baseFontSize = 16,
            tickFontSize = 14,
            titleFontSize = 22,
            axisTitleFontSize = 16,
            annotationFontSize = 18,
            grayScale = False):
        """
        Returns a Plotly Figure of the input confusion matrix. Actual categories are displayed on the X-Axis,
        Predicted categories are displayed on the Y-Axis.

        Parameters
        ----------
        matrix : list or numpy.array
            The matrix to display.
        categories : list
            The list of categories to use on the X and Y axes.
        minValue : float , optional
            The desired minimum value to use for the color scale. If set to None, the minimum value found in the input matrix will be used.
        maxValue : float , optional
            The desired maximum value to use for the color scale. If set to None, the maximum value found in the input matrix will be used.
        title : str , optional
            The desired title to display. Default is "Confusion Matrix".
        xTitle : str , optional
            The desired X-axis title to display. Default is "Actual Categories".
        yTitle : str , optional
            The desired Y-axis title to display. Default is "Predicted Categories".
        width : int , optional
            The desired width of the figure. Default is 950.
        height : int , optional
            The desired height of the figure. Default is 500.
        showScale : bool , optional
            If set to True, a color scale is shown on the right side of the figure. Default is True.
        colorScale : str , optional
            The desired type of plotly color scales to use (e.g. "Viridis", "Plasma"). Default is "Viridis".
        colorSamples : int , optional
            The number of discrete color samples to use for displaying the data. Default is 10.
        backgroundColor : list or str , optional
            The desired background color (see docstring above). Default is transparent.
        marginLeft, marginRight, marginTop, marginBottom : int , optional
            Plot margins in pixels.
        baseFontSize : int , optional
            The base font size. Default is 16.
        tickFontSize : int , optional
            The tick font size. Default is 14.
        titleFontSize : int , optional
            The title font size. Default is 22.
        axisTitleFontSize : int , optional
            The axis title font size. Default is 16.
        annotationFontSize : int , optional
            The annotation font size. Default is 18.
        grayScale : bool , optional
            If set to True, the figure is rendered in grayscale. Default is False.

        Returns
        -------
        plotly.graph_objects.Figure
            The created plotly figure.
        """
        import warnings
        import numpy as np

        # Local imports (TopologicPy style)
        from topologicpy.Color import Color

        # Ensure Plotly class is accessible in this scope
        # (This method lives inside topologicpy.Plotly.Plotly)
        try:
            Plotly  # noqa: B018
        except NameError:
            # Fallback import if called from elsewhere
            from topologicpy.Plotly import Plotly as Plotly  # type: ignore

        # --- Validate matrix
        if not isinstance(matrix, (list, np.ndarray)):
            warnings.warn("Plotly.FigureByConfusionMatrix - Error: The input matrix is not a list or numpy array. Returning None.")
            return None

        m = np.array(matrix)
        if m.ndim != 2:
            warnings.warn("Plotly.FigureByConfusionMatrix - Error: The input matrix is not 2D. Returning None.")
            return None

        n_rows, n_cols = int(m.shape[0]), int(m.shape[1])

        # --- Defensive categories handling (avoid mutable-default pitfalls + mismatches)
        cats = list(categories) if categories is not None else []
        if len(cats) == 0:
            # Default category names if none provided
            cats = [str(i) for i in range(max(n_rows, n_cols))]
        else:
            cats = [str(c) for c in cats]

        # Confusion matrices should be square; if not, handle gracefully.
        # Make sure we have at least max(n_rows, n_cols) labels.
        needed = max(n_rows, n_cols)
        if len(cats) < needed:
            cats = cats + [str(i) for i in range(len(cats), needed)]
        elif len(cats) > needed:
            cats = cats[:needed]

        # --- Derive min/max if needed
        if minValue is None:
            minValue = float(np.nanmin(m)) if m.size else 0.0
        if maxValue is None:
            maxValue = float(np.nanmax(m)) if m.size else 1.0

        # --- Build the figure using existing robust matrix plotter
        figure = Plotly.FigureByMatrix(
            m.tolist(),
            xCategories=cats[:n_cols],
            minValue=minValue,
            maxValue=maxValue,
            title=title,
            xTitle=xTitle,
            yTitle=yTitle,
            width=width,
            height=height,
            showScale=showScale,
            colorScale=Plotly.ColorScale(colorScale),
            colorSamples=colorSamples,
            backgroundColor=Color.AnyToHex(backgroundColor),
            marginLeft=marginLeft,
            marginRight=marginRight,
            marginTop=marginTop,
            marginBottom=marginBottom,
            baseFontSize = baseFontSize,
            tickFontSize = tickFontSize,
            titleFontSize = titleFontSize,
            axisTitleFontSize = axisTitleFontSize,
            annotationFontSize = annotationFontSize,
            grayscale = grayScale
        )

        # --- Enforce correct y-axis order (confusion matrix convention)
        figure.update_layout(yaxis={"autorange": "reversed"})

        # ------------------------------------------------------------------
        # Improve size + clarity (ticks, titles, annotations, colorbar)
        # ------------------------------------------------------------------
        # Global font sizing
        base_font = baseFontSize
        tick_font = tickFontSize
        title_font = titleFontSize
        axis_title_font = axisTitleFontSize
        annot_font = annotationFontSize

        # If many categories, rotate x tick labels for readability
        rotate_x = 0
        if len(cats) >= 8:
            rotate_x = 45
        if len(cats) >= 16:
            rotate_x = 60

        figure.update_layout(
            template="plotly_white",
            font=dict(size=base_font),
            title=dict(font=dict(size=title_font)),
        )

        figure.update_xaxes(
            tickfont=dict(size=tick_font),
            title_font=dict(size=axis_title_font),
            tickangle=rotate_x,
            tickmode="array",
            tickvals=list(range(n_cols)),
            ticktext=cats[:n_cols]
        )
        figure.update_yaxes(
            tickfont=dict(size=tick_font),
            title_font=dict(size=axis_title_font),
            tickmode="array",
            tickvals=list(range(n_rows)),
            ticktext=cats[:n_rows]
        )

        # Colorbar text sizing (if a heatmap with a colorbar exists)
        if getattr(figure, "data", None):
            for tr in figure.data:
                if hasattr(tr, "colorbar") and tr.colorbar is not None:
                    tr.colorbar.tickfont = dict(size=tick_font)
                    tr.colorbar.title = dict(font=dict(size=axis_title_font))

        # Increase annotation font size if FigureByMatrix generated annotations
        if hasattr(figure.layout, "annotations") and figure.layout.annotations:
            new_anns = []
            for a in figure.layout.annotations:
                a = a.to_plotly_json() if hasattr(a, "to_plotly_json") else dict(a)
                a_font = a.get("font", {}) or {}
                a_font["size"] = max(int(a_font.get("size", annot_font)), annot_font)
                a["font"] = a_font
                new_anns.append(a)
            figure.update_layout(annotations=new_anns)

        return figure
    
    @staticmethod
    def FigureByMatrix(matrix,
            xCategories=None,
            yCategories=None,
            minValue=None,
            maxValue=None,
            title="Matrix",
            xTitle="X Axis",
            yTitle="Y Axis",
            width=950,
            height=950,
            showScale=False,
            colorScale="gray",
            colorSamples=10,
            backgroundColor="rgba(0,0,0,0)",
            marginLeft=0,
            marginRight=0,
            marginTop=40,
            marginBottom=0,
            baseFontSize=16,
            tickFontSize=14,
            titleFontSize=22,
            axisTitleFontSize=16,
            annotationFontSize=18,
            grayscale=False,          # <-- grayscaleinput flag (used below)
            mantissa: int = 6):
        """
        Returns a Plotly Figure of the input matrix.

        Notes
        -----
        - Plots matrix values as provided (no implicit normalization).
        - If `grayscale` is True, the figure becomes publication-friendly:
        white background, black axis lines/ticks, grayscale colorscale, and
        annotation contrast tuned for grayscale.
        """
        import os
        import warnings

        import plotly.graph_objects as go
        import plotly.express as px
        from topologicpy.Color import Color

        try:
            import numpy as np
        except Exception:
            warnings.warn("Plotly.FigureByMatrix - Error: Could not import numpy. Please install numpy manually. Returning None.")
            return None

        try:
            Plotly  # noqa: B018
        except NameError:
            from topologicpy.Plotly import Plotly as Plotly  # type: ignore

        if not isinstance(matrix, (list, np.ndarray)):
            warnings.warn("Plotly.FigureByMatrix - Error: The input matrix is not a list or numpy array. Returning None.")
            return None

        m = np.array(matrix)
        if m.ndim != 2:
            warnings.warn("Plotly.FigureByMatrix - Error: The input matrix is not 2D. Returning None.")
            return None

        n_rows, n_cols = int(m.shape[0]), int(m.shape[1])

        # -----------------------------
        # Categories (safe + strings)
        # -----------------------------
        xCats = list(xCategories) if xCategories is not None else []
        yCats = list(yCategories) if yCategories is not None else []

        if len(xCats) == 0:
            xCats = [str(i) for i in range(n_cols)]
        else:
            xCats = [str(x) for x in xCats]
            if len(xCats) < n_cols:
                xCats += [str(i) for i in range(len(xCats), n_cols)]
            elif len(xCats) > n_cols:
                xCats = xCats[:n_cols]

        if len(yCats) == 0:
            yCats = [str(i) for i in range(n_rows)]
        else:
            yCats = [str(y) for y in yCats]
            if len(yCats) < n_rows:
                yCats += [str(i) for i in range(len(yCats), n_rows)]
            elif len(yCats) > n_rows:
                yCats = yCats[:n_rows]

        # -----------------------------
        # Min/Max (None-safe; allow 0)
        # -----------------------------
        if minValue is None:
            minValue = float(np.nanmin(m)) if m.size else 0.0
        if maxValue is None:
            maxValue = float(np.nanmax(m)) if m.size else 1.0

        denom = (maxValue - minValue) if (maxValue - minValue) != 0 else 1.0

        # -----------------------------
        # Grayscale "publication" mode
        # -----------------------------
        grayscaleInput = bool(grayscale)  # <-- this is the grayscaleinput flag the user asked for

        # For publication: prefer white paper, black text, black axis lines.
        if grayscaleInput:
            # Ignore provided backgroundColor for publication-friendly output
            paper_bg = "#FFFFFF"
            plot_bg = "#FFFFFF"
            template_name = "plotly_white"

            # Force a true grayscale scale. (Low=white, High=black)
            # Keep it continuous but discretized via `colorSamples` for consistent legend steps.
            forced_color_scale = "Greys"
            forced_samples = max(int(colorSamples), 2)
        else:
            paper_bg = Color.AnyToHex(backgroundColor)
            plot_bg = Color.AnyToHex(backgroundColor)
            template_name = "plotly_white"
            forced_color_scale = None
            forced_samples = None

        # -----------------------------
        # Build discrete colorscale
        # -----------------------------
        scale_name = forced_color_scale if grayscaleInput else colorScale
        base_scale = Plotly.ColorScale(scale_name)

        if isinstance(base_scale, str):
            nS = forced_samples if grayscaleInput else max(int(colorSamples), 2)
            samples = [i / max(nS - 1, 1) for i in range(nS)]
            cols = px.colors.sample_colorscale(base_scale, samples)
            colorscale = [[samples[i], cols[i]] for i in range(len(samples))]
        else:
            colorscale = base_scale

        # -----------------------------
        # Helpers: hex/rgb parse + interpolation + luminance
        # -----------------------------
        def _parse_rgb(s):
            s = str(s).strip()
            if s.startswith("#"):
                h = s.lstrip("#")
                if len(h) == 3:
                    h = "".join([c + c for c in h])
                r = int(h[0:2], 16); g = int(h[2:4], 16); b = int(h[4:6], 16)
                return (r, g, b)
            if s.startswith("rgb"):
                inside = s[s.find("(") + 1:s.find(")")]
                parts = [p.strip() for p in inside.split(",")]
                r = int(float(parts[0])); g = int(float(parts[1])); b = int(float(parts[2]))
                return (r, g, b)
            hx = Color.AnyToHex(s)
            return _parse_rgb(hx)

        scale_pos = [float(p) for p, _ in colorscale]
        scale_rgb = [_parse_rgb(c) for _, c in colorscale]

        def _interp_color(t):
            if t <= scale_pos[0]:
                return scale_rgb[0]
            if t >= scale_pos[-1]:
                return scale_rgb[-1]
            for k in range(len(scale_pos) - 1):
                a, b = scale_pos[k], scale_pos[k + 1]
                if a <= t <= b:
                    u = 0.0 if b == a else (t - a) / (b - a)
                    r0, g0, b0 = scale_rgb[k]
                    r1, g1, b1 = scale_rgb[k + 1]
                    r = r0 + (r1 - r0) * u
                    g = g0 + (g1 - g0) * u
                    bb = b0 + (b1 - b0) * u
                    return (r, g, bb)
            return scale_rgb[-1]

        def _rel_luminance(rgb):
            # WCAG relative luminance from sRGB
            def f(c):
                c = float(c) / 255.0
                return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
            r, g, b = rgb
            return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)

        # -----------------------------
        # Annotations: robust contrast
        # -----------------------------
        annotations = []
        annot_font_size = annotationFontSize

        # In grayscale mode, use slightly more conservative threshold and subtler backgrounds.
        lum_threshold = 0.60 if grayscaleInput else 0.55
        bg_light = "rgba(255,255,255,0.25)" if grayscaleInput else "rgba(255,255,255,0.35)"
        bg_dark  = "rgba(0,0,0,0.25)"       if grayscaleInput else "rgba(0,0,0,0.35)"

        for i in range(n_rows):
            for j in range(n_cols):
                val = m[i, j]
                t = float((val - minValue) / denom)
                rgb = _interp_color(t)
                lum = _rel_luminance(rgb)

                font_color = "black" if lum >= lum_threshold else "white"

                # Publication mode: keep annotation backgrounds subtle (or none if you prefer)
                # Here we keep a slight translucent pad for readability on mid-gray cells.
                bg = bg_light if font_color == "black" else bg_dark

                if np.isfinite(val) and float(val).is_integer():
                    txt = str(int(val))
                else:
                    txt = str(round(float(val), int(mantissa))) if np.isfinite(val) else "nan"

                annotations.append(
                    dict(
                        x=j, y=i,
                        text=txt,
                        showarrow=False,
                        xref="x", yref="y",
                        font=dict(color=font_color, size=annot_font_size),
                        bgcolor=bg,
                        opacity=1.0
                    )
                )

        # -----------------------------
        # Heatmap
        # -----------------------------
        data = go.Heatmap(
            z=m,
            x=list(range(n_cols)),
            y=list(range(n_rows)),
            zmin=minValue,
            zmax=maxValue,
            showscale=bool(showScale),
            colorscale=colorscale,
            colorbar=dict(
                tickfont=dict(size=14, color=("black" if grayscaleInput else None)),
                title=dict(font=dict(size=15, color=("black" if grayscaleInput else None))),
                outlinecolor=("black" if grayscaleInput else None),
                outlinewidth=(1 if grayscaleInput else None)
            )
        )

        # -----------------------------
        # Layout + axes
        # -----------------------------
        rotate_x = 0
        if n_cols >= 8:
            rotate_x = 45
        if n_cols >= 16:
            rotate_x = 60

        fig = go.Figure(data=data)
        fig.update_layout(
            width=width,
            height=height,
            title=dict(text=title, font=dict(size=titleFontSize, color=("black" if grayscaleInput else None))),
            paper_bgcolor=paper_bg,
            plot_bgcolor=plot_bg,
            margin=dict(l=marginLeft, r=marginRight, t=marginTop, b=marginBottom),
            template=template_name,
            annotations=annotations,
            font=dict(size=baseFontSize, color=("black" if grayscaleInput else None))
        )

        # Axis styling for publication grayscale output
        axis_common = dict(
            showline=True if grayscaleInput else False,
            linecolor="black" if grayscaleInput else None,
            linewidth=1 if grayscaleInput else None,
            mirror=True if grayscaleInput else False,
            ticks="outside" if grayscaleInput else None,
            tickcolor="black" if grayscaleInput else None,
            ticklen=6 if grayscaleInput else None,
            tickwidth=1 if grayscaleInput else None,
            showgrid=True,
            gridcolor="rgba(0,0,0,0.12)" if grayscaleInput else "rgba(0,0,0,0.08)",
            zeroline=False
        )

        fig.update_xaxes(
            title=dict(text=xTitle, font=dict(size=axisTitleFontSize, color=("black" if grayscaleInput else None))),
            tickmode="array",
            tickvals=list(range(n_cols)),
            ticktext=xCats,
            tickangle=rotate_x,
            tickfont=dict(size=tickFontSize, color=("black" if grayscaleInput else None)),
            **axis_common
        )
        fig.update_yaxes(
            title=dict(text=yTitle, font=dict(size=axisTitleFontSize, color=("black" if grayscaleInput else None))),
            tickmode="array",
            tickvals=list(range(n_rows)),
            ticktext=yCats,
            tickfont=dict(size=tickFontSize, color=("black" if grayscaleInput else None)),
            autorange="reversed",
            **axis_common
        )

        return fig
    
    @staticmethod
    def FigureByCorrelation(actual,
                            predicted,
                            title="Correlation between Actual and Predicted Values",
                            xTitle="Actual Values",
                            yTitle="Predicted Values",
                            showIdentity=True,
                            showBestFit=True,
                            dotSize=6,
                            dotColor="blue",
                            lineColor="red",
                            width=800,
                            height=600,
                            theme='default',
                            backgroundColor='rgba(0,0,0,0)',
                            marginLeft=0,
                            marginRight=0,
                            marginTop=40,
                            marginBottom=0,
                            ):
        """
        Returns a Plotly Figure showing the correlation between the input actual and predicted values. Actual values are displayed on the X-Axis, Predicted values are displayed on the Y-Axis.

        Parameters
        ----------
        actual : list
            The actual values to display.
        predicted : list
            The predicted values to display.
        title : str , optional
            The desired title to display. Default is "Correlation between Actual and Predicted Values".
        xTitle : str , optional
            The desired X-axis title to display. Default is "Actual Values".
        yTitle : str , optional
            The desired Y-axis title to display. Default is "Predicted Values".
        showIdentity : bool, optional
            If set to true, shows the 45 degree line.
        showBestFit : bool, optional
            If set to True, draws the best fit line through the data.
        dotSize : int, optional
            The marker size
        dotColor : str , optional
            The desired color of the dots. This can be any plotly color string and may be specified as:
            - A hex string (e.g. '#ff0000')
            - An rgb/rgba string (e.g. 'rgb(255,0,0)')
            - An hsl/hsla string (e.g. 'hsl(0,100%,50%)')
            - An hsv/hsva string (e.g. 'hsv(0,100%,100%)')
            - A named CSS color.
            The default is 'blue'.
        lineColor : str , optional
            The desired color of the best fit line. This can be any plotly color string and may be specified as:
            - A hex string (e.g. '#ff0000')
            - An rgb/rgba string (e.g. 'rgb(255,0,0)')
            - An hsl/hsla string (e.g. 'hsl(0,100%,50%)')
            - An hsv/hsva string (e.g. 'hsv(0,100%,100%)')
            - A named CSS color.
            The default is 'red'.
        width : int , optional
            The desired width of the figure. Default is 800.
        height : int , optional
            The desired height of the figure. Default is 600.
        theme : str , optional
            The plotly color scheme to use. The options are "dark", "light", "default". Default is "default".
        backgroundColor : list or str , optional
            The desired background color. This can be any color list or plotly color string and may be specified as:
            - An rgb list (e.g. [255,0,0])
            - A cmyk list (e.g. [0.5, 0, 0.25, 0.2])
            - A hex string (e.g. '#ff0000')
            - An rgb/rgba string (e.g. 'rgb(255,0,0)')
            - An hsl/hsla string (e.g. 'hsl(0,100%,50%)')
            - An hsv/hsva string (e.g. 'hsv(0,100%,100%)')
            - A named CSS color.
            The default is 'rgba(0,0,0,0)' (transparent).
        marginLeft : int , optional
            The desired left margin in pixels. Default is 0.
        marginRight : int , optional
            The desired right margin in pixels. Default is 0.
        marginTop : int , optional
            The desired top margin in pixels. Default is 40.
        marginBottom : int , optional
            The desired bottom margin in pixels. Default is 0.
        
        Returns
        -------
        plotly.Figure
            The created plotly figure.
        
        """

        import numpy as np
        import plotly.graph_objects as go

        # --- Safety
        if actual is None or predicted is None:
            return None

        x = np.array(actual).reshape(-1).astype(float)
        y = np.array(predicted).reshape(-1).astype(float)

        if len(x) == 0:
            return None

        # --- Metrics
        eps = 1e-12
        mae = float(np.mean(np.abs(y - x)))
        rmse = float(np.sqrt(np.mean((y - x) ** 2)))
        ss_res = float(np.sum((x - y) ** 2))
        ss_tot = float(np.sum((x - np.mean(x)) ** 2))
        r2 = 1.0 - ss_res / (ss_tot + eps)

        # --- Figure
        fig = go.Figure()

        # Scatter
        fig.add_trace(go.Scatter(
            x=x,
            y=y,
            mode="markers",
            name="Predictions",
            marker=dict(
                size=int(dotSize),
                color=dotColor,
                opacity=0.8
            )
        ))

        mn = float(min(np.min(x), np.min(y)))
        mx = float(max(np.max(x), np.max(y)))

        # Identity line
        if showIdentity:
            fig.add_trace(go.Scatter(
                x=[mn, mx],
                y=[mn, mx],
                mode="lines",
                name="Identity (y=x)",
                line=dict(color="black", dash="dash"),
                hoverinfo="skip"
            ))

        # Best-fit line
        if showBestFit and len(x) >= 2:
            a, b = np.polyfit(x, y, 1)
            fig.add_trace(go.Scatter(
                x=[mn, mx],
                y=[a * mn + b, a * mx + b],
                mode="lines",
                name=f"Best fit (y={a:.3g}x+{b:.3g})",
                line=dict(color=lineColor),
                hoverinfo="skip"
            ))

        # --- Layout
        fig.update_layout(
            title=f"{title} — MAE={mae:.4g}, RMSE={rmse:.4g}, R²={r2:.4g}",
            xaxis_title=xTitle,
            yaxis_title=yTitle,
            width=width,
            height=height,
            template="plotly_white" if theme == "default" else f"plotly_{theme}",
            paper_bgcolor=backgroundColor,
            plot_bgcolor=backgroundColor,
            margin=dict(
                l=marginLeft,
                r=marginRight,
                t=marginTop,
                b=marginBottom
            )
        )

        # --- Enforce square axes (important for parity plots)
        fig.update_xaxes(scaleanchor="y", scaleratio=1)
        fig.update_yaxes(scaleanchor="x", scaleratio=1)

        return fig

    @staticmethod
    def FigureByDataFrame(dataFrame,
             labels=[],
             width=950,
             height=500,
             title="Untitled",
             xTitle="X Axis",
             xSpacing=1,
             yTitle="Y Axis",
             ySpacing=1.0,
             useMarkers=False,
             chartType="Line",
             backgroundColor='rgba(0,0,0,0)',
             gridColor = 'lightgray',
             marginLeft=0,
             marginRight=0,
             marginTop=40,
             marginBottom=0):
        
        """
        Returns a Plotly Figure of the input dataframe

        Parameters
        ----------
        df : pandas.df
            The pandas dataframe to display.
        data_labels : list
            The labels to use for the data.
        width : int , optional
            The desired width of the figure. Default is 950.
        height : int , optional
            The desired height of the figure. Default is 500.
        title : str , optional
            The chart title. Default is "Training and Testing Results".
        xTitle : str , optional
            The X-axis title. Default is "Epochs".
        xSpacing : float , optional
            The X-axis spacing. Default is 1.0.
        yTitle : str , optional
            The Y-axis title. Default is "Accuracy and Loss".
        ySpacing : float , optional
            The Y-axis spacing. Default is 0.1.
        useMarkers : bool , optional
            If set to True, markers will be displayed. Default is False.
        chartType : str , optional
            The desired type of chart. The options are "Line", "Bar", or "Scatter". It is case insensitive. Default is "Line".
        backgroundColor : list or str , optional
            The desired background color. This can be any color list or plotly color string and may be specified as:
            - An rgb list (e.g. [255,0,0])
            - A cmyk list (e.g. [0.5, 0, 0.25, 0.2])
            - A hex string (e.g. '#ff0000')
            - An rgb/rgba string (e.g. 'rgb(255,0,0)')
            - An hsl/hsla string (e.g. 'hsl(0,100%,50%)')
            - An hsv/hsva string (e.g. 'hsv(0,100%,100%)')
            - A named CSS color.
            The default is 'rgba(0,0,0,0)' (transparent).
        grid : str , optional
            The desired background color. This can be any plotly color string and may be specified as:
            - A hex string (e.g. '#ff0000')
            - An rgb/rgba string (e.g. 'rgb(255,0,0)')
            - An hsl/hsla string (e.g. 'hsl(0,100%,50%)')
            - An hsv/hsva string (e.g. 'hsv(0,100%,100%)')
            - A named CSS color.
            The default is 'lightgray'
        marginLeft : int , optional
            The desired left margin in pixels. Default is 0.
        marginRight : int , optional
            The desired right margin in pixels. Default is 0.
        marginTop : int , optional
            The desired top margin in pixels. Default is 40.
        marginBottom : int , optional
            The desired bottom margin in pixels. Default is 0.

        Returns
        -------
        None.

        """
        import plotly.express as px
        from topologicpy.Color import Color
        
        if chartType.lower() == "line":
            figure = px.line(dataFrame, x=labels[0], y=labels[1:], title=title, markers=useMarkers)
        elif chartType.lower() == "bar":
            figure = px.bar(dataFrame, x=labels[0], y=labels[1:], title=title)
        elif chartType.lower() == "scatter":
            figure = px.scatter(dataFrame, x=labels[0], y=labels[1:], title=title)
        else:
            raise NotImplementedError
        
        layout = {
            "width": width,
            "height": height,
            "title": title,
            "xaxis": {"title": xTitle, "dtick": xSpacing, 'gridcolor': gridColor},
            "yaxis": {"title": yTitle, "dtick": ySpacing, 'gridcolor': gridColor},
            "paper_bgcolor": Color.AnyToHex(backgroundColor),
            "plot_bgcolor": Color.AnyToHex(backgroundColor),
            "margin":dict(l=marginLeft, r=marginRight, t=marginTop, b=marginBottom)
        }
        figure.update_layout(layout)
        return figure


    @staticmethod
    def FigureByData(data, width=950, height=500,
                     xAxis=False, yAxis=False, zAxis=False,
                     axisSize=1, backgroundColor='rgba(0,0,0,0)',
                     marginLeft=0, marginRight=0,
                     marginTop=20, marginBottom=0,
                     tolerance = 0.0001):
        """
        Creates a plotly figure.

        Parameters
        ----------
        data : list
            The input list of plotly data.
        width : int , optional
            The width in pixels of the figure. The default value is 950.
        height : int , optional
            The height in pixels of the figure. The default value is 950.
        xAxis : bool , optional
            If set to True the x axis is drawn. Otherwise it is not drawn. Default is False.
        yAxis : bool , optional
            If set to True the y axis is drawn. Otherwise it is not drawn. Default is False.
        zAxis : bool , optional
            If set to True the z axis is drawn. Otherwise it is not drawn. Default is False.
        axisSize : float , optional
            The size of the X, Y, Z, axes. Default is 1.
        backgroundColor : list or str , optional
            The desired background color. This can be any color list or plotly color string and may be specified as:
            - An rgb list (e.g. [255,0,0])
            - A cmyk list (e.g. [0.5, 0, 0.25, 0.2])
            - A hex string (e.g. '#ff0000')
            - An rgb/rgba string (e.g. 'rgb(255,0,0)')
            - An hsl/hsla string (e.g. 'hsl(0,100%,50%)')
            - An hsv/hsva string (e.g. 'hsv(0,100%,100%)')
            - A named CSS color.
            The default is 'rgba(0,0,0,0)' (transparent).
        marginLeft : int , optional
            The size in pixels of the left margin. The default value is 0.
        marginRight : int , optional
            The size in pixels of the right margin. The default value is 0.
        marginTop : int , optional
            The size in pixels of the top margin. The default value is 20.
        marginBottom : int , optional
            The size in pixels of the bottom margin. The default value is 0.
        tolerance : float , optional
            The desired tolerance. Default is 0.0001.
        
        Returns
        -------
        plotly.graph_objs._figure.Figure
            The created plotly figure.

        """
        if not Plotly._plotly_available(silent=True):
            return None
        if not isinstance(data, list):
            return None

        if xAxis or yAxis or zAxis:
            try:
                from topologicpy.Vertex import Vertex
                from topologicpy.Edge import Edge
            except Exception:
                Vertex = None
                Edge = None
            if Vertex is not None and Edge is not None:
                v0 = Vertex.ByCoordinates(0, 0, 0)
                v1 = Vertex.ByCoordinates(axisSize,0,0)
                v2 = Vertex.ByCoordinates(0,axisSize,0)
                v3 = Vertex.ByCoordinates(0,0,axisSize)

                if xAxis:
                    xEdge = Edge.ByVertices([v0,v1], tolerance=tolerance)
                    xData = Plotly.DataByTopology(xEdge, edgeColor="red", edgeWidth=6, showFaces=False, showEdges=True, showVertices=False, edgeLegendLabel="X-Axis", showEdgeInfo=False) or []
                    data = data + xData
                if yAxis:
                    yEdge = Edge.ByVertices([v0,v2], tolerance=tolerance)
                    yData = Plotly.DataByTopology(yEdge, edgeColor="green", edgeWidth=6, showFaces=False, showEdges=True, showVertices=False, edgeLegendLabel="Y-Axis", showEdgeInfo=False) or []
                    data = data + yData
                if zAxis:
                    zEdge = Edge.ByVertices([v0,v3], tolerance=tolerance)
                    zData = Plotly.DataByTopology(zEdge, edgeColor="blue", edgeWidth=6, showFaces=False, showEdges=True, showVertices=False, edgeLegendLabel="Z-Axis", showEdgeInfo=False) or []
                    data = data + zData

        figure = go.Figure(data=data)
        figure.update_layout(
            width=width,
            height=height,
            showlegend=True,
            scene = dict(
                xaxis = dict(visible=False),
                yaxis = dict(visible=False),
                zaxis =dict(visible=False),
                ),
            scene_aspectmode='data',
            paper_bgcolor=Plotly._color_to_hex(backgroundColor),
            plot_bgcolor=Plotly._color_to_hex(backgroundColor),
            margin=dict(l=marginLeft, r=marginRight, t=marginTop, b=marginBottom),
            )
        figure.update_xaxes(showgrid=False, zeroline=False, visible=False)
        figure.update_yaxes(showgrid=False, zeroline=False, visible=False)
        return figure

    @staticmethod
    def FigureByJSONFile(file):
        """
        Imports a plotly figure from a JSON file.

        Parameters
        ----------
        file : file object
            The JSON file.

        Returns
        -------
        plotly.graph_objs._figure.Figure
            The imported figure.

        """
        figure = None
        if not file:
            return None
        figure = plotly.io.read_json(file, output_type='Figure', skip_invalid=True, engine=None)
        file.close()
        return figure
    
    @staticmethod
    def FigureByJSONPath(path):
        """
        Imports a plotly figure from a JSON file path.

        Parameters
        ----------
        path : str
            The path to the BRep file.

        Returns
        -------
        plotly.graph_objs._figure.Figure
            The imported figure.

        """
        if not path:
            return None
        try:
            file = open(path)
        except:
            print("Plotly.FigureByJSONPath - Error: the JSON file is not a valid file. Returning None.")
            return None
        return Plotly.FigureByJSONFile(file)

    @staticmethod
    def FigureByPieChart(data, values, names):
        """
        Creates a plotly pie chart figure.

        Parameters
        ----------
        data : list
            The input list of plotly data.
        values : list
            The input list of values.
        names : list
            The input list of names.
        """

        import plotly.express as px

        try:
            import pandas as pd
        except Exception:
            warnings.warn("Plotly.FigureByPieChart - Error: Could not import pandas. Please install pandas manually. Returning None.")
            return None

        try:
            if hasattr(data, "columns"):
                df = data
            elif isinstance(data, dict):
                df = pd.DataFrame(data)
            elif isinstance(data, list):
                df = pd.DataFrame(data)
            else:
                if not data:
                    return None
                df = pd.DataFrame(data)
            fig = px.pie(df, values=values, names=names)
            return fig
        except Exception as exc:
            warnings.warn(f"Plotly.FigureByPieChart - Error: {exc}. Returning None.")
            return None
    
    @staticmethod
    def FigureByTopology(topology,
             showVertices=True, vertexSize=1.1, vertexColor="black", 
             vertexLabelKey=None, vertexGroupKey=None, vertexGroups=[], 
             vertexMinGroup=None, vertexMaxGroup=None, 
             showVertexLegend=False, vertexLegendLabel="Topology Vertices", vertexLegendRank=1, 
             vertexLegendGroup=1, 

             showEdges=True, edgeWidth=1, edgeColor="black", 
             edgeLabelKey=None, edgeGroupKey=None, edgeGroups=[], 
             edgeMinGroup=None, edgeMaxGroup=None, 
             showEdgeLegend=False, edgeLegendLabel="Topology Edges", edgeLegendRank=2, 
             edgeLegendGroup=2, 

             showFaces=True, faceOpacity=0.5, faceColor="#FAFAFA",
             faceLabelKey=None, faceGroupKey=None, faceGroups=[], 
             faceMinGroup=None, faceMaxGroup=None, 
             showFaceLegend=False, faceLegendLabel="Topology Faces", faceLegendRank=3,
             faceLegendGroup=3, 
             intensityKey=None,
             
             width=950, height=500,
             xAxis=False, yAxis=False, zAxis=False, axisSize=1, backgroundColor='rgba(0,0,0,0)',
             marginLeft=0, marginRight=0, marginTop=20, marginBottom=0, showScale=False,
             
             cbValues=[], cbTicks=5, cbX=-0.15, cbWidth=15, cbOutlineWidth=0, cbTitle="",
             cbSubTitle="", cbUnits="", colorScale="viridis", mantissa=6, tolerance=0.0001,
             showFaceInfo=True, faceInfoKey=None,
                    showEdgeInfo=True, edgeInfoKey=None,
                    showVertexInfo=True, vertexInfoKey=None,
                    showApertures=False, showContents=False):
        """
        Creates a figure from the input topology.

        Parameters
        ----------
        topology : topologic_core.Topology
            The input topology. This must contain faces and or edges.

        showVertices : bool , optional
            If set to True the vertices will be drawn. Otherwise, they will not be drawn. Default is True.
        vertexSize : float , optional
            The desired size of the vertices. Default is 1.1.
        vertexColor : str , optional
            The desired color of the output vertices. This can be any plotly color string and may be specified as:
            - A hex string (e.g. '#ff0000')
            - An rgb/rgba string (e.g. 'rgb(255,0,0)')
            - An hsl/hsla string (e.g. 'hsl(0,100%,50%)')
            - An hsv/hsva string (e.g. 'hsv(0,100%,100%)')
            - A named CSS color.
            The default is "black".
        vertexLabelKey : str , optional
            The dictionary key to use to display the vertex label. Default is None.
        vertexGroupKey : str , optional
            The dictionary key to use to display the vertex group. Default is None.
        vertexGroups : list , optional
            The list of vertex groups against which to index the color of the vertex. Default is [].
        vertexMinGroup : int or float , optional
            For numeric vertexGroups, vertexMinGroup is the desired minimum value for the scaling of colors. This should match the type of value associated with the vertexGroupKey. If set to None, it is set to the minimum value in vertexGroups. Default is None.
        edgeMaxGroup : int or float , optional
            For numeric vertexGroups, vertexMaxGroup is the desired maximum value for the scaling of colors. This should match the type of value associated with the vertexGroupKey. If set to None, it is set to the maximum value in vertexGroups. Default is None.
        showVertexLegend : bool, optional
            If set to True, the legend for the vertices of this topology is shown. Otherwise, it isn't. Default is False.
        vertexLegendLabel : str , optional
            The legend label string used to identify vertices. Default is "Topology Vertices".
        vertexLegendRank : int , optional
            The legend rank order of the vertices of this topology. Default is 1.
        vertexLegendGroup : int , optional
            The number of the vertex legend group to which the vertices of this topology belong. Default is 1.
        
        showEdges : bool , optional
            If set to True the edges will be drawn. Otherwise, they will not be drawn. Default is True.
        edgeWidth : float , optional
            The desired thickness of the output edges. Default is 1.
        edgeColor : str , optional
            The desired color of the output edges. This can be any plotly color string and may be specified as:
            - A hex string (e.g. '#ff0000')
            - An rgb/rgba string (e.g. 'rgb(255,0,0)')
            - An hsl/hsla string (e.g. 'hsl(0,100%,50%)')
            - An hsv/hsva string (e.g. 'hsv(0,100%,100%)')
            - A named CSS color.
            The default is "black".
        edgeLabelKey : str , optional
            The dictionary key to use to display the edge label. Default is None.
        edgeGroupKey : str , optional
            The dictionary key to use to display the edge group. Default is None.
        edgeGroups : list , optional
            The list of edge groups against which to index the color of the edge. Default is [].
        edgeMinGroup : int or float , optional
            For numeric edgeGroups, edgeMinGroup is the desired minimum value for the scaling of colors. This should match the type of value associated with the edgeGroupKey. If set to None, it is set to the minimum value in edgeGroups. Default is None.
        edgeMaxGroup : int or float , optional
            For numeric edgeGroups, edgeMaxGroup is the desired maximum value for the scaling of colors. This should match the type of value associated with the edgeGroupKey. If set to None, it is set to the maximum value in edgeGroups. Default is None.
        showEdgeLegend : bool, optional
            If set to True, the legend for the edges of this topology is shown. Otherwise, it isn't. Default is False.
        edgeLegendLabel : str , optional
            The legend label string used to identify edges. Default is "Topology Edges".
        edgeLegendRank : int , optional
            The legend rank order of the edges of this topology. Default is 2.
        edgeLegendGroup : int , optional
            The number of the edge legend group to which the edges of this topology belong. Default is 2.
        
        showFaces : bool , optional
            If set to True the faces will be drawn. Otherwise, they will not be drawn. Default is True.
        faceOpacity : float , optional
            The desired opacity of the output faces (0=transparent, 1=opaque). Default is 0.5.
        faceColor : str , optional
            The desired color of the output faces. This can be any plotly color string and may be specified as:
            - A hex string (e.g. '#ff0000')
            - An rgb/rgba string (e.g. 'rgb(255,0,0)')
            - An hsl/hsla string (e.g. 'hsl(0,100%,50%)')
            - An hsv/hsva string (e.g. 'hsv(0,100%,100%)')
            - A named CSS color.
            The default is "#FAFAFA".
        faceLabelKey : str , optional
            The dictionary key to use to display the face label. Default is None.
        faceGroupKey : str , optional
            The dictionary key to use to display the face group. Default is None.
        faceGroups : list , optional
            The list of face groups against which to index the color of the face. This can bhave numeric or string values. This should match the type of value associated with the faceGroupKey. Default is [].
        faceMinGroup : int or float , optional
            For numeric faceGroups, minGroup is the desired minimum value for the scaling of colors. This should match the type of value associated with the faceGroupKey. If set to None, it is set to the minimum value in faceGroups. Default is None.
        faceMaxGroup : int or float , optional
            For numeric faceGroups, maxGroup is the desired maximum value for the scaling of colors. This should match the type of value associated with the faceGroupKey. If set to None, it is set to the maximum value in faceGroups. Default is None.
        showFaceLegend : bool, optional
            If set to True, the legend for the faces of this topology is shown. Otherwise, it isn't. Default is False.
        faceLegendLabel : str , optional
            The legend label string used to idenitfy edges. Default is "Topology Faces".
        faceLegendRank : int , optional
            The legend rank order of the faces of this topology. Default is 3.
        faceLegendGroup : int , optional
            The number of the face legend group to which the faces of this topology belong. Default is 3.
        width : int , optional
            The width in pixels of the figure. The default value is 950.
        height : int , optional
            The height in pixels of the figure. The default value is 950.
        xAxis : bool , optional
            If set to True the x axis is drawn. Otherwise it is not drawn. Default is False.
        yAxis : bool , optional
            If set to True the y axis is drawn. Otherwise it is not drawn. Default is False.
        zAxis : bool , optional
            If set to True the z axis is drawn. Otherwise it is not drawn. Default is False.
        backgroundColor : list or str , optional
            The desired background color. This can be any color list or plotly color string and may be specified as:
            - An rgb list (e.g. [255,0,0])
            - A cmyk list (e.g. [0.5, 0, 0.25, 0.2])
            - A hex string (e.g. '#ff0000')
            - An rgb/rgba string (e.g. 'rgb(255,0,0)')
            - An hsl/hsla string (e.g. 'hsl(0,100%,50%)')
            - An hsv/hsva string (e.g. 'hsv(0,100%,100%)')
            - A named CSS color.
            The default is 'rgba(0,0,0,0)' (transparent).
        marginLeft : int , optional
            The size in pixels of the left margin. The default value is 0.
        marginRight : int , optional
            The size in pixels of the right margin. The default value is 0.
        marginTop : int , optional
            The size in pixels of the top margin. The default value is 20.
        marginBottom : int , optional
            The size in pixels of the bottom margin. The default value is 0.
        camera : list , optional
            The desired location of the camera). Default is [-1.25, -1.25, 1.25].
        center : list , optional
            The desired center (camera target). Default is [0, 0, 0].
        up : list , optional
            The desired up vector. Default is [0, 0, 1].
        renderer : str , optional
            The desired renderer. See Plotly.Renderers(). Default is "notebook".
        intensityKey : str , optional
            If not None, the dictionary of each vertex is searched for the value associated with the intensity key. This value is then used to color-code the vertex based on the colorScale. Default is None.
        showScale : bool , optional
            If set to True, the colorbar is shown. Default is False.
        cbValues : list , optional
            The input list of values to use for the colorbar. Default is [].
        cbTicks : int , optional
            The number of ticks to use on the colorbar. Default is 5.
        cbX : float , optional
            The x location of the colorbar. Default is -0.15.
        cbWidth : int , optional
            The width in pixels of the colorbar. Default is 15
        cbOutlineWidth : int , optional
            The width in pixels of the outline of the colorbar. Default is 0.
        cbTitle : str , optional
            The title of the colorbar. Default is "".
        cbSubTitle : str , optional
            The subtitle of the colorbar. Default is "".
        cbUnits: str , optional
            The units used in the colorbar. Default is ""
        colorScale : str , optional
            The desired type of plotly color scales to use (e.g. "viridis", "plasma"). Default is "viridis". For a full list of names, see https://plotly.com/python/builtin-colorscales/.
        mantissa : int , optional
            The desired length of the mantissa for the values listed on the colorbar. Default is 6.
        tolerance : float , optional
            The desired tolerance. Default is 0.0001.


        showFaceInfo, showEdgeInfo, showVertexInfo : bool, optional
            Enable hover information independently of permanent labels and
            geometry visibility. Default is True for each.
        faceInfoKey, edgeInfoKey, vertexInfoKey : str or list of str, optional
            One dictionary key, multiple keys, or "*" for all keys. None
            uses the corresponding LabelKey when provided, otherwise the
            original entity's display index. Missing values are omitted.
        showApertures, showContents : bool, optional
            Display tagged apertures and non-aperture contents independently
            on the root and all its subtopologies. Both default to False.
            Attachments use their own geometry dimension and color/opacity
            dictionaries (cyan for apertures, orange for other contents).

        Returns
        -------
        Plotly figure

        """
        from topologicpy.Topology import Topology
        from topologicpy.Color import Color

        if not Topology.IsInstance(topology, "Topology"):
            print("Plotly.FigureByTopology - Error: the input topology is not a valid topology. Returning None.")
            return None
        data = Plotly.DataByTopology(topology=topology,
                       showVertices=showVertices, vertexSize=vertexSize, vertexColor=vertexColor, 
                       vertexLabelKey=vertexLabelKey, vertexGroupKey=vertexGroupKey, vertexGroups=vertexGroups, 
                       vertexMinGroup=vertexMinGroup, vertexMaxGroup=vertexMaxGroup, 
                       showVertexLegend=showVertexLegend, vertexLegendLabel=vertexLegendLabel, vertexLegendRank=vertexLegendRank,
                       vertexLegendGroup=vertexLegendGroup,
                       showEdges=showEdges, edgeWidth=edgeWidth, edgeColor=edgeColor, 
                       edgeLabelKey=edgeLabelKey, edgeGroupKey=edgeGroupKey, edgeGroups=edgeGroups, 
                       edgeMinGroup=edgeMinGroup, edgeMaxGroup=edgeMaxGroup, 
                       showEdgeLegend=showEdgeLegend, edgeLegendLabel=edgeLegendLabel, edgeLegendRank=edgeLegendRank, 
                       edgeLegendGroup=edgeLegendGroup,
                       showFaces=showFaces, faceOpacity=faceOpacity, faceColor=faceColor,
                       faceLabelKey=faceLabelKey, faceGroupKey=faceGroupKey, faceGroups=faceGroups, 
                       faceMinGroup=faceMinGroup, faceMaxGroup=faceMaxGroup, 
                       showFaceLegend=showFaceLegend, faceLegendLabel=faceLegendLabel, faceLegendRank=faceLegendRank,
                       faceLegendGroup=faceLegendGroup, 
                       intensityKey=intensityKey, colorScale=colorScale, mantissa=mantissa, tolerance=tolerance,
                       showFaceInfo=showFaceInfo, faceInfoKey=faceInfoKey,
                        showEdgeInfo=showEdgeInfo, edgeInfoKey=edgeInfoKey,
                        showVertexInfo=showVertexInfo, vertexInfoKey=vertexInfoKey,
                        showApertures=showApertures, showContents=showContents)
        figure = Plotly.FigureByData(data=data, width=width, height=height,
                                     xAxis=xAxis, yAxis=yAxis, zAxis=zAxis, axisSize=axisSize,
                                     backgroundColor=Color.AnyToHex(backgroundColor),
                                     marginLeft=marginLeft, marginRight=marginRight,
                                     marginTop=marginTop, marginBottom=marginBottom,
                                     tolerance=tolerance)
        if showScale:
            figure = Plotly.AddColorBar(figure, values=cbValues, nTicks=cbTicks, xPosition=cbX, width=cbWidth, outlineWidth=cbOutlineWidth, title=cbTitle, subTitle=cbSubTitle, units=cbUnits, colorScale=colorScale, mantissa=mantissa)
        return figure
    
    @staticmethod
    def FigureExportToJSON(figure, path, overwrite=False):
        """
        Exports the input plotly figure to a JSON file.

        Parameters
        ----------
        figure : plotly.graph_objs._figure.Figure
            The input plotly figure.
        path : str
            The input file path.
        overwrite : bool , optional
            If set to True the ouptut file will overwrite any pre-existing file. Otherwise, it won't.

        Returns
        -------
        bool
            True if the export operation is successful. False otherwise.

        """
        if not isinstance(figure, plotly.graph_objs._figure.Figure):
            print("Plotly.FigureExportToJSON - Error: The input figure is not a plolty figure. Returning None.")
            return None
        if not isinstance(path, str):
            print("Plotly.FigureExportToJSON - Error: The input path is not a string. Returning None.")
            return None
        # Make sure the file extension is .json
        ext = path[len(path)-5:len(path)]
        if ext.lower() != ".json":
            path = path+".json"
        f = None
        try:
            if overwrite == True:
                f = open(path, "w")
            else:
                f = open(path, "x") # Try to create a new File
        except:
           print("Plotly.FigureExportToJSON - Error: Could not create a new file at the following location: "+path+". Returning None.")
           return None
        try:
            if f:
                plotly.io.write_json(figure, f, validate=True, pretty=False, remove_uids=True, engine=None)
                f.close()
                return True
        except Exception as exc:
            if f:
                try:
                    f.close()
                except Exception:
                    pass
            if not overwrite and os.path.exists(path):
                try:
                    os.remove(path)
                except Exception:
                    pass
            print(f"Plotly.FigureExportToJSON - Error: {exc}. Returning None.")
            return None
        if f:
            try:
                f.close()
            except Exception:
                pass
        return False

    @staticmethod
    def FigureExportToPDF(figure, path, width=1920, height=1200, overwrite=False):
        """
        Exports the input plotly figure to a PDF file.

        Parameters
        ----------
        figure : plotly.graph_objs._figure.Figure
            The input plotly figure.
        path : str
            The input file path.
        width : int, optional
            The width of the exported image in pixels. Default is 1920.
        height : int , optional
            The height of the exported image in pixels. Default is 1200.
        overwrite : bool , optional
            If set to True the ouptut file will overwrite any pre-existing file. Otherwise, it won't.

        Returns
        -------
        bool
            True if the export operation is successful. False otherwise.

        """
        import os
        if not isinstance(figure, plotly.graph_objs._figure.Figure):
            print("Plotly.FigureExportToPDF - Error: The input figure is not a plolty figure. Returning None.")
            return None
        if not isinstance(path, str):
            print("Plotly.FigureExportToPDF - Error: The input path is not a string. Returning None.")
            return None
        # Make sure the file extension is .pdf
        ext = path[len(path)-4:len(path)]
        if ext.lower() != ".pdf":
            path = path+".pdf"
        
        if overwrite == False and os.path.exists(path):
            print("Plotly.FigureExportToPDF - Error: A file already exists at this location and overwrite is set to False. Returning None.")
            return None

        try:
            plotly.io.write_image(figure, path, format='pdf', scale=1, width=width, height=height, validate=True, engine='auto')
            return True
        except Exception as exc:
            print(f"Plotly.FigureExportToPDF - Error: {exc}. Returning None.")
            return None
    
    @staticmethod
    def FigureExportToPNG(figure, path, width=1920, height=1200, overwrite=False):
        """
        Exports the input plotly figure to a PNG file.

        Parameters
        ----------
        figure : plotly.graph_objs._figure.Figure
            The input plotly figure.
        path : str
            The input file path.
        width : int, optional
            The width of the exported image in pixels. Default is 1920.
        height : int , optional
            The height of the exported image in pixels. Default is 1200.
        overwrite : bool , optional
            If set to True the ouptut file will overwrite any pre-existing file. Otherwise, it won't.

        Returns
        -------
        bool
            True if the export operation is successful. False otherwise.

        """
        import os
        if not isinstance(figure, plotly.graph_objs._figure.Figure):
            print("Plotly.FigureExportToPNG - Error: The input figure is not a plolty figure. Returning None.")
            return None
        if not isinstance(path, str):
            print("Plotly.FigureExportToPNG - Error: The input path is not a string. Returning None.")
            return None
        # Make sure the file extension is .png
        ext = path[len(path)-4:len(path)]
        if ext.lower() != ".png":
            path = path+".png"
        
        if overwrite == False and os.path.exists(path):
            print("Plotly.FigureExportToPNG - Error: A file already exists at this location and overwrite is set to False. Returning None.")
            return None

        try:
            plotly.io.write_image(figure, path, format='png', scale=1, width=width, height=height, validate=True, engine='auto')
            return True
        except Exception as exc:
            print(f"Plotly.FigureExportToPNG - Error: {exc}. Returning None.")
            return None
    
    @staticmethod
    def FigureExportToSVG(figure, path, width=1920, height=1200, overwrite=False):
        """
        Exports the input plotly figure to a SVG file.

        Parameters
        ----------
        figure : plotly.graph_objs._figure.Figure
            The input plotly figure.
        path : str
            The input file path.
        width : int, optional
            The width of the exported image in pixels. Default is 1920.
        height : int , optional
            The height of the exported image in pixels. Default is 1200.
        overwrite : bool , optional
            If set to True the ouptut file will overwrite any pre-existing file. Otherwise, it won't.

        Returns
        -------
        bool
            True if the export operation is successful. False otherwise.

        """
        import os
        if not isinstance(figure, plotly.graph_objs._figure.Figure):
            print("Plotly.FigureExportToSVG - Error: The input figure is not a plolty figure. Returning None.")
            return None
        if not isinstance(path, str):
            print("Plotly.FigureExportToSVG - Error: The input path is not a string. Returning None.")
            return None
        # Make sure the file extension is .svg
        ext = path[len(path)-4:len(path)]
        if ext.lower() != ".svg":
            path = path+".svg"
        
        if overwrite == False and os.path.exists(path):
            print("Plotly.FigureExportToSVG - Error: A file already exists at this location and overwrite is set to False. Returning None.")
            return None

        try:
            plotly.io.write_image(figure, path, format='svg', scale=1, width=width, height=height, validate=True, engine='auto')
            return True
        except Exception as exc:
            print(f"Plotly.FigureExportToSVG - Error: {exc}. Returning None.")
            return None
    
    @staticmethod
    def SetCamera(figure, camera=None, center=None, up=None, projection="perspective"):
        """
        Sets the camera for the input figure.

        Parameters
        ----------
        figure : plotly.graph_objs._figure.Figure
            The input plotly figure.
        camera : list , optional
            The desired location of the camera. Default is [-1.25, -1.25, 1.25].
        center : list , optional
            The desired center (camera target). Default is [0, 0, 0].
        up : list , optional
            The desired up vector. Default is [0, 0, 1].
        projection : str , optional
            The desired type of projection. The options are "orthographic" or "perspective". It is case insensitive. Default is "perspective"
        
        Returns
        -------
        plotly.graph_objs._figure.Figure
            The updated figure

        """
        if not Plotly._plotly_available(silent=True):
            return None
        if not isinstance(figure, plotly.graph_objs._figure.Figure):
            return None
        if not isinstance(camera, list) or len(camera) < 3:
            camera = [-1.25, -1.25, 1.25]
        if not isinstance(center, list) or len(center) < 3:
            center = [0, 0, 0]
        if not isinstance(up, list) or len(up) < 3:
            up = [0, 0, 1]
        projection = str(projection or "perspective").lower()
        if "ortho" in projection:
            projection = "orthographic"
        else:
            projection = "perspective"
        scene_camera = dict(
        up=dict(x=up[0], y=up[1], z=up[2]),
        eye=dict(x=camera[0], y=camera[1], z=camera[2]),
        center=dict(x=center[0], y=center[1], z=center[2]),
        projection=dict(type=projection)
        )
        figure.update_layout(scene_camera=scene_camera)
        return figure

    @staticmethod
    def Show(figure, camera=None, center=None, up=None, renderer=None, projection="perspective"):
        """
        Shows the input figure.

        Parameters
        ----------
        figure : plotly.graph_objs._figure.Figure
            The input plotly figure.
        camera : list , optional
            The desired location of the camera. Default is [0, 0, 0].
        center : list , optional
            The desired center (camera target). Default is [0, 0, 0].
        up : list , optional
            The desired up vector. Default is [0, 0, 1].
        renderer : str , optional
            The desired renderer. See Plotly.Renderers(). If set to None, the code will attempt to discover the most suitable renderer. Default is None.
        projection : str, optional
            The desired type of projection. The options are "orthographic" or "perspective". It is case insensitive. Default is "perspective"

        
        Returns
        -------
        None
            
        """

        if not Plotly._plotly_available(silent=False):
            return None
        if figure == None:
            print("Plotly.Show - Error: The input is NULL. Returning None.")
            return None
        if not isinstance(camera, list) or len(camera) < 3:
            camera = [-1.25, -1.25, 1.25]
        if not isinstance(center, list) or len(center) < 3:
            center = [0, 0, 0]
        if not isinstance(up, list) or len(up) < 3:
            up = [0, 0, 1]
        if not isinstance(figure, plotly.graph_objs._figure.Figure):
            print("Plotly.Show - Error: The input is not a figure. Returning None.")
            return None
        if renderer == None:
            renderer = Plotly.Renderer()
        if not isinstance(renderer, str) or not renderer.lower() in Plotly.Renderers():
            print("Plotly.Show - Error: The input renderer is not in the approved list of renderers. Returning None.")
            return None
        # Set up camera projection
        if "ortho" in projection.lower():
            camera_settings = dict(eye=dict(x=camera[0], y=camera[1], z=camera[2]),
                                center=dict(x=center[0], y=center[1], z=center[2]),
                                up=dict(x=up[0], y=up[1], z=up[2]),
                                projection=dict(type="orthographic"))
        else:
            camera_settings = dict(eye=dict(x=camera[0], y=camera[1], z=camera[2]),
                                center=dict(x=center[0], y=center[1], z=center[2]),
                                up=dict(x=up[0], y=up[1], z=up[2]),
                                projection=dict(type="perspective"))

        figure.update_layout(
            scene_camera = camera_settings,
            scene=dict(aspectmode="data"),
            autosize=True,
            margin=dict(l=40, r=40, t=40, b=40)
            )
        if renderer.lower() == "offline":
            ofl.plot(figure)
        else:
            figure.show(renderer=renderer)
        return None

    @staticmethod
    def Renderer():
        """
        Return the renderer most suitable for the environment in which the script is running.

        Parameters
        ----------

        Returns
        -------
        str
            The most suitable renderer type for the environment in which the script is running.
            Currently, this is limited to:
            - "vscode" if running in Visual Studio Code
            - "colab" if running in Google Colab
            - "iframe" if running in jupyter notebook or jupyterlab
            - "browser" if running in anything else
        """
        import sys
        import os
        
        if 'VSCODE_PID' in os.environ:
            return 'vscode'
        elif "google.colab" in sys.modules:
            return "colab"
        elif "ipykernel" in sys.modules:
            return "iframe" #works for jupyter notebook and jupyterlab
        else:
            return "browser"

    @staticmethod
    def Renderers():
        """
        Returns a list of the available plotly renderers.

        Parameters
        ----------
        
        Returns
        -------
        list
            The list of the available plotly renderers.

        """
        return ['plotly_mimetype', 'jupyterlab', 'nteract', 'vscode',
         'notebook', 'notebook_connected', 'kaggle', 'azure', 'colab',
         'cocalc', 'databricks', 'json', 'png', 'jpeg', 'jpg', 'svg',
         'pdf', 'browser', 'firefox', 'chrome', 'chromium', 'iframe',
         'iframe_connected', 'sphinx_gallery', 'sphinx_gallery_png', 'offline']

    @staticmethod
    def ExportToImage(figure, path, format="png", width="1920", height="1080"):
        """
        Exports the plotly figure to an image.

        Parameters
        ----------
        figure : plotly.graph_objs._figure.Figure
            The input plotly figure.
        path : str
            The image file path.
        format : str , optional
            The desired format. This can be any of "jpg", "jpeg", "pdf", "png", "svg", or "webp". It is case insensitive. Default is "png". 
        width : int , optional
            The width in pixels of the figure. The default value is 1920.
        height : int , optional
            The height in pixels of the figure. The default value is 1080.
        
        Returns
        -------
        bool
            True if the image was exported sucessfully. False otherwise.

        """
        if not isinstance(figure, plotly.graph_objs._figure.Figure):
            return None
        if not isinstance(path, str):
            return None
        if not format.lower() in ["jpg", "jpeg", "pdf", "png", "svg", "webp"]:
            return None
        returnStatus = False
        try:
            plotly.io.write_image(figure, path, format=format.lower(), scale=None, width=width, height=height, validate=True, engine='auto')
            returnStatus = True
        except:
            returnStatus = False
        return returnStatus
