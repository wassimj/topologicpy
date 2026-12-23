# Copyright (C) 2026
# Wassim Jabi <wassim.jabi@gmail.com>
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Lesser General Public License as published by the Free
# Software Foundation, either version 3.0 of the License, or (at your option)
# any later version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License for more
# details.
#
# You should have received a copy of the GNU Lesser General Public License along
# with this program. If not, see <https://www.gnu.org/licenses/>.

from __future__ import annotations

from ._csg_lineage import capture, materialise_record


class Lineage:
    """Exact source-to-result history recorded by native operations.

    A kernel that does not record native history omits this namespace. Shared
    code then reports provenance as unsupported.
    """

    # Context manager: (operation_node, role_nodes, *, stage=0, sink=None).
    Capture = staticmethod(capture)
    # Turn one captured record into its public form.
    MaterialiseRecord = staticmethod(materialise_record)
