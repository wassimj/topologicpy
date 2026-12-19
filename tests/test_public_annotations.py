# Copyright (C) 2026
# Wassim Jabi
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Lesser General Public License as published by the Free
# Software Foundation, either version 3.0 of the License, or (at your option) any
# later version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License for more
# details.

"""
The annotations of every public method must resolve.

With ``from __future__ import annotations`` an annotation is stored as a string,
so a typo such as ``silent: biool`` never fails on import or on call. It fails
wherever annotations are evaluated: typing.get_type_hints, Sphinx type hints,
IDEs and type checkers. This test evaluates them for every public method of
every public class in the top-level topologicpy modules. Modules that cannot be
imported because an optional dependency is missing are skipped.
"""

import contextlib
import importlib
import inspect
import io
import pkgutil
import typing
import warnings

import topologicpy


def _public_methods():
    for info in pkgutil.iter_modules(topologicpy.__path__):
        if info.ispkg or info.name.startswith("_"):
            continue
        module_name = f"topologicpy.{info.name}"
        try:
            # Some modules print or warn on import when an optional dependency is missing.
            with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                module = importlib.import_module(module_name)
        except (ImportError, OSError):
            continue
        for class_name, cls in vars(module).items():
            if class_name.startswith("_") or not inspect.isclass(cls) or cls.__module__ != module_name:
                continue
            for name, member in vars(cls).items():
                if name.startswith("_"):
                    continue
                function = getattr(member, "__func__", member)
                if inspect.isfunction(function) and function.__annotations__:
                    yield f"{module_name}.{class_name}.{name}", function


def test_public_method_annotations_resolve():
    checked, failures = 0, []
    for qualified_name, function in _public_methods():
        checked += 1
        try:
            typing.get_type_hints(function)
        except Exception as error:
            failures.append(f"{qualified_name}: {type(error).__name__}: {error}")
    assert checked > 1000
    assert failures == []
