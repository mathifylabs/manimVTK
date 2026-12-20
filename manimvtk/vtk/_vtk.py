"""Loads the parts of VTK that writing files needs.

``import vtk`` loads all of VTK, including the parts that draw, and takes about a second.
An export needs nine classes from four of its modules, which load in a fraction of that.
"""

from __future__ import annotations

from functools import cache
from types import SimpleNamespace

__all__ = ["load_vtk_for_files"]


@cache
def load_vtk_for_files() -> SimpleNamespace:
    """Return the VTK classes that an export uses, as attributes of one object."""
    try:
        from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
        from vtkmodules.vtkCommonCore import vtkFloatArray, vtkPoints
        from vtkmodules.vtkCommonDataModel import (
            vtkCellArray,
            vtkCompositeDataSet,
            vtkMultiBlockDataSet,
            vtkPolyData,
        )
        from vtkmodules.vtkFiltersCore import vtkAppendPolyData
        from vtkmodules.vtkIOXML import vtkXMLMultiBlockDataWriter, vtkXMLPolyDataWriter
    except ImportError as e:
        raise ImportError(
            "VTK is required for VTK export. Install it with: pip install vtk"
        ) from e
    return SimpleNamespace(
        numpy_to_vtk=numpy_to_vtk,
        numpy_to_vtkIdTypeArray=numpy_to_vtkIdTypeArray,
        vtkAppendPolyData=vtkAppendPolyData,
        vtkCellArray=vtkCellArray,
        vtkCompositeDataSet=vtkCompositeDataSet,
        vtkFloatArray=vtkFloatArray,
        vtkMultiBlockDataSet=vtkMultiBlockDataSet,
        vtkPoints=vtkPoints,
        vtkPolyData=vtkPolyData,
        vtkXMLMultiBlockDataWriter=vtkXMLMultiBlockDataWriter,
        vtkXMLPolyDataWriter=vtkXMLPolyDataWriter,
    )
