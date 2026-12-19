"""Tests for VTK Exporter - exporting Manim scenes to VTK file formats."""

from __future__ import annotations

import json

from manimvtk import Circle, Dot, Square
from manimvtk.vtk import VTKExporter


class TestVTKExporterInitialization:
    """Tests for VTKExporter initialization."""

    def test_exporter_creates_output_directory(self, tmp_path):
        """Test that the exporter creates the output directory."""
        output_dir = tmp_path / "vtk_output"
        exporter = VTKExporter(output_dir, "TestScene")

        assert output_dir.exists()
        assert exporter.output_dir == output_dir
        assert exporter.scene_name == "TestScene"

    def test_exporter_initial_state(self, tmp_path):
        """Test the initial state of the exporter."""
        exporter = VTKExporter(tmp_path, "TestScene")

        assert exporter.frames == []


class TestExportMobject:
    """Tests for exporting individual mobjects."""

    def test_export_circle(self, tmp_path):
        """Test exporting a Circle mobject."""
        exporter = VTKExporter(tmp_path, "TestScene")
        circle = Circle(radius=1.0)

        filepath = exporter.export_mobject(circle)

        assert filepath.exists()
        assert filepath.suffix == ".vtp"
        assert "Circle" in filepath.name

    def test_export_square(self, tmp_path):
        """Test exporting a Square mobject."""
        exporter = VTKExporter(tmp_path, "TestScene")
        square = Square(side_length=2.0)

        filepath = exporter.export_mobject(square)

        assert filepath.exists()
        assert filepath.suffix == ".vtp"

    def test_export_with_custom_filename(self, tmp_path):
        """Test exporting with a custom filename."""
        exporter = VTKExporter(tmp_path, "TestScene")
        circle = Circle()

        filepath = exporter.export_mobject(circle, filename="my_circle.vtp")

        assert filepath.exists()
        assert filepath.name == "my_circle.vtp"

    def test_export_without_extension(self, tmp_path):
        """Test that .vtp extension is added if missing."""
        exporter = VTKExporter(tmp_path, "TestScene")
        circle = Circle()

        filepath = exporter.export_mobject(circle, filename="my_circle")

        assert filepath.suffix == ".vtp"


class TestExportSceneStatic:
    """Tests for static scene export."""

    def test_export_empty_scene(self, tmp_path):
        """Test exporting an empty scene."""
        exporter = VTKExporter(tmp_path, "EmptyScene")

        filepath = exporter.export_scene_static([])

        assert filepath.exists()
        assert filepath.suffix == ".vtm"

    def test_export_single_mobject_scene(self, tmp_path):
        """Test exporting a scene with a single mobject."""
        exporter = VTKExporter(tmp_path, "SingleScene")
        circle = Circle()

        filepath = exporter.export_scene_static([circle])

        assert filepath.exists()
        assert filepath.suffix == ".vtm"

    def test_export_multiple_mobjects_scene(self, tmp_path):
        """Test exporting a scene with multiple mobjects."""
        exporter = VTKExporter(tmp_path, "MultiScene")
        circle = Circle()
        square = Square()
        dot = Dot()

        filepath = exporter.export_scene_static([circle, square, dot])

        assert filepath.exists()
        assert filepath.suffix == ".vtm"

    def test_export_with_custom_filename(self, tmp_path):
        """Test exporting scene with custom filename."""
        exporter = VTKExporter(tmp_path, "TestScene")
        circle = Circle()

        filepath = exporter.export_scene_static([circle], filename="custom.vtm")

        assert filepath.exists()


class TestExportTimeSeries:
    """Tests for time series frame export."""

    def test_export_single_frame(self, tmp_path):
        """Test exporting a single frame."""
        exporter = VTKExporter(tmp_path, "TimeSeriesScene")
        circle = Circle()

        filepath = exporter.export_frame([circle], time=0.0)

        assert filepath.exists()
        assert filepath.suffix == ".vtm"
        assert "00000" in filepath.name
        assert len(exporter.frames) == 1

    def test_export_multiple_frames(self, tmp_path):
        """Test exporting multiple frames."""
        exporter = VTKExporter(tmp_path, "TimeSeriesScene")
        circle = Circle()

        files = [
            exporter.export_frame([circle.shift([1, 0, 0])], time=i * 0.1)
            for i in range(5)
        ]

        assert [time for time, _ in exporter.frames] == [i * 0.1 for i in range(5)]
        assert len(set(files)) == 5
        assert all(path.exists() for path in files)

    def test_equal_frames_share_a_file(self, tmp_path):
        """Test that a pause does not write the same thing again."""
        exporter = VTKExporter(tmp_path, "TimeSeriesScene")

        files = [exporter.export_frame([Circle()], time=i) for i in range(3)]

        assert len(set(files)) == 1
        assert len(list(tmp_path.rglob("*.vtp"))) == 1


class TestWritePVD:
    """Tests for PVD (ParaView Data) file generation."""

    def test_write_pvd_empty(self, tmp_path):
        """Test writing an empty PVD file."""
        exporter = VTKExporter(tmp_path, "TestScene")

        pvd_path = exporter.write_pvd()

        assert pvd_path.exists()
        assert pvd_path.suffix == ".pvd"

        content = pvd_path.read_text()
        assert 'type="Collection"' in content

    def test_write_pvd_with_frames(self, tmp_path):
        """Test writing PVD with frame references."""
        exporter = VTKExporter(tmp_path, "TestScene")
        circle = Circle()

        for i in range(3):
            exporter.export_frame([circle.shift([1, 0, 0])], time=i * 0.1)

        pvd_path = exporter.write_pvd()

        assert pvd_path.exists()
        content = pvd_path.read_text()

        # Check that all frame files are referenced
        assert "DataSet timestep" in content
        assert "00000.vtm" in content
        assert "00001.vtm" in content
        assert "00002.vtm" in content

    def test_write_pvd_with_custom_filename(self, tmp_path):
        """Test writing PVD with custom filename."""
        exporter = VTKExporter(tmp_path, "TestScene")

        pvd_path = exporter.write_pvd(filename="custom.pvd")

        assert pvd_path.name == "custom.pvd"

    def test_write_pvd_adds_extension(self, tmp_path):
        """Test that .pvd extension is added if missing."""
        exporter = VTKExporter(tmp_path, "TestScene")

        pvd_path = exporter.write_pvd(filename="custom")

        assert pvd_path.suffix == ".pvd"


class TestResetTimeSeries:
    """Tests for resetting time series state."""

    def test_reset_clears_frame_count(self, tmp_path):
        """Test that reset clears frame count."""
        exporter = VTKExporter(tmp_path, "TestScene")
        circle = Circle()

        for i in range(5):
            exporter.export_frame([circle], time=i * 0.1)

        exporter.reset_time_series()

        assert exporter.frames == []


class TestGenerateHTMLViewer:
    """Tests for the web page that shows an export."""

    def test_page_contains_the_scene(self, tmp_path):
        exporter = VTKExporter(tmp_path, "TestScene")
        exporter.export_scene_static([Circle()])

        page = exporter.generate_html_viewer()

        assert page == tmp_path / "TestScene_viewer.html"
        content = page.read_text()
        assert content.startswith("<!DOCTYPE html>")
        assert "<title>TestScene</title>" in content
        assert 'id="manimvtk-data"' in content
        assert "__" not in content.split("<script")[0], "a placeholder is left"

    def test_linked_page_names_its_file(self, tmp_path):
        exporter = VTKExporter(tmp_path, "TestScene")
        exporter.export_frame([Circle()], time=0)
        exporter.write_pvd()

        content = exporter.generate_html_viewer(embed=False).read_text()

        assert 'data-source="animation.json"' in content
        assert 'id="manimvtk-data"' not in content

    def test_scene_cannot_break_out_of_the_page(self, tmp_path):
        """Names end up inside the page, so they must not be read as HTML."""
        from manimvtk.vtk.web_viewer import _json_inside_page, _script_inside_page

        nasty = {"name": "</script><script>alert(1)</script><!--"}
        packed = _json_inside_page(json.dumps(nasty))
        assert "<" not in packed
        assert json.loads(packed) == nasty
        script = _script_inside_page("a</script>b </SCRIPT> <!-- /^\\s*</.test(x)")
        assert "</script" not in script.lower()
        assert "<!--" not in script
        assert "/^\\s*</.test(x)" in script, "other code must stay as it is"

        # The name is also a file name, and Windows refuses < > and " there.
        exporter = VTKExporter(tmp_path, "A&b")
        exporter.export_scene_static([Circle()])
        content = exporter.generate_html_viewer().read_text()
        assert "<title>A&amp;b</title>" in content


def test_export_loads_only_the_parts_of_vtk_that_write_files(tmp_path):
    """Loading all of VTK takes about a second, and an export has no use for most of it."""
    import subprocess
    import sys

    script = (
        "import sys\n"
        "from manimvtk import Circle, Sphere\n"
        "from manimvtk.vtk import VTKExporter\n"
        "exporter = VTKExporter(sys.argv[1], 'Small')\n"
        "exporter.export_scene_static([Circle(), Sphere()])\n"
        "exporter.generate_html_viewer()\n"
        "assert 'vtk' not in sys.modules, 'all of VTK was loaded'\n"
        "drawing = [m for m in sys.modules if m.startswith('vtkmodules.vtkRendering')]\n"
        "assert not drawing, drawing\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr


class TestVTKFileContent:
    """Tests that verify the content of exported VTK files."""

    def test_exported_file_is_valid_xml(self, tmp_path):
        """Test that exported .vtp file is valid XML."""
        import xml.etree.ElementTree as ET

        exporter = VTKExporter(tmp_path, "TestScene")
        circle = Circle()

        filepath = exporter.export_mobject(circle)

        # Should be parseable XML
        tree = ET.parse(filepath)
        root = tree.getroot()
        assert root.tag == "VTKFile"

    def test_multiblock_file_is_valid_xml(self, tmp_path):
        """Test that exported .vtm file is valid XML."""
        import xml.etree.ElementTree as ET

        exporter = VTKExporter(tmp_path, "TestScene")
        circle = Circle()
        square = Square()

        filepath = exporter.export_scene_static([circle, square])

        # Should be parseable XML
        tree = ET.parse(filepath)
        root = tree.getroot()
        assert root.tag == "VTKFile"


class TestVGroupExport:
    """Tests for VGroup (grouped mobjects) export functionality."""

    def test_export_vgroup_with_circles(self, tmp_path):
        """Test exporting a VGroup of circles produces valid output."""
        from manimvtk import VGroup

        exporter = VTKExporter(tmp_path, "VGroupTest")
        shapes = VGroup()
        for _ in range(3):
            shapes.add(Circle(radius=0.5))

        filepath = exporter.export_scene_static([shapes])

        assert filepath.exists()
        assert filepath.suffix == ".vtm"
        # Check file has content (not empty)
        assert filepath.stat().st_size > 0

    def test_export_vgroup_has_geometry(self, tmp_path):
        """Test that exported VGroup file contains actual geometry data."""
        import xml.etree.ElementTree as ET

        from manimvtk import VGroup

        exporter = VTKExporter(tmp_path, "VGroupTest")
        shapes = VGroup(Circle(radius=0.5), Square(side_length=1.0))

        filepath = exporter.export_scene_static([shapes])

        # Parse the only object's file to verify it has points
        tree = ET.parse(tmp_path / "VGroupTest_final" / "VGroupTest_final_0.vtp")
        root = tree.getroot()
        assert root.tag == "VTKFile"

        # Find the Points element and verify it has data
        polydata = root.find(".//PolyData")
        assert polydata is not None
        piece = polydata.find("Piece")
        assert piece is not None
        num_points = int(piece.get("NumberOfPoints", "0"))
        assert num_points > 0  # VGroup should have exported child geometry

    def test_export_nested_vgroup(self, tmp_path):
        """Test exporting nested VGroups (groups containing groups)."""
        from manimvtk import Triangle, VGroup

        exporter = VTKExporter(tmp_path, "NestedVGroupTest")

        group1 = VGroup(Circle(radius=0.5), Square(side_length=1))
        group2 = VGroup(Triangle())
        all_shapes = VGroup(group1, group2)

        filepath = exporter.export_scene_static([all_shapes])

        assert filepath.exists()
        assert filepath.suffix == ".vtm"
        assert filepath.stat().st_size > 0

    def test_export_multiple_vgroups_as_multiblock(self, tmp_path):
        """Test exporting multiple VGroups creates a MultiBlock file."""
        from manimvtk import VGroup

        exporter = VTKExporter(tmp_path, "MultiVGroupTest")

        vg1 = VGroup(Circle(radius=0.3), Circle(radius=0.4))
        vg2 = VGroup(Square(side_length=0.5))

        filepath = exporter.export_scene_static([vg1, vg2])

        assert filepath.exists()
        assert filepath.suffix == ".vtm"

    def test_export_vgroup_time_series(self, tmp_path):
        """Test VGroup export works in time series mode."""
        from manimvtk import VGroup

        exporter = VTKExporter(tmp_path, "TimeSeriesVGroup")
        shapes = VGroup(Circle(radius=0.5), Square(side_length=1))

        # Export multiple frames
        for i in range(3):
            filepath = exporter.export_frame([shapes], time=i * 0.1)
            assert filepath.exists()
            assert filepath.stat().st_size > 0

        pvd_path = exporter.write_pvd()
        assert pvd_path.exists()
        assert "TimeSeriesVGroup_00000.vtm" in pvd_path.read_text()

    def test_export_empty_vgroup(self, tmp_path):
        """Test exporting an empty VGroup doesn't crash."""
        from manimvtk import VGroup

        exporter = VTKExporter(tmp_path, "EmptyVGroupTest")
        empty_group = VGroup()

        filepath = exporter.export_scene_static([empty_group])

        assert filepath.exists()
        # Empty VGroup should produce an entry file without objects


class TestExportingFramesAgain:
    """A new time series replaces the frames of the last one."""

    def test_old_frames_are_removed(self, tmp_path):
        for count in (5, 2):
            exporter = VTKExporter(tmp_path, "Again")
            for i in range(count):
                exporter.export_frame([Circle().shift([i, 0, 0])], time=i)
        assert len(list(tmp_path.rglob("*.vtp"))) == 2
        assert sorted(path.name for path in tmp_path.rglob("*.vtm")) == [
            "Again_00000.vtm",
            "Again_00001.vtm",
        ]

    def test_frames_of_older_versions_are_removed(self, tmp_path):
        for name in ("Again_00000.vtp", "Again_00001.vtp", "Again_notes.vtp"):
            (tmp_path / name).write_text("old")
        VTKExporter(tmp_path, "Again").export_frame([Circle()], time=0)
        assert [path.name for path in tmp_path.glob("*.vtp")] == ["Again_notes.vtp"]

    def test_helpers_do_not_remove_colors(self, tmp_path):
        from manimvtk import ValueTracker

        VTKExporter(tmp_path, "Helper").export_frame(
            [Circle(), ValueTracker(1)], time=0
        )
        (circle,) = tmp_path.rglob("*.vtp")
        assert 'Name="Colors"' in circle.read_text()


def test_images_cause_a_warning(manim_caplog):
    import numpy as np

    from manimvtk import ImageMobject
    from manimvtk.vtk import mobject_to_vtk_polydata

    image = ImageMobject(np.zeros((2, 2), dtype=np.uint8))
    assert mobject_to_vtk_polydata(image).GetNumberOfPoints() == 0
    assert "does not support images" in manim_caplog.text
