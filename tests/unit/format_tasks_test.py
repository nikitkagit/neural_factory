import os
import tempfile
import shutil
import pytest
from src.tasks.format_tasks import ExtractSpecFilesTask, ParseChangesListTask


# ---------------------------------------------------------------------------
# TestParseChangesListTask
# ---------------------------------------------------------------------------

class TestParseChangesListTask:
    """Tests for ParseChangesListTask."""

    def test_run_with_valid_blocks(self):
        """Checks that run with valid raw_changes_list returns list of dicts with filepath, search, replace."""
        task = ParseChangesListTask(task_id="test")
        raw = (
            "[/path/to/file.py]\n"
            "[SEARCH]\n"
            "old code\n"
            "[REPLACE]\n"
            "new code\n"
        )
        result = task.run({"raw_changes_list": raw})

        assert len(result) == 1
        assert result[0]["filepath"] == "/path/to/file.py"
        assert result[0]["search"] == "old code"
        assert result[0]["replace"] == "new code"

    def test_run_with_no_blocks(self):
        """Checks that run with response without blocks returns empty list."""
        task = ParseChangesListTask(task_id="test")
        result = task.run({"raw_changes_list": "OK"})
        assert result == []

    def test_run_with_malformed_blocks(self):
        """Checks that run skips malformed blocks and returns only valid ones."""
        task = ParseChangesListTask(task_id="test")
        raw = (
            "[/path/to/valid.py]\n"
            "[SEARCH]\n"
            "valid search\n"
            "[REPLACE]\n"
            "valid replace\n"
            "[/path/to/malformed.py]\n"
            "[SEARCH]\n"
            "missing replace\n"
            "[/path/to/valid2.py]\n"
            "[SEARCH]\n"
            "valid2 search\n"
            "[REPLACE]\n"
            "valid2 replace\n"
        )
        result = task.run({"raw_changes_list": raw})

        assert len(result) == 2
        assert result[0]["filepath"] == "/path/to/valid.py"
        assert result[1]["filepath"] == "/path/to/valid2.py"

    def test_run_missing_raw_response(self):
        """Checks that missing raw_changes_list raises ValueError."""
        task = ParseChangesListTask(task_id="test")
        with pytest.raises(ValueError, match="Input must contain 'raw_changes_list' \\(str\\)\\."):
            task.run({})

    def test_run_non_string_raw_response(self):
        """Checks that non-string raw_changes_list raises ValueError."""
        task = ParseChangesListTask(task_id="test")
        with pytest.raises(ValueError, match="Input must contain 'raw_changes_list' \\(str\\)\\."):
            task.run({"raw_changes_list": 123})

    def test_run_empty_raw_response(self):
        """Checks that empty string raw_changes_list returns empty list."""
        task = ParseChangesListTask(task_id="test")
        result = task.run({"raw_changes_list": ""})
        assert result == []

    def test_parse_search_replace_blocks_static(self):
        """Checks that _parse_search_replace_blocks is a static method and parses one block correctly."""
        text = (
            "[/path/to/file.py]\n"
            "[SEARCH]\n"
            "old code\n"
            "[REPLACE]\n"
            "new code\n"
        )
        result = ParseChangesListTask._parse_search_replace_blocks(text)
        assert len(result) == 1
        assert result[0]["filepath"] == "/path/to/file.py"
        assert result[0]["search"] == "old code"
        assert result[0]["replace"] == "new code"

    def test_parse_search_replace_blocks_multiple(self):
        """Checks that _parse_search_replace_blocks parses multiple blocks correctly."""
        text = (
            "[/path/to/a.py]\n"
            "[SEARCH]\n"
            "old a\n"
            "[REPLACE]\n"
            "new a\n"
            "[/path/to/b.py]\n"
            "[SEARCH]\n"
            "old b\n"
            "[REPLACE]\n"
            "new b\n"
        )
        result = ParseChangesListTask._parse_search_replace_blocks(text)
        assert len(result) == 2
        assert result[0]["filepath"] == "/path/to/a.py"
        assert result[1]["filepath"] == "/path/to/b.py"

    def test_parse_search_replace_blocks_no_blocks(self):
        """Checks that _parse_search_replace_blocks returns empty list for text without blocks."""
        result = ParseChangesListTask._parse_search_replace_blocks("Just some random text")
        assert result == []

    def test_parse_search_replace_blocks_malformed(self):
        """Checks that _parse_search_replace_blocks skips blocks without [REPLACE] and returns only complete ones."""
        text = (
            "[/path/to/valid.py]\n"
            "[SEARCH]\n"
            "valid search\n"
            "[REPLACE]\n"
            "valid replace\n"
            "[/path/to/malformed.py]\n"
            "[SEARCH]\n"
            "missing replace\n"
            "[/path/to/valid2.py]\n"
            "[SEARCH]\n"
            "valid2 search\n"
            "[REPLACE]\n"
            "valid2 replace\n"
        )
        result = ParseChangesListTask._parse_search_replace_blocks(text)
        assert len(result) == 2
        assert result[0]["filepath"] == "/path/to/valid.py"
        assert result[1]["filepath"] == "/path/to/valid2.py"


class TestExtractSpecFilesTask:

    def test_extract_paths_from_specification_with_various_formats(self):
        task = ExtractSpecFilesTask(task_id="test_task")
        spec = (
            "## Необходимые файлы\n"
            "/etc/hosts\n"
            "src/main.py\n"
            '"docs/readme.md"\n'
            "- lib/utils.py\n"
            "1. config/settings.json\n"
            "## Изменяемые файлы\n"
            "src/app.py\n"
        )

        # Create temporary project directory
        tmp_dir = tempfile.mkdtemp()
        try:
            # Create files that exist (skip /etc/hosts as it's absolute and exists on most systems)
            os.makedirs(os.path.join(tmp_dir, "src"), exist_ok=True)
            os.makedirs(os.path.join(tmp_dir, "docs"), exist_ok=True)
            os.makedirs(os.path.join(tmp_dir, "lib"), exist_ok=True)
            os.makedirs(os.path.join(tmp_dir, "config"), exist_ok=True)
            open(os.path.join(tmp_dir, "src", "main.py"), "w").close()
            open(os.path.join(tmp_dir, "docs", "readme.md"), "w").close()
            open(os.path.join(tmp_dir, "lib", "utils.py"), "w").close()
            open(os.path.join(tmp_dir, "config", "settings.json"), "w").close()
            open(os.path.join(tmp_dir, "src", "app.py"), "w").close()

            result = task.run({"specification": spec, "project_path": tmp_dir})
            file_paths = result[0]["file_paths"]

            # Check that /etc/hosts is included if it exists
            expected_paths = [
                os.path.normpath(os.path.join(tmp_dir, "config", "settings.json")),
                os.path.normpath(os.path.join(tmp_dir, "docs", "readme.md")),
                os.path.normpath(os.path.join(tmp_dir, "lib", "utils.py")),
                os.path.normpath(os.path.join(tmp_dir, "src", "app.py")),
                os.path.normpath(os.path.join(tmp_dir, "src", "main.py")),
            ]
            if os.path.isfile("/etc/hosts"):
                expected_paths.insert(0, "/etc/hosts")

            assert file_paths == sorted(expected_paths), f"Expected {sorted(expected_paths)}, got {file_paths}"
        finally:
            shutil.rmtree(tmp_dir)

    def test_only_extracts_from_required_sections(self):
        task = ExtractSpecFilesTask(task_id="test_task")
        spec = (
            "## Необходимые файлы\n"
            "src/main.py\n"
            "## Изменяемые файлы\n"
            "src/app.py\n"
            "## Описание\n"
            "src/other.py\n"
        )

        tmp_dir = tempfile.mkdtemp()
        try:
            os.makedirs(os.path.join(tmp_dir, "src"), exist_ok=True)
            open(os.path.join(tmp_dir, "src", "main.py"), "w").close()
            open(os.path.join(tmp_dir, "src", "app.py"), "w").close()
            open(os.path.join(tmp_dir, "src", "other.py"), "w").close()

            result = task.run({"specification": spec, "project_path": tmp_dir})
            file_paths = result[0]["file_paths"]

            expected = sorted([
                os.path.normpath(os.path.join(tmp_dir, "src", "main.py")),
                os.path.normpath(os.path.join(tmp_dir, "src", "app.py")),
            ])
            assert file_paths == expected, f"Expected {expected}, got {file_paths}"
        finally:
            shutil.rmtree(tmp_dir)

    def test_filters_non_existent_files(self):
        task = ExtractSpecFilesTask(task_id="test_task")
        spec = (
            "## Необходимые файлы\n"
            "exists.py\n"
            "missing.py\n"
        )

        tmp_dir = tempfile.mkdtemp()
        try:
            open(os.path.join(tmp_dir, "exists.py"), "w").close()

            result = task.run({"specification": spec, "project_path": tmp_dir})
            file_paths = result[0]["file_paths"]

            expected = [os.path.normpath(os.path.join(tmp_dir, "exists.py"))]
            assert file_paths == expected, f"Expected {expected}, got {file_paths}"
        finally:
            shutil.rmtree(tmp_dir)

    def test_removes_duplicate_paths(self):
        task = ExtractSpecFilesTask(task_id="test_task")
        spec = (
            "## Необходимые файлы\n"
            "src/file.py\n"
            "## Изменяемые файлы\n"
            "src/file.py\n"
        )

        tmp_dir = tempfile.mkdtemp()
        try:
            os.makedirs(os.path.join(tmp_dir, "src"), exist_ok=True)
            open(os.path.join(tmp_dir, "src", "file.py"), "w").close()

            result = task.run({"specification": spec, "project_path": tmp_dir})
            file_paths = result[0]["file_paths"]

            expected = [os.path.normpath(os.path.join(tmp_dir, "src", "file.py"))]
            assert file_paths == expected, f"Expected {expected}, got {file_paths}"
            assert len(file_paths) == 1, "Duplicate path should appear only once"
        finally:
            shutil.rmtree(tmp_dir)

    def test_sorts_paths_lexicographically(self):
        task = ExtractSpecFilesTask(task_id="test_task")
        spec = (
            "## Необходимые файлы\n"
            "z.py\n"
            "a.py\n"
            "m.py\n"
        )

        tmp_dir = tempfile.mkdtemp()
        try:
            for f in ["z.py", "a.py", "m.py"]:
                open(os.path.join(tmp_dir, f), "w").close()

            result = task.run({"specification": spec, "project_path": tmp_dir})
            file_paths = result[0]["file_paths"]

            expected = sorted([
                os.path.normpath(os.path.join(tmp_dir, "a.py")),
                os.path.normpath(os.path.join(tmp_dir, "m.py")),
                os.path.normpath(os.path.join(tmp_dir, "z.py")),
            ])
            assert file_paths == expected, f"Expected {expected}, got {file_paths}"
        finally:
            shutil.rmtree(tmp_dir)

    def test_raises_value_error_when_specification_missing(self):
        task = ExtractSpecFilesTask(task_id="test_task")
        with pytest.raises(ValueError, match="Missing required input field: 'specification'"):
            task.run({"project_path": "/tmp"})

    def test_raises_value_error_when_project_path_missing(self):
        task = ExtractSpecFilesTask(task_id="test_task")
        with pytest.raises(ValueError, match="Missing required input field: 'project_path'"):
            task.run({"specification": "## Необходимые файлы\n- file.txt"})

    def test_returns_empty_list_when_sections_absent_or_empty(self):
        task = ExtractSpecFilesTask(task_id="test_task")
        spec = "## Описание\nSome text without file sections."

        tmp_dir = tempfile.mkdtemp()
        try:
            result = task.run({"specification": spec, "project_path": tmp_dir})
            file_paths = result[0]["file_paths"]
            assert file_paths == [], f"Expected empty list, got {file_paths}"
        finally:
            shutil.rmtree(tmp_dir)

    def test_converts_relative_paths_using_project_path(self):
        task = ExtractSpecFilesTask(task_id="test_task")
        spec = "## Необходимые файлы\nsrc/file.py\n"

        tmp_dir = tempfile.mkdtemp()
        try:
            os.makedirs(os.path.join(tmp_dir, "src"), exist_ok=True)
            open(os.path.join(tmp_dir, "src", "file.py"), "w").close()

            result = task.run({"specification": spec, "project_path": tmp_dir})
            file_paths = result[0]["file_paths"]

            expected = [os.path.normpath(os.path.join(tmp_dir, "src", "file.py"))]
            assert file_paths == expected, f"Expected {expected}, got {file_paths}"
        finally:
            shutil.rmtree(tmp_dir)