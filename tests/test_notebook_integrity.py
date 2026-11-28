import ast
from pathlib import Path

import nbformat


def test_dataset_eda_notebook_is_valid_and_code_cells_parse():
    notebook_path = Path(__file__).resolve().parents[1] / "notebooks" / "01_dataset_audit_and_eda.ipynb"
    notebook = nbformat.read(notebook_path, as_version=4)

    nbformat.validate(notebook)

    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert len(code_cells) >= 5, "The dataset notebook should contain runnable code cells."

    for index, cell in enumerate(code_cells):
        try:
            ast.parse(cell.source)
        except SyntaxError as exc:
            raise AssertionError(f"Notebook code cell {index} has invalid Python: {exc}") from exc
