"""Read operator tables and their metadata from a local XLSX workbook."""

import ast
import json
import posixpath
import re
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile


class WorkbookError(ValueError):
    """An XLSX container or workbook index could not be read."""


WORKBOOK_PART = "xl/workbook.xml"
RELATIONSHIPS_PART = "xl/_rels/workbook.xml.rels"
REQUIRED_HEADERS = {"op_name", "input_shapes", "input_dtypes"}
HEADER_ALIASES = {
    "stage": "stage",
    "module": "module",
    "op_name": "op_name",
    "op_type": "op_type",
    "input_shape": "input_shapes",
    "input_shapes": "input_shapes",
    "input_dtype": "input_dtypes",
    "input_dtypes": "input_dtypes",
    "input_name": "input_names",
    "input_names": "input_names",
}
CELL_REF = re.compile(r"([A-Z]+)([1-9][0-9]*)")


def _part_path(target):
    if target.startswith("/"):
        return target.lstrip("/")
    return posixpath.normpath(posixpath.join(posixpath.dirname(WORKBOOK_PART), target))


def _rich_text(element):
    if element is None:
        return ""
    pieces = [element.findtext("{*}t", "")]
    pieces.extend(run.findtext("{*}t", "") for run in element.findall("{*}r"))
    return "".join(pieces)


def _cell_value(cell, shared_strings):
    cell_type = cell.get("t")
    value = cell.findtext("{*}v", "")
    if cell_type == "inlineStr":
        return _rich_text(cell.find("{*}is"))
    if cell_type == "s":
        index = int(value)
        if not 0 <= index < len(shared_strings):
            raise ValueError(f"shared string index {index} is out of range")
        return shared_strings[index]
    return value


def _header_key(value):
    label = re.split(r"[(（]", value, maxsplit=1)[0].strip().lower()
    return HEADER_ALIASES.get(re.sub(r"[\s-]+", "_", label))


def _find_headers(rows):
    best_match = (None, {}, set())
    best_required_count = 0
    for row, cells in rows:
        headers = {}
        duplicates = set()
        for column, value in cells.items():
            key = _header_key(value)
            if key is None:
                continue
            if key in headers:
                duplicates.add(key)
            headers[key] = column
        required_count = len(REQUIRED_HEADERS.intersection(headers))
        if required_count == len(REQUIRED_HEADERS):
            return row, headers, duplicates
        if required_count > best_required_count:
            best_required_count = required_count
            best_match = (row, headers, duplicates)
    return best_match


def _parse_shapes(value):
    try:
        parsed = json.loads(value)
    except ValueError:
        try:
            parsed = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            raise ValueError("input_shapes must contain a list of shapes") from None
    if parsed is None:
        return [None]
    if not isinstance(parsed, (list, tuple)):
        raise ValueError("input_shapes must contain a list of shapes")
    if parsed and all(type(dim) is int for dim in parsed):
        parsed = [parsed]
    shapes = []
    for shape in parsed:
        if shape is None:
            shapes.append(None)
            continue
        if not isinstance(shape, (list, tuple)) or any(
            type(dim) is not int or dim < 0 for dim in shape
        ):
            raise ValueError("each input shape must have non-negative integer dimensions or be null")
        shapes.append(list(shape))
    return shapes


def _parse_labels(value, label):
    value = value.strip()
    if value.startswith("[") and value.endswith("]"):
        try:
            items = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            items = value[1:-1].split(",")
    else:
        items = value.split(",")
    if any(not isinstance(item, str) or not item.strip() for item in items):
        raise ValueError(f"{label} must contain a list of nonempty labels")
    return [item.strip() for item in items]


def _vertical_merges(worksheet):
    for merged_cell in worksheet.findall(".//{*}mergeCell"):
        ends = merged_cell.get("ref", "").split(":")
        if len(ends) != 2:
            continue
        start, end = (CELL_REF.fullmatch(ref) for ref in ends)
        if start and end and start[1] == end[1]:
            yield start[1], int(start[2]), int(end[2])


def _parse_sheet(worksheet, shared_strings, sheet):
    rows = []
    errors = sheet["errors"]
    for row_element in worksheet.findall("{*}sheetData/{*}row"):
        cells = {}
        row = None
        for cell in row_element.findall("{*}c"):
            coordinate = cell.get("r", "")
            match = CELL_REF.fullmatch(coordinate)
            if match is None:
                continue
            column, row_text = match.groups()
            row = int(row_text)
            try:
                value = _cell_value(cell, shared_strings)
            except ValueError as exc:
                errors.append(f"{coordinate}: {exc}")
                continue
            if value.strip():
                cells[column] = value
        if cells:
            rows.append((row, cells))

    header_row, headers, duplicates = _find_headers(rows)
    sheet["metadata"] = {
        f"{column}{row}": value
        for row, cells in rows
        if header_row is None or row < header_row
        for column, value in cells.items()
    }
    if missing := REQUIRED_HEADERS.difference(headers):
        errors.append(f"missing operator table headers: {', '.join(sorted(missing))}")
    if duplicates:
        errors.append(f"duplicate operator table headers: {', '.join(sorted(duplicates))}")
    if missing or duplicates:
        return

    by_row = dict(rows)
    stage_module_columns = {headers.get("stage"), headers.get("module")}
    merged_labels = [
        (column, first_row, last_row, by_row.get(first_row, {}).get(column, ""))
        for column, first_row, last_row in _vertical_merges(worksheet)
        if column in stage_module_columns and first_row > header_row
    ]
    for row, cells in rows:
        if row <= header_row:
            continue
        values = {key: cells.get(column, "") for key, column in headers.items()}
        if not any(values[key] for key in REQUIRED_HEADERS):
            continue
        for column, first_row, last_row, text in merged_labels:
            if first_row < row <= last_row:
                key = "stage" if column == headers.get("stage") else "module"
                if not values[key]:
                    values[key] = text
        _append_operator(sheet, row, headers, values)


def _append_operator(sheet, row, headers, values):
    op = {
        "row": row,
        "stage": values.get("stage", "").strip(),
        "module": values.get("module", "").strip(),
        "op_name": values["op_name"].strip(),
        "op_type": values.get("op_type", "").strip(),
        "input_shapes": [],
        "input_dtypes": [],
        "raw_input_shapes": values["input_shapes"],
        "raw_input_dtypes": values["input_dtypes"],
        "shape_cell": f"{headers['input_shapes']}{row}",
        "dtype_cell": f"{headers['input_dtypes']}{row}",
    }
    errors = sheet["errors"]
    sheet["operators"].append(op)
    if not op["op_name"]:
        errors.append(f"{headers['op_name']}{row}: missing op_name")
    try:
        op["input_shapes"] = _parse_shapes(op["raw_input_shapes"])
        op["input_dtypes"] = _parse_labels(op["raw_input_dtypes"], "input_dtypes")
        if not op["input_shapes"] and len(op["input_dtypes"]) == 1:
            op["input_shapes"] = [[]]
        if len(op["input_shapes"]) != len(op["input_dtypes"]):
            raise ValueError("input_shapes and input_dtypes have different lengths")
        if values.get("input_names", "").strip():
            op["input_names"] = _parse_labels(values["input_names"], "input_names")
            if len(op["input_names"]) != len(op["input_shapes"]):
                raise ValueError("input_names and input_shapes have different lengths")
    except ValueError as exc:
        errors.append(f"{op['shape_cell']} / {op['dtype_cell']}: {exc}")


def read_workbook(path):
    """Return sheet records in workbook order, with diagnostics local to each sheet."""
    try:
        with ZipFile(path) as archive:
            workbook = ET.fromstring(archive.read(WORKBOOK_PART))
            relations = ET.fromstring(archive.read(RELATIONSHIPS_PART))
            parts = {
                relation.get("Id"): (relation.get("Type", ""), _part_path(relation.get("Target", "")))
                for relation in relations.findall("{*}Relationship")
                if relation.get("TargetMode") != "External" and relation.get("Target")
            }
            shared_strings = []
            for part_type, part in parts.values():
                if part_type.endswith("/sharedStrings"):
                    strings = ET.fromstring(archive.read(part))
                    shared_strings = [_rich_text(item) for item in strings.findall("{*}si")]
                    break
            sheets = []
            for entry in workbook.findall("{*}sheets/{*}sheet"):
                name = entry.get("name", "")
                sheet = {"name": name, "metadata": {}, "operators": [], "errors": []}
                sheets.append(sheet)
                relation_id = next((value for key, value in entry.items() if key.endswith("}id")), None)
                part_type, part = parts.get(relation_id, ("", ""))
                if not part_type.endswith("/worksheet"):
                    sheet["errors"].append("missing worksheet relationship")
                    continue
                try:
                    worksheet = ET.fromstring(archive.read(part))
                except (KeyError, ET.ParseError) as exc:
                    sheet["errors"].append(f"cannot read worksheet part {part}: {exc}")
                    continue
                _parse_sheet(worksheet, shared_strings, sheet)
            if not sheets:
                raise WorkbookError("workbook has no worksheets")
            return sheets
    except (OSError, BadZipFile, KeyError, ET.ParseError) as exc:
        raise WorkbookError(f"cannot read XLSX workbook {path}: {exc}") from exc
