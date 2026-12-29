"""Render typed request fields without exposing API documents or converting money to floats."""

from collections.abc import Callable, Mapping
from decimal import Decimal, InvalidOperation
from typing import Any

import streamlit as st
from pydantic import ValidationError

from jun_commerce.interfaces.api.schemas import RequestModel
from jun_commerce.interfaces.web.labels import ADS_CASES, FIELDS, option
from jun_commerce.interfaces.web.presentation import remember
from jun_commerce.interfaces.web.results import show_result

Schema = dict[str, Any]


def _resolve(field: Schema, definitions: Schema) -> Schema:
    spec: Schema = field.get("anyOf", [field])[0]
    if "$ref" in spec:
        return dict(definitions[spec["$ref"].split("/")[-1]])
    return spec


def _value(raw: object, spec: Schema) -> object:
    if raw is None or raw == "":
        return None
    if spec.get("type") == "integer":
        return int(str(raw))
    if spec.get("type") == "boolean" and isinstance(raw, str):
        return {"是": True, "否": False}[raw]
    return raw


def _rows(values: list[dict[str, Any]], columns: dict[str, Schema]) -> list[dict[str, Any]]:
    result = []
    for row in values:
        item: dict[str, Any] = {}
        for name, field in columns.items():
            raw = row.get(name)
            if raw in (None, ""):
                continue
            if "enum" in field:
                raw = {option(code): code for code in field["enum"]}[raw]
            path, _, leaf = name.partition(".")
            target = item.setdefault(path, {}) if leaf else item
            target[leaf or name] = _value(raw, field)
        if item:
            result.append(item)
    return result


def _cell_text(row: Schema, name: str, spec: Schema) -> str:
    root, _, leaf = name.partition(".")
    raw = row.get(root)
    if leaf and isinstance(raw, dict):
        raw = raw.get(leaf)
    if isinstance(raw, bool):
        return "是" if raw else "否"
    if "enum" in spec and raw is not None:
        return option(str(raw))
    return "" if raw is None else str(raw)


def _grid(
    title: str, key: str, fields: Schema, definitions: Schema, defaults: list[Schema] | None = None
) -> Callable[[], object]:
    columns: dict[str, Schema] = {}
    labels = {}
    for name, field in fields.items():
        spec = _resolve(field, definitions)
        if "properties" in spec:
            for subname, child in spec["properties"].items():
                column = f"{name}.{subname}"
                columns[column] = _resolve(child, definitions)
                labels[column] = f"{FIELDS[name]} · {FIELDS[subname]}"
        else:
            columns[name] = spec
            labels[name] = FIELDS[name]

    config: dict[str, Any] = {}
    for name, spec in columns.items():
        choices = [option(v) for v in spec.get("enum", [])]
        if spec.get("type") == "boolean":
            choices = ["是", "否"]
        config[name] = (
            st.column_config.SelectboxColumn(labels[name], options=choices)
            if choices
            else st.column_config.TextColumn(labels[name])
        )
    st.caption(f"{title}　每行一条，可按需增删。")
    records = st.data_editor(
        [
            {name: _cell_text(row, name, spec) for name, spec in columns.items()}
            for row in defaults or [{}]
        ],
        column_config=config,
        num_rows="dynamic",
        hide_index=True,
        key=key,
        width="stretch",
    )
    return lambda: _rows(records, columns)


def _pairs(rows: object, *, nullable: bool) -> dict[str, object]:
    if not isinstance(rows, list):
        raise ValueError
    pairs: dict[str, object] = {}
    for row in rows:
        name = row.get("group_name")
        if not name or name in pairs or ("group_value" not in row and not nullable):
            raise ValueError
        pairs[name] = row.get("group_value")
    return pairs


def _field(
    name: str, spec: Schema, definitions: Schema, title: str, key: str, default: Any
) -> Callable[[], object]:
    kind = spec.get("type")
    if name == "case_id":
        cases = list(ADS_CASES)
        case = st.selectbox(
            title,
            cases,
            index=cases.index(default) if default in cases else None,
            format_func=option,
            accept_new_options=True,
            placeholder="选择场景或输入场景编号",
            key=key,
        )
        return lambda: case
    if "properties" in spec:
        st.subheader(title, anchor=False)
        nested = _fields(spec, definitions, key, default or {})
        return lambda: _read(nested, spec) or None
    if kind == "object":
        item = spec["additionalProperties"]
        rows = _grid(
            title,
            key,
            {"group_name": {"type": "string"}, "group_value": item},
            definitions,
            [{"group_name": k, "group_value": v} for k, v in (default or {}).items()],
        )
        return lambda: _pairs(rows(), nullable=_nullable(item)) or None
    if kind == "array":
        item = _resolve(spec["items"], definitions)
        if "properties" in item:
            return _grid(title, key, item["properties"], definitions, default)
        if name == "primary_variables":
            variable = st.text_input(title, str(default[0]) if default else "", key=key)
            return lambda: [variable.strip()] if variable.strip() else None
        text = st.text_area(
            title,
            "\n".join(map(str, default or [])),
            placeholder="每行填写一项",
            key=key,
            height=80,
        )
        return lambda: [_value(v.strip(), item) for v in text.splitlines() if v.strip()] or None
    if "enum" in spec or kind == "boolean":
        choices = spec.get("enum", [True, False])
        selected = st.selectbox(
            title,
            choices,
            index=choices.index(default) if default in choices else None,
            format_func=lambda v: ("是" if v else "否") if isinstance(v, bool) else option(v),
            placeholder="请选择",
            key=key,
        )
        return lambda: selected
    hint = {"date": "YYYY-MM-DD", "date-time": "YYYY-MM-DDTHH:MM:SS+08:00"}.get(
        spec.get("format", "")
    )
    initial = "" if default is None else str(default)
    if name in {"text", "source_reply", "candidate_translation", "candidate_text", "raw_query"}:
        raw = st.text_area(title, initial, key=key)
    else:
        raw = st.text_input(title, initial, key=key, placeholder=hint)
    if name in {"delta", "expected_amount", "actual_amount"}:
        return lambda: _decimal_text(raw)
    return lambda: _value(raw, spec)


def _decimal_text(value: str) -> str | None:
    if not value:
        return None
    try:
        if not Decimal(value).is_finite():
            raise ValueError
    except InvalidOperation as exc:
        raise ValueError from exc
    return value


def _nullable(field: Schema) -> bool:
    return any(t.get("type") == "null" for t in field.get("anyOf", []))


def _fields(
    schema: Schema,
    definitions: Schema,
    prefix: str,
    defaults: Mapping[str, object],
    columns: int = 3,
) -> dict[str, Callable[[], object]]:
    """Keep simple inputs together. Nested objects and editable tables get a full row."""
    readers: dict[str, Callable[[], object]] = {}
    required = schema.get("required", [])
    groups: list[list[str]] = []
    row: list[str] = []
    for name, field in schema["properties"].items():
        spec = _resolve(field, definitions)
        if spec.get("type") == "object" or (
            spec.get("type") == "array" and "properties" in _resolve(spec["items"], definitions)
        ):
            if row:
                groups.append(row)
                row = []
            groups.append([name])
        else:
            row.append(name)
            if len(row) == columns:
                groups.append(row)
                row = []
    if row:
        groups.append(row)

    for group in groups:
        with st.container(horizontal=len(group) > 1):
            for name in group:
                field = schema["properties"][name]
                title = FIELDS[name]
                if name in required:
                    title += "（未知可留空）" if _nullable(field) else " *"
                readers[name] = _field(
                    name,
                    _resolve(field, definitions),
                    definitions,
                    title,
                    f"{prefix}-{name}",
                    defaults.get(name, field.get("default")),
                )
    return readers


def _read(readers: Mapping[str, Callable[[], object]], schema: Schema) -> dict[str, Any]:
    values = {}
    for name, read in readers.items():
        try:
            value = read()
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(name) from exc
        if value is not None or (
            name in schema.get("required", []) and _nullable(schema["properties"][name])
        ):
            values[name] = value
    return values


def request_form(
    label: str,
    model: type[RequestModel],
    defaults: Mapping[str, object] | None = None,
    *,
    columns: int = 3,
) -> dict[str, Any] | None:
    """Read and validate only on explicit submission, before any API call."""
    schema = model.model_json_schema()
    with st.form(label, border=False, enter_to_submit=False):
        if schema.get("required"):
            st.caption("标有 * 的项目为必填项。")
        readers = _fields(schema, schema.get("$defs", {}), label, defaults or {}, columns)
        if not st.form_submit_button(label, type="primary"):
            return None
    try:
        body = _read(readers, schema)
        model.model_validate(body)
        return body
    except ValidationError as exc:
        labels = dict.fromkeys(
            FIELDS[str(part)]
            for error in exc.errors(include_input=False)
            for part in error["loc"]
            if str(part) in FIELDS
        )
        st.error("请核对" + ("、".join(labels) or "填写内容") + "。")
    except ValueError as exc:
        st.error("请检查" + FIELDS.get(str(exc), "输入内容") + "的格式。")
    return None


def operation(
    label: str,
    model: type[RequestModel],
    call: Callable[..., object],
    defaults: Mapping[str, object] | None = None,
    *,
    expanded: bool = False,
) -> object:
    with st.expander(label, expanded=expanded):
        body = request_form(label, model, defaults)
        if body is None:
            return None
        result = call(**body)
        remember("已提交" + label)
        show_result(label, result)
        return result
