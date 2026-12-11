"""Zero-dependency YAML loader and emitter with automatic PyYAML acceleration.

Allows Infra-RSI to run directly on standard Python 3.9+ without `pip install`
while maintaining clean, idiomatic YAML files for `workflow/workflow.yaml` and
`workflow/history/workflow_step_*.yaml`.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

try:
    import yaml as _pyyaml  # type: ignore
except ImportError:
    _pyyaml = None


def _strip_comment(line: str) -> str:
    """Remove trailing `# ...` comments outside single or double quotes."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    """Split flow sequence/mapping items at top-level `sep`, respecting quotes and brackets."""
    parts: list[str] = []
    buf: list[str] = []
    depth_brace = 0
    depth_bracket = 0
    in_single = False
    in_double = False
    escaped = False

    for ch in text:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_double:
            buf.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
            continue
        if not in_single and not in_double:
            if ch == "{":
                depth_brace += 1
            elif ch == "}":
                depth_brace -= 1
            elif ch == "[":
                depth_bracket += 1
            elif ch == "]":
                depth_bracket -= 1
            elif ch == sep and depth_brace == 0 and depth_bracket == 0:
                parts.append("".join(buf).strip())
                buf = []
                continue
        buf.append(ch)

    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _split_key_value(line: str) -> tuple[str, str] | None:
    """Split `key: value` at the first top-level colon outside quotes/brackets."""
    in_single = False
    in_double = False
    escaped = False
    depth_brace = 0
    depth_bracket = 0

    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch == "{":
                depth_brace += 1
            elif ch == "}":
                depth_brace -= 1
            elif ch == "[":
                depth_bracket += 1
            elif ch == "]":
                depth_bracket -= 1
            elif ch == ":" and depth_brace == 0 and depth_bracket == 0:
                if idx + 1 == len(line) or line[idx + 1].isspace():
                    key = line[:idx].strip()
                    val = line[idx + 1 :].strip()
                    if (key.startswith('"') and key.endswith('"')) or (
                        key.startswith("'") and key.endswith("'")
                    ):
                        key = key[1:-1]
                    return key, val
    return None


def _parse_scalar(token: str) -> Any:
    """Parse a YAML scalar or inline flow collection."""
    s = token.strip()
    if s == "":
        return None
    if s in ("null", "Null", "NULL", "~"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False

    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item) for item in _split_top_level(inner, ",")]

    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
        if not inner:
            return {}
        out: dict[str, Any] = {}
        for item in _split_top_level(inner, ","):
            kv = _split_key_value(item)
            if kv is None:
                raise ValueError(f"Invalid inline YAML mapping entry: {item!r}")
            k, v = kv
            out[k] = _parse_scalar(v)
        return out

    if s.startswith('"') and s.endswith('"') and len(s) >= 2:
        try:
            return json.loads(s)
        except Exception:
            return s[1:-1]
    if s.startswith("'") and s.endswith("'") and len(s) >= 2:
        return s[1:-1].replace("''", "'")

    if re.fullmatch(r"[+-]?\d+", s):
        try:
            return int(s)
        except ValueError:
            pass
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?", s) or re.fullmatch(
        r"[+-]?\d+[eE][+-]?\d+", s
    ):
        try:
            return float(s)
        except ValueError:
            pass

    return s


def _preprocess_lines(text: str) -> list[tuple[int, str]]:
    """Return list of `(indent, stripped_content)` ignoring blank and comment lines."""
    items: list[tuple[int, str]] = []
    for raw in text.splitlines():
        cleaned = _strip_comment(raw)
        if not cleaned.strip():
            continue
        stripped = cleaned.lstrip(" ")
        if stripped in ("---", "..."):
            continue
        indent = len(cleaned) - len(stripped)
        items.append((indent, stripped))
    return items


def _parse_block(lines: list[tuple[int, str]], idx: int, base_indent: int) -> tuple[Any, int]:
    """Recursively parse an indented YAML block starting at `idx`."""
    if idx >= len(lines):
        return {}, idx

    indent, content = lines[idx]
    if indent < base_indent:
        return None, idx

    if content == "-" or content.startswith("- "):
        seq: list[Any] = []
        while idx < len(lines):
            cur_indent, cur_text = lines[idx]
            if cur_indent < indent:
                break
            if cur_indent > indent:
                raise ValueError(f"Unexpected indentation in sequence near: {cur_text!r}")
            if not (cur_text == "-" or cur_text.startswith("- ")):
                break

            rest = cur_text[1:].strip()
            idx += 1
            if not rest:
                if idx < len(lines) and lines[idx][0] > cur_indent:
                    val, idx = _parse_block(lines, idx, lines[idx][0])
                    seq.append(val)
                else:
                    seq.append(None)
                continue

            kv = _split_key_value(rest)
            if kv is not None and not (rest.startswith("{") or rest.startswith("[")):
                k, v_str = kv
                item_map: dict[str, Any] = {}
                child_indent = cur_indent + 2
                if v_str == "":
                    if idx < len(lines) and lines[idx][0] > child_indent:
                        sub_val, idx = _parse_block(lines, idx, lines[idx][0])
                        item_map[k] = sub_val
                    elif idx < len(lines) and lines[idx][0] == child_indent and (
                        lines[idx][1] == "-" or lines[idx][1].startswith("- ")
                    ):
                        sub_val, idx = _parse_block(lines, idx, child_indent)
                        item_map[k] = sub_val
                    else:
                        item_map[k] = None
                else:
                    item_map[k] = _parse_scalar(v_str)

                if idx < len(lines) and lines[idx][0] > cur_indent:
                    extra_indent = lines[idx][0]
                    extra_map, idx = _parse_block(lines, idx, extra_indent)
                    if isinstance(extra_map, dict):
                        item_map.update(extra_map)
                seq.append(item_map)
            else:
                seq.append(_parse_scalar(rest))
        return seq, idx

    mapping: dict[str, Any] = {}
    while idx < len(lines):
        cur_indent, cur_text = lines[idx]
        if cur_indent < indent:
            break
        if cur_indent > indent:
            raise ValueError(f"Unexpected indentation in mapping near: {cur_text!r}")
        if cur_text == "-" or cur_text.startswith("- "):
            break

        kv = _split_key_value(cur_text)
        if kv is None:
            raise ValueError(f"Expected key: value in YAML mapping, got: {cur_text!r}")
        key, val_str = kv
        idx += 1

        if val_str in ("|", ">"):
            # Minimal block scalar gather using subsequent indented lines
            parts: list[str] = []
            while idx < len(lines) and lines[idx][0] > cur_indent:
                parts.append(lines[idx][1])
                idx += 1
            joiner = "\n" if val_str == "|" else " "
            mapping[key] = joiner.join(parts)
        elif val_str == "":
            if idx < len(lines) and lines[idx][0] > cur_indent:
                sub_val, idx = _parse_block(lines, idx, lines[idx][0])
                mapping[key] = sub_val
            else:
                mapping[key] = None
        else:
            mapping[key] = _parse_scalar(val_str)

    return mapping, idx


def _needs_quotes(s: str) -> bool:
    if s == "":
        return True
    if s in ("true", "false", "null", "~", "True", "False", "Null"):
        return True
    if s[0] in "-?:,[]{}#&*!|>'\"%@` " or s[-1] == " ":
        return True
    if ": " in s or " #" in s or "\n" in s:
        return True
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", s):
        return True
    return False


def _format_scalar(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    s = str(val)
    if _needs_quotes(s):
        return json.dumps(s, ensure_ascii=False)
    return s


def _is_flat_primitive_dict(d: dict[str, Any]) -> bool:
    return (
        0 < len(d) <= 6
        and all(isinstance(v, (bool, int, float, str)) or v is None for v in d.values())
        and sum(len(str(k)) + len(str(v)) for k, v in d.items()) <= 72
    )


def _is_flat_primitive_list(lst: list[Any]) -> bool:
    return (
        len(lst) <= 6
        and all(isinstance(v, (bool, int, float, str)) or v is None for v in lst)
        and sum(len(str(v)) for v in lst) <= 64
    )


def _emit_yaml(obj: Any, indent: int = 0) -> list[str]:
    pad = " " * indent
    if isinstance(obj, dict):
        if not obj:
            return [f"{pad}{{}}"]
        out: list[str] = []
        for k, v in obj.items():
            key_s = _format_scalar(str(k))
            if isinstance(v, dict):
                if not v:
                    out.append(f"{pad}{key_s}: {{}}")
                elif str(k) == "resources" and _is_flat_primitive_dict(v):
                    inline = ", ".join(f"{ _format_scalar(str(ik)) }: { _format_scalar(iv) }" for ik, iv in v.items())
                    out.append(f"{pad}{key_s}: {{{inline}}}")
                else:
                    out.append(f"{pad}{key_s}:")
                    out.extend(_emit_yaml(v, indent + 2))
            elif isinstance(v, list):
                if not v:
                    out.append(f"{pad}{key_s}: []")
                elif _is_flat_primitive_list(v):
                    inline = ", ".join(_format_scalar(iv) for iv in v)
                    out.append(f"{pad}{key_s}: [{inline}]")
                else:
                    out.append(f"{pad}{key_s}:")
                    out.extend(_emit_yaml(v, indent + 2))
            else:
                out.append(f"{pad}{key_s}: {_format_scalar(v)}")
        return out

    if isinstance(obj, list):
        if not obj:
            return [f"{pad}[]"]
        out = []
        for item in obj:
            if isinstance(item, dict) and item:
                items = list(item.items())
                first_k, first_v = items[0]
                rest_dict = dict(items[1:])
                first_lines = _emit_yaml({first_k: first_v}, 0)
                out.append(f"{pad}- {first_lines[0]}")
                for extra_line in first_lines[1:]:
                    out.append(f"{pad}  {extra_line}")
                if rest_dict:
                    out.extend(_emit_yaml(rest_dict, indent + 2))
            elif isinstance(item, (dict, list)):
                out.append(f"{pad}-")
                out.extend(_emit_yaml(item, indent + 2))
            else:
                out.append(f"{pad}- {_format_scalar(item)}")
        return out

    return [f"{pad}{_format_scalar(obj)}"]


def load_yaml(text: str) -> Any:
    """Parse YAML text into Python dicts/lists/primitives."""
    if _pyyaml is not None:
        return _pyyaml.safe_load(text)
    lines = _preprocess_lines(text)
    if not lines:
        return {}
    result, _ = _parse_block(lines, 0, lines[0][0])
    return result


def dump_yaml(obj: Any) -> str:
    """Serialize Python dicts/lists/primitives into clean YAML text."""
    if _pyyaml is not None:
        return _pyyaml.safe_dump(obj, sort_keys=False, allow_unicode=True)
    return "\n".join(_emit_yaml(obj, 0)) + "\n"


def load_yaml_file(path: str | Path) -> Any:
    """Load and parse a YAML file from disk."""
    return load_yaml(Path(path).read_text(encoding="utf-8"))


def save_yaml_file(path: str | Path, obj: Any) -> None:
    """Write an object as clean YAML to disk, creating parent directories if needed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(dump_yaml(obj), encoding="utf-8")
