"""Re-export first_iteration/code/jsonl_io.py (reads .jsonl or .jsonl.gz) so the new_actors scripts can use it."""
import importlib.util, pathlib

_p = pathlib.Path(__file__).resolve().parents[1] / "first_iteration" / "code" / "jsonl_io.py"
_spec = importlib.util.spec_from_file_location("jsonl_io", _p)
_m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m)
read_jsonl, jsonl_files, open_jsonl = _m.read_jsonl, _m.jsonl_files, _m.open_jsonl
