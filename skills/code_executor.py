from __future__ import annotations

import ast
import os
import resource
import signal
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


_MAX_CODE_LENGTH = 5000
_MAX_EXECUTION_TIME = 10
_MAX_MEMORY_MB = 128
_ALLOWED_MODULES = {
    "math",
    "random",
    "statistics",
    "json",
    "re",
    "datetime",
    "collections",
    "itertools",
    "functools",
    "typing",
    "decimal",
    "fractions",
    "string",
    "hashlib",
    "uuid",
}

_FORBIDDEN_IMPORTS = {
    "os",
    "sys",
    "subprocess",
    "shlex",
    "socket",
    "urllib",
    "http",
    "ftplib",
    "pickle",
    "marshal",
    "shelve",
    "ctypes",
    "ffi",
    "importlib",
    "builtins",
    "__builtin__",
    "pathlib",
    "glob",
    "fnmatch",
}

_FORBIDDEN_FUNCTIONS = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "input",
    "raw_input",
    "breakpoint",
    "help",
    "dir",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "type",
    "super",
    "object",
}

_FORBIDDEN_ATTRIBUTES = {
    "read",
    "write",
    "open",
    "close",
    "system",
    "popen",
    "call",
    "run",
    "socket",
    "urlopen",
    "Request",
    "get_data",
    "load_module",
    "exec_module",
    "create_module",
    "connect",
    "bind",
    "listen",
    "accept",
    "send",
    "recv",
}

_SAFE_BUILTIN_NAMES = {
    "abs",
    "all",
    "any",
    "ascii",
    "bin",
    "bool",
    "chr",
    "dict",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "format",
    "frozenset",
    "hash",
    "hex",
    "int",
    "isinstance",
    "issubclass",
    "iter",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "ord",
    "pow",
    "print",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
}

_SAFE_EXCEPTION_NAMES = {
    "ArithmeticError",
    "AssertionError",
    "Exception",
    "IndexError",
    "KeyError",
    "RuntimeError",
    "TypeError",
    "ValueError",
    "ZeroDivisionError",
}


def _root_module(name: str) -> str:
    return name.split(".", 1)[0]


def _is_dunder(name: str) -> bool:
    return name.startswith("__") or name.endswith("__")


def _is_private_attribute(name: str) -> bool:
    return name.startswith("_") or name.endswith("__")


def _check_code_safety(code: str) -> None:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ValueError(f"invalid python code: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                module_name = _root_module(alias.name)
                if any(part.startswith("_") for part in alias.name.split(".")):
                    raise ValueError(f"import of private module path '{alias.name}' is not allowed")
                if alias.asname and alias.asname.startswith("_"):
                    raise ValueError(f"private import alias '{alias.asname}' is not allowed")
                if module_name in _FORBIDDEN_IMPORTS:
                    raise ValueError(f"import of '{module_name}' is not allowed (forbidden module)")
                if module_name not in _ALLOWED_MODULES:
                    raise ValueError(f"import of '{module_name}' is not allowed (not in whitelist)")

        if isinstance(node, ast.ImportFrom):
            module_name = _root_module(node.module or "")
            if node.level:
                raise ValueError("relative imports are not allowed")
            if node.module and any(part.startswith("_") for part in node.module.split(".")):
                raise ValueError(f"import from private module path '{node.module}' is not allowed")
            for alias in node.names:
                if alias.name.startswith("_") or (alias.asname and alias.asname.startswith("_")):
                    raise ValueError("importing private names is not allowed")
            if module_name in _FORBIDDEN_IMPORTS:
                raise ValueError(f"import from '{module_name}' is not allowed (forbidden module)")
            if module_name not in _ALLOWED_MODULES:
                raise ValueError(f"import from '{module_name}' is not allowed (not in whitelist)")

        if isinstance(node, ast.Name):
            if _is_dunder(node.id):
                raise ValueError(f"dunder name '{node.id}' is not allowed")

        if isinstance(node, ast.Attribute):
            if _is_private_attribute(node.attr):
                raise ValueError(f"private attribute '{node.attr}' is not allowed")
            if node.attr in _FORBIDDEN_ATTRIBUTES:
                raise ValueError(f"attribute '{node.attr}' is not allowed")

        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_FUNCTIONS:
                raise ValueError(f"function '{node.func.id}' is not allowed")
            if isinstance(node.func, ast.Attribute) and node.func.attr in _FORBIDDEN_ATTRIBUTES:
                raise ValueError(f"attribute '{node.func.attr}' is not allowed")


def _build_runner_script(user_code: str) -> str:
    return "\n".join(
        [
            "import builtins as _builtins",
            f"_ALLOWED_MODULES = {sorted(_ALLOWED_MODULES)!r}",
            f"_SAFE_BUILTIN_NAMES = {sorted(_SAFE_BUILTIN_NAMES)!r}",
            f"_SAFE_EXCEPTION_NAMES = {sorted(_SAFE_EXCEPTION_NAMES)!r}",
            "def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):",
            "    root = name.split('.', 1)[0]",
            "    if level != 0 or root not in _ALLOWED_MODULES:",
            "        raise ImportError(f'import of {name!r} is not allowed')",
            "    return _builtins.__import__(name, globals, locals, fromlist, level)",
            "_SAFE_BUILTINS = {name: getattr(_builtins, name) for name in _SAFE_BUILTIN_NAMES if hasattr(_builtins, name)}",
            "_SAFE_BUILTINS.update({name: getattr(_builtins, name) for name in _SAFE_EXCEPTION_NAMES if hasattr(_builtins, name)})",
            "_SAFE_BUILTINS['__import__'] = _safe_import",
            "_SANDBOX_GLOBALS = {'__builtins__': _SAFE_BUILTINS, '__name__': '__sandbox__'}",
            f"_USER_CODE = {user_code!r}",
            "exec(compile(_USER_CODE, '<sandbox>', 'exec'), _SANDBOX_GLOBALS, _SANDBOX_GLOBALS)",
            "",
        ]
    )


def _set_resource_limits() -> None:
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CPU, (_MAX_EXECUTION_TIME, _MAX_EXECUTION_TIME + 1))
    max_memory = _MAX_MEMORY_MB * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (max_memory, max_memory))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (16, 16))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _kill_process(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def code_executor(code: str, timeout: int = 10) -> dict:
    if not isinstance(code, str) or not code.strip():
        raise ValueError("code must be a non-empty string")
    if len(code) > _MAX_CODE_LENGTH:
        raise ValueError(f"code is too long (max {_MAX_CODE_LENGTH} chars)")
    if not isinstance(timeout, int) or isinstance(timeout, bool) or timeout <= 0:
        raise ValueError("timeout must be a positive integer")
    if timeout > _MAX_EXECUTION_TIME:
        timeout = _MAX_EXECUTION_TIME

    _check_code_safety(code)

    temp_dir = tempfile.mkdtemp(prefix="sandbox_")
    temp_path = Path(temp_dir) / "script.py"

    try:
        temp_path.write_text(_build_runner_script(code), encoding="utf-8")
        start_time = time.time()
        proc = subprocess.Popen(
            [sys.executable, "-I", "-S", str(temp_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            preexec_fn=_set_resource_limits,
            cwd=temp_dir,
            start_new_session=True,
            env={
                "HOME": temp_dir,
                "TMPDIR": temp_dir,
                "PYTHONHASHSEED": "0",
                "PYTHONNOUSERSITE": "1",
                "LANG": "C.UTF-8",
                "LC_ALL": "C.UTF-8",
            },
        )

        try:
            stdout, stderr = proc.communicate(timeout=timeout)
            killed = False
        except subprocess.TimeoutExpired:
            _kill_process(proc)
            stdout, stderr = proc.communicate()
            killed = True

        execution_time_ms = round((time.time() - start_time) * 1000, 3)
        if killed or proc.returncode in {-9, -24, -25}:
            raise TimeoutError(
                "code execution terminated: timeout or resource limit exceeded "
                f"(execution_time: {execution_time_ms}ms)"
            )
        if proc.returncode != 0:
            detail = (stderr or stdout or "").strip()[:1200]
            raise RuntimeError(f"python process exited with code {proc.returncode}: {detail}")

        return {
            "returncode": proc.returncode,
            "stdout": stdout[:10000] if stdout else "",
            "stderr": stderr[:5000] if stderr else "",
            "execution_time_ms": execution_time_ms,
            "killed": False,
            "limits": {
                "max_execution_time_sec": _MAX_EXECUTION_TIME,
                "max_memory_mb": _MAX_MEMORY_MB,
                "max_code_length": _MAX_CODE_LENGTH,
                "isolated_python": True,
                "sanitized_environment": True,
                "network_policy": "imports and APIs denied; not an OS network namespace",
            },
        }
    except TimeoutError:
        raise
    except Exception as exc:
        raise RuntimeError(f"code execution failed: {exc}") from exc
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
