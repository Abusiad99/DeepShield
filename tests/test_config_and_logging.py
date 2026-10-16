"""
Tests for configuration loading (src/config.py) and logging setup
(src/logging_config.py).

These run in a fresh Python subprocess so that environment variables and
the working directory can be controlled exactly like a real launch, and
so module-level configuration is evaluated from scratch.
"""

import json
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.unit

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run_python(code: str, cwd: str, extra_env: dict) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.update(extra_env)
    env["PYTHONPATH"] = PROJECT_ROOT
    return subprocess.run(
        [sys.executable, "-c", code], cwd=cwd, env=env,
        capture_output=True, text=True, timeout=120,
    )


def test_relative_paths_resolve_against_project_root_not_cwd(tmp_path):
    """
    .env.example used relative paths (models/model.keras, database/...).
    Those used to be resolved against the current working directory, so
    starting the app from any other folder couldn't find the model.
    """
    code = (
        "import json; from src import config; "
        "print(json.dumps({'model': config.MODEL_PATH, 'db': config.DATABASE_PATH, "
        "'logs': config.LOGS_DIR, 'data': config.DATA_DIR, 'base': config.BASE_DIR}))"
    )
    result = _run_python(
        code,
        cwd=str(tmp_path),
        extra_env={
            "MODEL_DIR": "models",
            "DATABASE_PATH": "database/deepshield.db",
            "LOGS_DIR": "logs",
            "DATA_DIR": "datasets/CIC-IDS-2017",
        },
    )
    assert result.returncode == 0, result.stderr
    paths = json.loads(result.stdout.strip().splitlines()[-1])
    base = paths["base"]
    assert paths["model"] == os.path.join(base, "models", "model.keras")
    assert paths["db"] == os.path.join(base, "database", "deepshield.db")
    assert paths["logs"] == os.path.join(base, "logs")
    assert paths["data"] == os.path.join(base, "datasets", "CIC-IDS-2017")


def test_secure_server_defaults():
    code = (
        "import json; from src import config; "
        "print(json.dumps({'host': config.HOST, 'debug': config.FLASK_DEBUG, "
        "'debug_errors': config.DEBUG_ERRORS, 'secret_len': len(config.SECRET_KEY)}))"
    )
    env = {"HOST": "", "FLASK_DEBUG": "", "DEBUG_ERRORS": "", "SECRET_KEY": ""}
    result = _run_python(code, cwd=PROJECT_ROOT, extra_env=env)
    assert result.returncode == 0, result.stderr
    values = json.loads(result.stdout.strip().splitlines()[-1])
    # Empty env values fall back to defaults (unless a developer .env sets them).
    if not os.path.exists(os.path.join(PROJECT_ROOT, ".env")):
        assert values["host"] == "127.0.0.1"
        assert values["debug"] is False
        assert values["debug_errors"] is False
    assert values["secret_len"] >= 32  # never an empty / trivially short key


def test_setup_logging_writes_log_file_even_after_library_imports(tmp_path):
    """
    Library modules used to call logging.basicConfig() at import time,
    which turned setup_logging() into a no-op: logs/app.log was never
    created. Importing them first must no longer prevent file logging.
    """
    logs_dir = tmp_path / "logs"
    code = (
        "import logging\n"
        "from src import cleaning, scaling, sequence_builder, db\n"
        "from src.logging_config import setup_logging\n"
        "setup_logging()\n"
        "setup_logging()  # idempotent: must not add duplicate handlers\n"
        "logging.getLogger('deepshield.test').warning('hello-from-test')\n"
        "root = logging.getLogger()\n"
        "print(len([h for h in root.handlers if getattr(h, '_deepshield_handler', False)]))\n"
        "print(logging.getLevelName(root.level))\n"
    )
    result = _run_python(code, cwd=str(tmp_path), extra_env={"LOGS_DIR": str(logs_dir), "LOG_LEVEL": "DEBUG"})
    assert result.returncode == 0, result.stderr
    out_lines = result.stdout.strip().splitlines()
    assert out_lines[-2] == "2"        # console + file handler, not duplicated
    assert out_lines[-1] == "DEBUG"    # LOG_LEVEL is honoured
    log_file = logs_dir / "app.log"
    assert log_file.exists()
    assert "hello-from-test" in log_file.read_text(encoding="utf-8")


@pytest.mark.parametrize("module", ["src.cleaning", "src.dataset", "src.pipeline", "src.predict",
                                    "src.train", "src.evaluate", "src.live", "src.artifacts"])
def test_library_modules_do_not_configure_root_logging_on_import(module):
    code = (
        "import logging, importlib\n"
        f"importlib.import_module('{module}')\n"
        "print(len(logging.getLogger().handlers))\n"
    )
    if module not in ("src.cleaning",):
        pytest.importorskip("tensorflow")
    result = _run_python(code, cwd=PROJECT_ROOT, extra_env={})
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "0"
