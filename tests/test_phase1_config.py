"""Phase 1 verification tests: project structure, dependencies, and configuration."""

from __future__ import annotations

import importlib
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.config import ConfigurationError, load_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestProjectStructure(unittest.TestCase):
    """Verify that the repository structure matches AGENTS.md."""

    def test_required_files_and_directories_exist(self) -> None:
        expected_paths = [
            "app.py",
            "backend/__init__.py",
            "backend/chatbot.py",
            "backend/config.py",
            "backend/tools.py",
            "backend/weather_service.py",
            "backend/security.py",
            "FRs.md",
            "NFRs.md",
            "AGENTS.md",
            "README.md",
            "requirements.txt",
            ".env.example",
            ".gitignore",
        ]
        for rel_path in expected_paths:
            with self.subTest(path=rel_path):
                self.assertTrue(
                    (PROJECT_ROOT / rel_path).is_file(),
                    f"Missing expected file: {rel_path}",
                )

    def test_env_example_contains_placeholders_only(self) -> None:
        content = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
        self.assertIn("XAI_API_KEY=your_xai_api_key_here", content)
        self.assertIn("OPENWEATHER_API_KEY=your_openweather_api_key_here", content)

    def test_env_is_ignored_by_git(self) -> None:
        result = subprocess.run(
            ["git", "check-ignore", ".env"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, ".env must be ignored by Git")


class TestDependencies(unittest.TestCase):
    """Verify all required packages from requirements.txt can be imported."""

    def test_required_imports(self) -> None:
        modules = [
            "streamlit",
            "langchain",
            "langchain_xai",
            "langchain_core",
            "requests",
            "dotenv",
            "pydantic",
        ]
        for module_name in modules:
            with self.subTest(module=module_name):
                mod = importlib.import_module(module_name)
                self.assertIsNotNone(mod)


class TestConfiguration(unittest.TestCase):
    """Verify environment variable loading, validation, and secret masking."""

    def test_load_config_from_temp_env_file_and_mask_secrets(self) -> None:
        secret_xai = "dummy-xai-secret-value-123"
        secret_weather = "dummy-weather-secret-value-456"

        with tempfile.TemporaryDirectory() as tmp_dir:
            env_path = Path(tmp_dir) / ".env"
            env_path.write_text(
                f"XAI_API_KEY={secret_xai}\nOPENWEATHER_API_KEY={secret_weather}\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                config = load_config(dotenv_path=env_path, override=True)

                self.assertEqual(config.xai_api_key.get_secret_value(), secret_xai)
                self.assertEqual(
                    config.openweather_api_key.get_secret_value(), secret_weather
                )
                self.assertNotIn(secret_xai, repr(config))
                self.assertNotIn(secret_weather, repr(config))
                self.assertNotIn(secret_xai, str(config))
                self.assertNotIn(secret_weather, str(config))

    def test_missing_all_keys_raises_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            env_path = Path(tmp_dir) / ".env"
            env_path.write_text("", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(ConfigurationError) as ctx:
                    load_config(dotenv_path=env_path, override=True)

        msg = str(ctx.exception)
        self.assertIn("XAI_API_KEY", msg)
        self.assertIn("OPENWEATHER_API_KEY", msg)

    def test_missing_single_key_does_not_expose_other_key(self) -> None:
        present_secret = "dummy-present-secret-789"
        with tempfile.TemporaryDirectory() as tmp_dir:
            env_path = Path(tmp_dir) / ".env"
            env_path.write_text(f"XAI_API_KEY={present_secret}\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(ConfigurationError) as ctx:
                    load_config(dotenv_path=env_path, override=True)

        msg = str(ctx.exception)
        self.assertIn("OPENWEATHER_API_KEY", msg)
        self.assertNotIn("XAI_API_KEY", msg)
        self.assertNotIn(present_secret, msg)

    def test_placeholder_values_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            env_path = Path(tmp_dir) / ".env"
            env_path.write_text(
                "XAI_API_KEY=your_xai_api_key_here\n"
                "OPENWEATHER_API_KEY=your_openweather_api_key_here\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(ConfigurationError) as ctx:
                    load_config(dotenv_path=env_path, override=True)

        msg = str(ctx.exception)
        self.assertIn("XAI_API_KEY", msg)
        self.assertIn("OPENWEATHER_API_KEY", msg)


if __name__ == "__main__":
    unittest.main()
