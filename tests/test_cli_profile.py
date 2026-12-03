"""`mira profile` writes the first-run settings. Runs against a temp mira.yaml (MIRA_CONFIG),
never the real one, and loads no model."""
import re

import pytest

import mira_cli


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    path = tmp_path / "mira.yaml"
    path.write_text("model: mlx-community/Qwen3.6-35B-A3B-4bit\n# context_window: 65536\n")
    monkeypatch.setenv("MIRA_CONFIG", str(path))
    return path


def value(path, key):
    m = re.search(rf"^{key}:\s*(\S+)", path.read_text(), re.M)
    return m.group(1) if m else None


@pytest.mark.parametrize("ram", [16.0, 32.0])
def test_quickstart_always_sets_the_small_model(cfg, monkeypatch, ram):
    monkeypatch.setattr(mira_cli, "_ram_gb", lambda: ram)
    assert mira_cli.apply_profile("quickstart") == 0
    assert value(cfg, "model") == mira_cli.QUICKSTART_MODEL
    assert value(cfg, "context_window") == "16384"
    assert value(cfg, "mira_mlx_vision") == "false"
    # A 4B model needs gentler sampling than the 35B defaults.
    assert value(cfg, "repetition_penalty") == "1.0"
    assert value(cfg, "mira_mlx_kv_bits") == "8"


def test_recommended_keeps_an_existing_model(cfg, monkeypatch):
    monkeypatch.setattr(mira_cli, "_ram_gb", lambda: 32.0)
    mira_cli.apply_profile("quickstart")
    mira_cli.apply_profile("recommended")
    assert value(cfg, "model") == mira_cli.QUICKSTART_MODEL


@pytest.mark.parametrize("ram,expected", [(32.0, mira_cli.BIG_MODEL), (16.0, mira_cli.SMALL_MODEL)])
def test_force_model_leaves_quickstart_for_the_full_model(cfg, monkeypatch, ram, expected):
    monkeypatch.setattr(mira_cli, "_ram_gb", lambda: ram)
    mira_cli.apply_profile("quickstart")
    mira_cli.apply_profile("recommended", force_model=True)
    assert value(cfg, "model") == expected
    assert value(cfg, "context_window") == "32768"
    assert value(cfg, "repetition_penalty") == "1.15"
    assert value(cfg, "mira_mlx_kv_bits") == "4"


def test_unknown_profile_is_rejected(cfg):
    assert mira_cli.apply_profile("nope") == 1
