"""CUDA DLLs from the nvidia-*-cu12 wheels must reach PATH on Windows.

ctranslate2 loads cublas64_12.dll with a plain LoadLibrary when the first encode runs: the model
loads fine on device="cuda"/"auto", then transcribe raises
"RuntimeError: Library cublas64_12.dll is not found or cannot be loaded" and Whisper drops to CPU.
os.add_dll_directory does not reach that LoadLibrary (verified); PATH does.
"""
import os

from backend.services import whisper_runtime as wr


def _fake_wheels(root, *subs):
    for sub in subs:
        (root / "nvidia" / sub / "bin").mkdir(parents=True)
        (root / "nvidia" / sub / "bin" / f"{sub}64_x.dll").write_bytes(b"")


def test_windows_puts_wheel_bins_on_path_once(tmp_path, monkeypatch):
    _fake_wheels(tmp_path, "cublas", "cudnn")
    monkeypatch.setattr(wr.sys, "path", [str(tmp_path)])
    monkeypatch.setenv("PATH", "C:\\existing")

    added = wr.ensure_cuda_dlls_on_path(platform="win32")
    assert added == [str(tmp_path / "nvidia" / "cublas" / "bin"), str(tmp_path / "nvidia" / "cudnn" / "bin")]
    assert os.environ["PATH"].split(os.pathsep) == [*added, "C:\\existing"]

    assert wr.ensure_cuda_dlls_on_path(platform="win32") == []
    assert os.environ["PATH"].split(os.pathsep) == [*added, "C:\\existing"]


def test_other_platforms_leave_path_alone(tmp_path, monkeypatch):
    _fake_wheels(tmp_path, "cublas")
    monkeypatch.setattr(wr.sys, "path", [str(tmp_path)])
    monkeypatch.setenv("PATH", "/usr/bin")
    assert wr.ensure_cuda_dlls_on_path(platform="linux") == []
    assert os.environ["PATH"] == "/usr/bin"


def test_no_wheels_is_a_no_op(tmp_path, monkeypatch):
    monkeypatch.setattr(wr.sys, "path", [str(tmp_path)])
    monkeypatch.setenv("PATH", "C:\\existing")
    assert wr.ensure_cuda_dlls_on_path(platform="win32") == []
    assert os.environ["PATH"] == "C:\\existing"


def test_ensure_on_path_wires_cuda_dlls(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOCLIP_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(wr, "_data_dir", lambda: tmp_path)
    calls = []
    monkeypatch.setattr(wr, "ensure_cuda_dlls_on_path", lambda: calls.append(1) or [])
    wr.ensure_on_path()
    assert calls == [1]
