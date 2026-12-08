"""Test activation ownership in the built Flash Lab wheel without device code."""
import base64
import csv
import gc
import hashlib
import weakref
from array import array
from zipfile import ZipFile

import pytest

from flashinfer.catlass_dsl.attention.sfa_a5dt_v3 import build_flash_lab_wheel as builder


LAUNCH_DIR = "flash_lab_dsl/operators/_sparse_forward/"


@pytest.fixture
def packaged_launchers(tmp_path, monkeypatch):
    # A small synthetic input with the SMLA and SFA 0.2.8 binding-cache patterns.
    smla = """
_BINDING_CACHE = {}
def _tla_tensor(value, layout_tag=None):
    key = (id(value), value.shape, layout_tag) if value.contiguous else None
    hit = _BINDING_CACHE.get(key)
    if hit is not None:
        return hit[1]
    bound = bind(value, layout_tag=layout_tag)
    bound._torch_storage = value
    if key is not None:
        _BINDING_CACHE[key] = (value, bound)
    return bound
"""
    sfa = """
_BINDING_CACHE = {}
def _tla_tensor(value):
    key = (id(value), value.shape)
    hit = _BINDING_CACHE.get(key)
    if hit is not None:
        return hit[1]
    bound = from_dlpack(value, origin_shape=(len(value), 1)).mark_layout_dynamic()
    _BINDING_CACHE[key] = (value, bound)
    return bound
"""
    orig = tmp_path / "flash_lab_dsl-0.2.8-py3-none-any.whl"
    with ZipFile(orig, "w") as z:
        z.writestr(LAUNCH_DIR + "_smla_launch.py", smla)
        z.writestr(LAUNCH_DIR + "_sfa_launch.py", sfa)
        z.writestr("flash_lab_dsl/operators/attention_forward_dsl.py", "sparse_flash_attention = None\n")
        z.writestr(builder.DIST + "WHEEL", "Wheel-Version: 1.0\nTag: py3-none-any\n")
        z.writestr(builder.DIST + "RECORD", "")
    monkeypatch.setattr(builder, "SOURCE_SHA256", hashlib.sha256(orig.read_bytes()).hexdigest())
    return builder.build(orig, tmp_path / "dist")


@pytest.mark.parametrize("launcher", ["_smla_launch", "_sfa_launch"])
def test_binding_lifetime_in_built_wheel(packaged_launchers, launcher):
    class Bound:
        def mark_layout_dynamic(self):
            return self

    def from_dlpack(value, *, origin_shape):
        assert origin_shape == (len(value), 1)
        binding = Bound()
        binding.owner = value
        return binding

    namespace = {"bind": lambda value, layout_tag: Bound(), "from_dlpack": from_dlpack}
    filename = LAUNCH_DIR + launcher + ".py"
    with ZipFile(packaged_launchers) as archive:
        source = archive.read(filename)
        rows = csv.reader(archive.read(builder.DIST + "RECORD").decode().splitlines())
        row = next(row for row in rows if row[0] == filename)
        digest = base64.urlsafe_b64encode(hashlib.sha256(source).digest()).decode().rstrip("=")
        assert row[1:] == ["sha256=" + digest, str(len(source))]
        exec(compile(source, filename, "exec"), namespace)

    activation = array("f", range(8))
    storage = weakref.ref(activation)
    bound = namespace["_tla_tensor"](memoryview(activation)[2:])
    del activation
    gc.collect()
    assert storage() is not None
    del bound
    gc.collect()
    assert storage() is None
    assert namespace["_SFA_BINDINGS_LAUNCH_LOCAL"] is True
