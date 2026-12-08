"""Build the model integration wheel from the distributed Flash Lab 0.2.8 wheel."""
import argparse
import ast
import base64
import csv
import hashlib
import io
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

SOURCE_SHA256 = "3a69496572615d8f0fa21c086d9b69f92e3a399ddb2b406fc0e17c2cd5cdf5f3"
DIST = "flash_lab_dsl-0.2.8.dist-info/"
TAG = "3sfa16kpr24"
TARGET = "flash_lab_dsl/operators/_sparse_forward/_a5dt_v3/"


def _uncache_activation_bindings(source, filename):
    """Remove the global store from the pinned launcher's existing binding function."""
    tree = ast.parse(source, filename)
    (helper,) = (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_tla_tensor")
    stores = [
        node for node in ast.walk(helper)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Subscript)
        and isinstance(node.targets[0].value, ast.Name)
        and node.targets[0].value.id == "_BINDING_CACHE"
    ]
    if len(stores) != 1:
        raise ValueError(f"Expected one activation binding cache write in {filename}")
    store = stores[0]
    lines = source.splitlines(keepends=True)
    # SMLA may write inside a conditional. Keep the suite valid and preserve
    # its contiguous conversion and bound._torch_storage lifetime handling.
    lines[store.lineno - 1 : store.end_lineno] = [
        b" " * store.col_offset + b"pass  # Keep activation bindings local to the launch.\n"
    ]
    patched = b"".join(lines) + b"\n_SFA_BINDINGS_LAUNCH_LOCAL = True\n"
    compile(patched, filename, "exec")
    return patched


def build(source, destination):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Expected the original flash_lab_dsl 0.2.8 wheel")
    with ZipFile(source) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    for module in ("_smla_launch", "_sfa_launch"):
        path = f"flash_lab_dsl/operators/_sparse_forward/{module}.py"
        files[path] = _uncache_activation_bindings(files[path], path)
    directory = Path(__file__).resolve().parent
    for name in ("__init__.py", "layout.py", "sfa64.py", "sfa64_v2.py", "sfa64_v3.py",
                 "map_compact.py", "bucket_v3.py", "sfa_row_order.py", "order_220.py", "training_suffix.py"):
        files[TARGET + name] = directory.joinpath(name).read_text(encoding="utf-8").encode()
    repo = directory.parents[3]
    files[TARGET + "LICENSE"] = (repo / "LICENSES/CANN-Open-Software-License-2.0.txt").read_bytes()
    files[TARGET + "Apache-2.0.txt"] = (repo / "LICENSE").read_bytes()
    files[TARGET + "NOTICE"] = (
        b"Adapted from CANN/catlass experimental sparse_flash_attention at "
        b"b00c03b0f58ef2ab7a8c2966f67b8d92dc4b40f3. See the included licenses.\n"
    )
    api = "flash_lab_dsl/operators/attention_forward_dsl.py"
    files[api] += (b"\n\n_sparse_flash_attention_028 = sparse_flash_attention\n"
                   b"from ._sparse_forward._a5dt_v3.layout import sparse_flash_attention\n")
    files[DIST + "WHEEL"] = files[DIST + "WHEEL"].replace(b"Tag: ", f"Build: {TAG}\nTag: ".encode(), 1)
    record = DIST + "RECORD"
    files.pop(record)
    rows = io.StringIO()
    writer = csv.writer(rows, lineterminator="\n")
    for name, data in sorted(files.items()):
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        writer.writerow((name, "sha256=" + digest, len(data)))
    writer.writerow((record, "", ""))
    files[record] = rows.getvalue().encode()
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / f"flash_lab_dsl-0.2.8-{TAG}-py3-none-any.whl"
    with tempfile.TemporaryDirectory(dir=destination) as temporary:
        staged = Path(temporary) / output.name
        with ZipFile(staged, "w") as archive:
            for name in sorted(files, key=lambda n: (n.startswith(DIST), n == record, n)):
                member = ZipInfo(name)
                member.create_system = 3
                member.external_attr = 0o100644 << 16
                archive.writestr(member, files[name], compress_type=ZIP_DEFLATED)
        staged.replace(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_wheel", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("dist"))
    args = parser.parse_args()
    print(build(args.source_wheel, args.out_dir))
