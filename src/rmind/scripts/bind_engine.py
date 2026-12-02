"""Give a TensorRT engine its lens sidecar right after it is built.

    python -m rmind.scripts.bind_engine model.engine --onnx model.onnx [--prov key=value ...]

Writes `<engine>.lens.yaml` (the ONNX's embedded lens.yaml plus the sha256 of the engine and of
the ONNX it was built from: `lens.bundle.write_engine_sidecar`) and a README.md in the engine's
directory saying which files belong together. Refuses an ONNX without a lens bundle.
"""

import argparse
import sys
from pathlib import Path

from rmind.preprocess import lens_package


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--prov", nargs="*", default=[], help="key=value provenance")
    arguments = parser.parse_args()
    lens = lens_package()
    extra = dict(item.split("=", 1) for item in arguments.prov)
    sidecar = lens.bundle.write_engine_sidecar(
        arguments.engine, arguments.onnx, extra=extra
    )
    lens.bundle.verify(arguments.engine)
    record = lens.bundle.read(sidecar)
    directory = arguments.engine.parent
    files = [arguments.engine.name]
    if arguments.onnx.parent.resolve() == directory.resolve():
        files += sorted(
            path.name
            for path in directory.glob(f"{arguments.onnx.name}*")
            if not path.name.endswith((".lens.yaml", ".lens.json"))
        )
    (directory / "README.md").write_text(
        lens.bundle.readme(record, files, f"TensorRT engine {arguments.engine.name}")
    )
    sys.stdout.write(f"wrote {sidecar} and {directory / 'README.md'}\n")


if __name__ == "__main__":
    main()
