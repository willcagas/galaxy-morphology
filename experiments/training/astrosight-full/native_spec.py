"""Load and validate the locally frozen 44,352-training-galaxy decision spec."""
from importlib.util import module_from_spec, spec_from_file_location
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory

from trajectory.lib.benchmark_submission import SubmissionUpload

HERE = Path(__file__).resolve().parent
loader = spec_from_file_location("galaxy_native_spec_factory", HERE.parent / "scale8k/native_spec.py")
factory = module_from_spec(loader)
loader.loader.exec_module(factory)


SUPPORT_FILES = ("tasks.json", "harness.py", "decision_harness.py")
CONTEXT_FILES = (*SUPPORT_FILES, "Dockerfile", "images.tar")


def transport_fingerprint(root):
    hashes = {name: factory.file_sha(root / name) for name in CONTEXT_FILES}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def prepare_transport(source):
    """Archive only the images. After extraction, /app has the frozen contents."""
    transport = HERE / "transport-tar-v1"
    tasks = json.loads((source / "tasks.json").read_text())
    dockerfile = (source / "Dockerfile").read_text()
    original = "COPY images/ /app/images/\n"
    if dockerfile.count(original) != 1:
        raise ValueError("Frozen image copy instruction changed")
    dockerfile = dockerfile.replace(original, "COPY images.tar /tmp/images.tar\n"
                                    "RUN mkdir -p /app/images && tar -xf /tmp/images.tar -C /app/images && rm /tmp/images.tar\n")
    if not transport.exists():
        with TemporaryDirectory(prefix=".galaxy-archive-", dir=HERE) as scratch:
            candidate = Path(scratch) / "context"
            candidate.mkdir()
            for name in SUPPORT_FILES:
                shutil.copyfile(source / name, candidate / name)
            (candidate / "Dockerfile").write_text(dockerfile)
            with tarfile.open(candidate / "images.tar", "w", format=tarfile.USTAR_FORMAT) as archive:
                for key in sorted(tasks):
                    filename = f"{key}.jpg"
                    image = source / "images" / filename
                    member = tarfile.TarInfo(filename)
                    member.size = image.stat().st_size
                    member.mode = 0o644
                    with image.open("rb") as stream:
                        archive.addfile(member, stream)
            try:
                candidate.rename(transport)
            except OSError:
                if not transport.is_dir():
                    raise
    if {path.name for path in transport.iterdir()} != set(CONTEXT_FILES):
        raise ValueError("Unexpected upload context membership")
    if (transport / "Dockerfile").read_text() != dockerfile or any(
            factory.file_sha(transport / name) != factory.file_sha(source / name) for name in SUPPORT_FILES):
        raise ValueError("Upload runtime differs from the validated frozen harness or labels")
    remaining = {f"{key}.jpg": row["sha256"] for key, row in tasks.items()}
    with tarfile.open(transport / "images.tar", "r|") as archive:
        for member in archive:
            expected = remaining.pop(member.name, None)
            if expected is None or not member.isreg():
                raise ValueError(f"Unexpected image archive member {member.name}")
            if hashlib.sha256(archive.extractfile(member).read()).hexdigest() != expected:
                raise ValueError(f"Archived image differs from frozen pixels: {member.name}")
    if remaining:
        raise ValueError(f"Missing {len(remaining)} required images")
    SubmissionUpload.validate_runtime_context("Dockerfile", len(CONTEXT_FILES),
                                              sum((transport / name).stat().st_size for name in CONTEXT_FILES))
    return transport


def build_spec():
    spec, source = factory.build_spec(HERE / "frozen")
    return spec, prepare_transport(source)


if __name__ == "__main__":
    spec, root = build_spec()
    print(json.dumps({"name": spec.name, "root": str(root), "type": spec.benchmark_type,
                      "counts": dict(factory.Counter(t.split for t in spec.tasks)),
                      "sdk": factory.version("trajectory-sdk")}))
