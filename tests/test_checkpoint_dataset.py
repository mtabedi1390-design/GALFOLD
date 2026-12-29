"""Publication/mounting tests for the private checkpoint dataset (mocked CLI)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "kaggle"))

from checkpoint_dataset import (  # noqa: E402
    METADATA_FILE,
    MANIFEST_FILE,
    PublishError,
    build_manifest,
    prepare_dataset_dir,
    publish,
    verify_published,
)

FAKE_SHA = "c" * 64


class Completed:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class FakeKaggle:
    """Records CLI calls and simulates download by copying staged files."""

    def __init__(self, dataset_dir=None, fail=()):
        self.calls = []
        self.dataset_dir = dataset_dir
        self.fail = set(fail)

    def __call__(self, command, **kwargs):
        self.calls.append(list(command))
        verb = command[2] if len(command) > 2 else ""
        if verb in self.fail:
            return Completed(returncode=1, stdout=f"simulated {verb} failure")
        if verb == "download" and self.dataset_dir is not None:
            target = Path(command[command.index("-p") + 1])
            target.mkdir(parents=True, exist_ok=True)
            for item in Path(self.dataset_dir).glob("checkpoint-*"):
                (target / item.name).write_bytes(item.read_bytes())
        return Completed()


def make_checkpoint(tmp_path: Path, payload: bytes = b"weights") -> Path:
    directory = tmp_path / "outputs"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "checkpoint-00000004.pt"
    path.write_bytes(payload)
    return path


def make_manifest(checkpoint: Path, handle="owner/galfold-checkpoints", step=4):
    return build_manifest(
        checkpoint,
        source_run_id="50895461445",
        source_commit="84e7331653d519f0ffab7bb34adafaec31c97331",
        source_job_id="bounded-probe",
        source_step=step,
        compat_fingerprint=FAKE_SHA,
        dataset_handle=handle,
        model_config={"out_vox": 16, "latent": 8},
        dataset_config={"D": 16, "n_systems": 6, "seed": 0},
        optimizer_config={"type": "Adam", "lr": 1e-3},
    )


class TestManifest:
    def test_manifest_records_every_required_field(self, tmp_path):
        checkpoint = make_checkpoint(tmp_path)
        manifest = make_manifest(checkpoint)
        assert manifest["checkpoint_filename"] == "checkpoint-00000004.pt"
        assert manifest["bytes"] == checkpoint.stat().st_size
        assert manifest["sha256"] == hashlib.sha256(b"weights").hexdigest()
        assert manifest["compat_fingerprint"] == FAKE_SHA
        assert manifest["source"]["workflow_run_id"] == "50895461445"
        assert manifest["source"]["commit"].startswith("84e7331")
        assert manifest["source"]["job_id"] == "bounded-probe"
        assert manifest["source"]["step"] == 4
        assert manifest["training"]["model"]["out_vox"] == 16
        assert manifest["training"]["dataset"]["D"] == 16
        assert manifest["training"]["optimizer"]["type"] == "Adam"
        assert manifest["private"] is True

    def test_rejects_non_sha_fingerprint(self, tmp_path):
        checkpoint = make_checkpoint(tmp_path)
        with pytest.raises(PublishError, match="compat_fingerprint"):
            build_manifest(
                checkpoint,
                source_run_id="1",
                source_commit="c" * 40,
                source_job_id="job",
                source_step=4,
                compat_fingerprint="short",
                dataset_handle="owner/slug",
            )


class TestPrepare:
    def test_stages_private_metadata_and_manifest(self, tmp_path):
        checkpoint = make_checkpoint(tmp_path)
        manifest = make_manifest(checkpoint)
        paths = prepare_dataset_dir(
            tmp_path / "dataset", checkpoint, manifest, title="GALFOLD checkpoints"
        )
        metadata = json.loads(paths["metadata"].read_text())
        assert metadata["isPrivate"] is True
        assert metadata["id"] == "owner/galfold-checkpoints"
        assert len(metadata["licenses"]) == 1
        staged = json.loads(paths["manifest"].read_text())
        assert staged["sha256"] == manifest["sha256"]
        # source outputs are untouched
        assert checkpoint.exists()

    def test_refuses_hash_mismatch_against_expectation(self, tmp_path):
        checkpoint = make_checkpoint(tmp_path)
        manifest = make_manifest(checkpoint)
        with pytest.raises(PublishError, match="!= expected"):
            prepare_dataset_dir(
                tmp_path / "dataset",
                checkpoint,
                manifest,
                title="t",
                expected_sha256="d" * 64,
            )

    def test_refuses_truncated_copy(self, tmp_path, monkeypatch):
        checkpoint = make_checkpoint(tmp_path)
        manifest = make_manifest(checkpoint)

        import checkpoint_dataset as module

        real_copy = module.shutil.copy2

        def truncating_copy(src, dst):
            real_copy(src, dst)
            Path(dst).write_bytes(b"trunc")

        monkeypatch.setattr(module.shutil, "copy2", truncating_copy)
        with pytest.raises(PublishError, match="staged copy hash"):
            prepare_dataset_dir(tmp_path / "dataset", checkpoint, manifest, title="t")


class TestPublish:
    def _staged(self, tmp_path):
        checkpoint = make_checkpoint(tmp_path)
        manifest = make_manifest(checkpoint)
        return prepare_dataset_dir(
            tmp_path / "dataset", checkpoint, manifest, title="t"
        )["manifest"].parent

    def test_dry_run_issues_no_command(self, tmp_path):
        dataset_dir = self._staged(tmp_path)
        fake = FakeKaggle()
        result = publish(dataset_dir, message="m", runner=fake)
        assert result["dry_run"] is True and result["published"] is False
        assert fake.calls == []
        assert result["command"][:3] == ["kaggle", "datasets", "version"]

    def test_confirmed_version_uses_private_version_command(self, tmp_path):
        dataset_dir = self._staged(tmp_path)
        fake = FakeKaggle()
        result = publish(dataset_dir, message="stage2a", runner=fake, dry_run=False)
        assert result["published"] is True
        assert fake.calls == [
            ["kaggle", "datasets", "version", "-p", str(dataset_dir), "-m", "stage2a"]
        ]
        assert "--public" not in fake.calls[0]

    def test_first_publication_uses_create(self, tmp_path):
        dataset_dir = self._staged(tmp_path)
        fake = FakeKaggle()
        publish(dataset_dir, message="m", initialise=True, runner=fake, dry_run=False)
        assert fake.calls[0][:3] == ["kaggle", "datasets", "create"]
        assert "--public" not in fake.calls[0]

    def test_failed_publication_is_reported(self, tmp_path):
        dataset_dir = self._staged(tmp_path)
        fake = FakeKaggle(fail={"version"})
        with pytest.raises(PublishError, match="publication failed"):
            publish(dataset_dir, message="m", runner=fake, dry_run=False)

    def test_missing_metadata_is_refused(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(PublishError, match=METADATA_FILE):
            publish(empty, message="m", runner=FakeKaggle(), dry_run=False)


class TestVerifyPublished:
    def _staged(self, tmp_path):
        checkpoint = make_checkpoint(tmp_path)
        manifest = make_manifest(checkpoint)
        return prepare_dataset_dir(
            tmp_path / "dataset", checkpoint, manifest, title="t"
        )["manifest"].parent

    def test_round_trip_hash_matches(self, tmp_path):
        dataset_dir = self._staged(tmp_path)
        fake = FakeKaggle(dataset_dir=dataset_dir)
        result = verify_published(
            dataset_dir, workdir=tmp_path / "download", runner=fake, dry_run=False
        )
        assert result["verified"] is True
        assert result["sha256"] == hashlib.sha256(b"weights").hexdigest()
        assert "-d" in fake.calls[0] and "--unzip" in fake.calls[0]

    def test_tampered_download_is_rejected(self, tmp_path):
        dataset_dir = self._staged(tmp_path)

        def corrupting_runner(command, **kwargs):
            target = Path(command[command.index("-p") + 1])
            target.mkdir(parents=True, exist_ok=True)
            (target / "checkpoint-00000004.pt").write_bytes(b"tampered")
            return Completed()

        with pytest.raises(PublishError, match="!= manifest"):
            verify_published(
                dataset_dir,
                workdir=tmp_path / "download",
                runner=corrupting_runner,
                dry_run=False,
            )

    def test_dry_run_verification_is_explicit(self, tmp_path):
        dataset_dir = self._staged(tmp_path)
        fake = FakeKaggle(dataset_dir=dataset_dir)
        result = verify_published(dataset_dir, workdir=tmp_path / "dl", runner=fake)
        assert result["dry_run"] is True and result["verified"] is False
        assert fake.calls == []


class TestCheckReport:
    def _report(self, **overrides):
        report = {
            "commit": "84e7331653d519f0ffab7bb34adafaec31c97331",
            "identities": {
                "compatibility_fingerprint": FAKE_SHA,
                "provenance": {"commit": "84e7331"},
            },
            "optimization": {"final_step": 4},
        }
        report.update(overrides)
        return report

    def test_agreeing_report_passes(self):
        from checkpoint_dataset import check_report

        result = check_report(
            self._report(), expected_fingerprint=FAKE_SHA, expected_step=4
        )
        assert result["fingerprint_agrees"] is True
        assert result["step"] == 4

    def test_mismatched_fingerprint_is_refused(self):
        from checkpoint_dataset import PublishError, check_report

        with pytest.raises(PublishError, match="fingerprint"):
            check_report(self._report(), expected_fingerprint="d" * 64)

    def test_mismatched_step_is_refused(self):
        from checkpoint_dataset import PublishError, check_report

        with pytest.raises(PublishError, match="step"):
            check_report(self._report(), expected_fingerprint=FAKE_SHA, expected_step=5)

    def test_report_without_identity_is_not_trusted(self):
        from checkpoint_dataset import PublishError, check_report

        report = self._report()
        del report["identities"]
        with pytest.raises(PublishError, match="no compatibility fingerprint"):
            check_report(report, expected_fingerprint=FAKE_SHA)
