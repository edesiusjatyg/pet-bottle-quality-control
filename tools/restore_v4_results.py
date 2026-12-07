"""Restore and SHA-256-verify the complete v4 experiment outputs (Python 3.12+)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / 'artifacts' / 'v4'


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def safe_path(root, relative):
    name = PurePosixPath(relative)
    if name.is_absolute() or '..' in name.parts or not name.parts:
        raise ValueError(f'Invalid archive path: {relative}')
    path = root.joinpath(*name.parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Path escapes destination: {relative}')
    return path


def verify(root, files):
    for entry in files:
        path = safe_path(root, entry['path'])
        if not path.is_file() or path.stat().st_size != entry['size'] or sha256(path) != entry['sha256']:
            raise ValueError(f'Missing or changed result: {path}')


def restore(destination=ROOT, verify_only=False):
    destination = Path(destination).resolve()
    manifest = json.loads((ARTIFACTS / 'manifest.json').read_text())
    files = manifest['files']
    if len(files) != manifest['file_count'] or len({f['path'] for f in files}) != len(files):
        raise ValueError('Invalid file inventory')
    if verify_only:
        verify(destination, files)
        print(f'Verified {len(files)} result files in {destination}')
        return
    # Check all existing files before extracting or copying any results.
    for entry in files:
        path = safe_path(destination, entry['path'])
        if path.exists():
            verify(destination, [entry])
    with tempfile.TemporaryDirectory(prefix='aquviva-v4-') as folder:
        temporary = Path(folder)
        archive = temporary / 'results.tar.xz'
        with archive.open('wb') as output:
            for entry in manifest['parts']:
                part = safe_path(ARTIFACTS, entry['path'])
                if part.stat().st_size != entry['size'] or sha256(part) != entry['sha256']:
                    raise ValueError(f'Missing or changed archive part: {part}')
                with part.open('rb') as source:
                    shutil.copyfileobj(source, output)
        if archive.stat().st_size != manifest['archive_size'] or sha256(archive) != manifest['archive_sha256']:
            raise ValueError('Combined archive checksum mismatch')
        staging = temporary / 'extracted'
        staging.mkdir()
        expected = {entry['path'] for entry in files}
        with tarfile.open(archive, 'r:xz') as tar:
            members = tar.getmembers()
            if len(members) != len(expected) or {m.name for m in members} != expected:
                raise ValueError('Archive members differ from manifest')
            for member in members:
                safe_path(staging, member.name)
                if not (member.isfile() or member.islnk()):
                    raise ValueError(f'Unexpected member type: {member.name}')
                if member.islnk() and member.linkname not in expected:
                    raise ValueError(f'Unknown hardlink target: {member.name}')
            tar.extractall(staging, filter='data')
        verify(staging, files)
        for entry in files:
            target = safe_path(destination, entry['path'])
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(safe_path(staging, entry['path']), target)
    verify(destination, files)
    print(f'Restored and verified {len(files)} result files in {destination}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, default=ROOT)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    restore(args.destination, args.verify_only)
