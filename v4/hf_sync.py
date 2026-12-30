#!/usr/bin/env python3
"""Private Hugging Face Hub checkpoint sync helper for Drishi v0.6 シ.

Security:
  - NEVER stores or hardcodes any HF token in source files.
  - Reads `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`) from the environment, falling back
    to the cached `hf auth login` token.
  - Default repo visibility is strictly `private=True`.

Crash safety:
  - `atomic_push_resume()` uploads to `<prefix>/staging_resume.pt`, verifies remote
    file size and LFS SHA-256 against the local file, then performs a SINGLE atomic
    server-side commit rotating `latest_resume.pt -> prev_resume.pt`,
    `staging_resume.pt -> latest_resume.pt`, and updating `resume_manifest.json`
    via `CommitOperationCopy` (no second upload of multi-GB weights).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_REPO_NAME = "drishi-v04-checkpoints"
DEFAULT_PREFIX = "v06"


def _get_token() -> Optional[str]:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


def sha256_file(path: str, chunk_size: int = 8 * 1024 * 1024) -> Tuple[int, str]:
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
            size += len(buf)
    return size, h.hexdigest()


def _join_remote(prefix: str, filename: str) -> str:
    pfx = prefix.strip("/")
    return f"{pfx}/{filename}" if pfx else filename


def _extract_lfs_sha(sib: Any) -> Optional[str]:
    lfs = getattr(sib, "lfs", None)
    if lfs is None:
        return None
    if isinstance(lfs, dict):
        return lfs.get("sha256")
    return getattr(lfs, "sha256", None)


def _extract_size(sib: Any) -> Optional[int]:
    sz = getattr(sib, "size", None)
    if sz is not None:
        return int(sz)
    lfs = getattr(sib, "lfs", None)
    if isinstance(lfs, dict) and lfs.get("size") is not None:
        return int(lfs["size"])
    if lfs is not None and getattr(lfs, "size", None) is not None:
        return int(lfs.size)
    return None


def resolve_repo_id(repo_id: Optional[str] = None, repo_name: str = DEFAULT_REPO_NAME) -> str:
    from huggingface_hub import HfApi

    api = HfApi(token=_get_token())
    if repo_id and "/" in repo_id:
        return repo_id
    info = api.whoami()
    user = info["name"]
    name = repo_id or repo_name
    return f"{user}/{name}"


def ensure_private_repo(repo_id: Optional[str] = None, repo_name: str = DEFAULT_REPO_NAME) -> str:
    from huggingface_hub import HfApi

    api = HfApi(token=_get_token())
    rid = resolve_repo_id(repo_id, repo_name=repo_name)
    api.create_repo(repo_id=rid, repo_type="model", private=True, exist_ok=True)
    return rid


def push_files(
    repo_id: str,
    local_paths: List[str],
    remote_prefix: str = DEFAULT_PREFIX,
    commit_message: str = "Update Drishi v0.6 checkpoint",
) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=_get_token())
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    for lp in local_paths:
        if not os.path.exists(lp):
            print(f"[HF] Skip missing file: {lp}")
            continue
        fname = os.path.basename(lp)
        path_in_repo = _join_remote(remote_prefix, fname)
        sz_mb = os.path.getsize(lp) / (1024 * 1024)
        print(f"[HF] Uploading {lp} ({sz_mb:.1f} MB) -> {repo_id}/{path_in_repo} ...", flush=True)
        api.upload_file(
            path_or_fileobj=lp,
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type="model",
            commit_message=commit_message,
        )
        print(f"[HF] Uploaded {path_in_repo}", flush=True)


def atomic_push_resume(
    repo_id: str,
    local_path: str,
    remote_prefix: str = DEFAULT_PREFIX,
    metadata: Optional[Dict[str, Any]] = None,
    commit_message: Optional[str] = None,
    latest_name: str = "latest_resume.pt",
    prev_name: str = "prev_resume.pt",
    staging_name: str = "staging_resume.pt",
    manifest_name: str = "resume_manifest.json",
) -> Dict[str, Any]:
    """Crash-safe resume upload using staging verification + server-side LFS rotation."""
    from huggingface_hub import (
        CommitOperationAdd,
        CommitOperationCopy,
        CommitOperationDelete,
        HfApi,
    )

    if not os.path.exists(local_path):
        raise FileNotFoundError(f"Resume file not found: {local_path}")

    local_size, local_sha = sha256_file(local_path)
    api = HfApi(token=_get_token())
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)

    staging_path = _join_remote(remote_prefix, staging_name)
    latest_path = _join_remote(remote_prefix, latest_name)
    prev_path = _join_remote(remote_prefix, prev_name)
    manifest_path = _join_remote(remote_prefix, manifest_name)

    sz_mb = local_size / (1024 * 1024)
    msg = commit_message or f"Atomic resume rotation ({remote_prefix.strip('/')})"
    print(
        f"[HF] Staging {local_path} ({sz_mb:.2f} MB, sha256={local_sha[:12]}...) "
        f"-> {repo_id}/{staging_path} ...",
        flush=True,
    )
    api.upload_file(
        path_or_fileobj=local_path,
        path_in_repo=staging_path,
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"stage {latest_name}",
    )

    # Verify uploaded staging object before rotating anything
    info = api.repo_info(repo_id=repo_id, repo_type="model", files_metadata=True)
    sibs = {s.rfilename: s for s in (info.siblings or [])}
    if staging_path not in sibs:
        raise RuntimeError(f"Verification failed: {staging_path} missing after upload")
    st_sib = sibs[staging_path]
    remote_size = _extract_size(st_sib)
    remote_sha = _extract_lfs_sha(st_sib)
    if remote_size is not None and remote_size != local_size:
        raise RuntimeError(
            f"Verification failed: {staging_path} size mismatch (remote={remote_size} != local={local_size})"
        )
    if remote_sha is not None and remote_sha != local_sha:
        raise RuntimeError(
            f"Verification failed: {staging_path} LFS sha256 mismatch (remote={remote_sha} != local={local_sha})"
        )

    has_latest = latest_path in sibs
    has_prev = prev_path in sibs

    # Preserve previous latest metadata as fallback info if manifest exists
    prev_info: Optional[Dict[str, Any]] = None
    if has_latest:
        lat_sib = sibs[latest_path]
        prev_info = {
            "path": prev_path,
            "size_bytes": _extract_size(lat_sib),
            "sha256": _extract_lfs_sha(lat_sib),
        }

    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "remote_prefix": remote_prefix.strip("/"),
        "latest": {
            "path": latest_path,
            "size_bytes": local_size,
            "sha256": local_sha,
            "verified_lfs_sha": remote_sha is not None,
        },
        "prev": prev_info,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    if metadata:
        manifest["metadata"] = metadata

    ops = []
    if has_prev:
        ops.append(CommitOperationDelete(path_in_repo=prev_path))
    if has_latest:
        ops.append(CommitOperationCopy(src_path_in_repo=latest_path, path_in_repo=prev_path))
        ops.append(CommitOperationDelete(path_in_repo=latest_path))
    ops.append(CommitOperationCopy(src_path_in_repo=staging_path, path_in_repo=latest_path))
    ops.append(CommitOperationDelete(path_in_repo=staging_path))
    ops.append(
        CommitOperationAdd(
            path_in_repo=manifest_path,
            path_or_fileobj=json.dumps(manifest, indent=2).encode("utf-8"),
        )
    )

    api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=ops,
        commit_message=msg,
    )
    print(
        f"[HF] Atomically rotated {staging_path} -> {latest_path}"
        f"{f' (old -> {prev_path})' if has_latest else ''} + {manifest_path}",
        flush=True,
    )
    return manifest


def pull_file(
    repo_id: str,
    filename: str,
    local_dir: str,
    dest_path: Optional[str] = None,
) -> Optional[str]:
    """Download `filename` from HF repo into `local_dir`, optionally moving atomically to `dest_path`."""
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    token = _get_token()
    api = HfApi(token=token)
    try:
        files = api.list_repo_files(repo_id=repo_id, repo_type="model")
    except Exception as e:
        print(f"[HF] Could not list {repo_id}: {e}", flush=True)
        return None
    if filename not in files:
        print(f"[HF] {filename} not present in {repo_id}", flush=True)
        return None

    os.makedirs(local_dir, exist_ok=True)
    print(f"[HF] Downloading {repo_id}/{filename} -> {local_dir} ...", flush=True)
    try:
        dl_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="model",
            local_dir=local_dir,
            token=token,
        )
    except EntryNotFoundError:
        return None

    if dest_path is not None and os.path.abspath(dl_path) != os.path.abspath(dest_path):
        os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
        try:
            os.replace(dl_path, dest_path)
        except OSError:
            tmp = dest_path + ".tmp"
            shutil.copy2(dl_path, tmp)
            os.replace(tmp, dest_path)
            os.remove(dl_path)
        print(f"[HF] Moved {dl_path} -> {dest_path}", flush=True)
        return dest_path

    print(f"[HF] Downloaded {dl_path}", flush=True)
    return dl_path


def _verify_local_against_expected(
    path: str,
    expected_size: Optional[int],
    expected_sha: Optional[str],
) -> bool:
    if not os.path.exists(path):
        return False
    actual_size, actual_sha = sha256_file(path)
    if expected_size is not None and actual_size != int(expected_size):
        print(f"[HF] Size mismatch on {path}: got {actual_size}, expected {expected_size}", flush=True)
        return False
    if expected_sha is not None and actual_sha != expected_sha:
        print(f"[HF] SHA-256 mismatch on {path}: got {actual_sha}, expected {expected_sha}", flush=True)
        return False
    return True


def pull_resume_with_fallback(
    repo_id: str,
    local_dir: str,
    remote_prefix: str = DEFAULT_PREFIX,
    dest_name: str = "latest_resume.pt",
    latest_name: str = "latest_resume.pt",
    prev_name: str = "prev_resume.pt",
    manifest_name: str = "resume_manifest.json",
) -> Optional[str]:
    """Pull latest_resume.pt (verified via resume_manifest.json), falling back to prev_resume.pt."""
    dest_path = os.path.join(local_dir, dest_name)
    manifest_remote = _join_remote(remote_prefix, manifest_name)
    manifest: Optional[Dict[str, Any]] = None

    m_local = pull_file(repo_id, manifest_remote, local_dir)
    if m_local and os.path.exists(m_local):
        try:
            with open(m_local, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except Exception as e:
            print(f"[HF] Warning: could not parse {manifest_remote}: {e}", flush=True)

    candidates = [
        ("latest", _join_remote(remote_prefix, latest_name), (manifest or {}).get("latest")),
        ("prev", _join_remote(remote_prefix, prev_name), (manifest or {}).get("prev")),
    ]
    for label, remote_file, info in candidates:
        got = pull_file(repo_id, remote_file, local_dir, dest_path=dest_path)
        if not got:
            continue
        exp_sz = info.get("size_bytes") if isinstance(info, dict) else None
        exp_sha = info.get("sha256") if isinstance(info, dict) else None
        if _verify_local_against_expected(got, exp_sz, exp_sha):
            print(f"[HF] Using verified {label} resume checkpoint -> {got}", flush=True)
            return got
        print(f"[HF] Discarding corrupt {label} resume checkpoint: {got}", flush=True)
        os.remove(got)
    return None


def main() -> None:
    p = argparse.ArgumentParser(description="Sync Drishi v0.6 checkpoints with private HF model repo")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("ensure", help="Create private repo if missing and print repo_id")
    p_init.add_argument("--repo", default=None, help="repo_id or repo name (default drishi-v04-checkpoints)")

    p_push = sub.add_parser("push", help="Upload files to private HF repo")
    p_push.add_argument("--repo", default=None)
    p_push.add_argument("--prefix", default=DEFAULT_PREFIX)
    p_push.add_argument("--msg", default="Update Drishi v0.6 checkpoint")
    p_push.add_argument("files", nargs="+")

    p_pres = sub.add_parser("push-resume", help="Crash-safe staged upload + server-side LFS rotation")
    p_pres.add_argument("--repo", default=None)
    p_pres.add_argument("--prefix", default=DEFAULT_PREFIX)
    p_pres.add_argument("--msg", default=None)
    p_pres.add_argument("file")

    p_pull = sub.add_parser("pull", help="Download a file from private HF repo")
    p_pull.add_argument("--repo", default=None)
    p_pull.add_argument("--local-dir", required=True)
    p_pull.add_argument("--dest", default=None)
    p_pull.add_argument("filename")

    p_pulr = sub.add_parser("pull-resume", help="Download verified latest_resume.pt with prev fallback")
    p_pulr.add_argument("--repo", default=None)
    p_pulr.add_argument("--prefix", default=DEFAULT_PREFIX)
    p_pulr.add_argument("--local-dir", required=True)
    p_pulr.add_argument("--dest-name", default="latest_resume.pt")

    args = p.parse_args()
    if args.cmd == "ensure":
        print(ensure_private_repo(args.repo))
    elif args.cmd == "push":
        rid = ensure_private_repo(args.repo)
        push_files(rid, args.files, remote_prefix=args.prefix, commit_message=args.msg)
    elif args.cmd == "push-resume":
        rid = ensure_private_repo(args.repo)
        atomic_push_resume(rid, args.file, remote_prefix=args.prefix, commit_message=args.msg)
    elif args.cmd == "pull":
        rid = resolve_repo_id(args.repo)
        got = pull_file(rid, args.filename, args.local_dir, dest_path=args.dest)
        sys.exit(0 if got else 1)
    elif args.cmd == "pull-resume":
        rid = resolve_repo_id(args.repo)
        got = pull_resume_with_fallback(
            rid, args.local_dir, remote_prefix=args.prefix, dest_name=args.dest_name
        )
        sys.exit(0 if got else 1)


if __name__ == "__main__":
    main()
