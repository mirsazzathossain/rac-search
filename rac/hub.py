"""Storage: a private Hugging Face dataset repo or, on machines without internet, a folder with the same layout (--offline) that
`python -m rac sync` uploads later. Nothing is written to Google Drive."""
import os, time, random, glob, shutil
from .config import CFG, FAKE, ROOT
from .utils import log, mkd


class Hub:
    """Mirror of the local run folder in a private HF dataset repo. Upload failures are logged and retried (training continues);
    listing or download failures raise, so a run never silently restarts from step 0 and overwrites its own results."""
    def __init__(self, repo):
        self.repo = repo
        self.local = None
        if FAKE or CFG["hub_dir"]:
            self.local = mkd(CFG["hub_dir"] or os.path.join(ROOT, "_hub_mirror"))
            return
        assert repo, "no Hugging Face repo set; results would be lost with the session"
        from huggingface_hub import HfApi
        self.api = HfApi()
        self.api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)

    def push(self, local_dir, path_in_repo, patterns=None, tries=5):
        if self.local is not None:
            dst = os.path.join(self.local, path_in_repo)
            for f in glob.glob(os.path.join(local_dir, "**", "*"), recursive=True):
                rel = os.path.relpath(f, local_dir)
                if os.path.isfile(f) and (patterns is None or any(_fnmatch(rel, p) for p in patterns)):
                    mkd(os.path.dirname(os.path.join(dst, rel)))
                    shutil.copy(f, os.path.join(dst, rel) + ".part")       # never leave a half-written file behind
                    os.replace(os.path.join(dst, rel) + ".part", os.path.join(dst, rel))
            return True
        for t in range(tries):
            try:
                self.api.upload_folder(folder_path=local_dir, path_in_repo=path_in_repo, repo_id=self.repo, repo_type="dataset",
                                       allow_patterns=patterns, commit_message=f"{path_in_repo} {time.strftime('%H:%M:%S')}")
                return True
            except Exception as e:
                log(f"[hub] upload failed ({t + 1}/{tries}): {str(e)[:200]}")
                time.sleep(10 * (t + 1) + random.random() * 10)   # jitter: several sessions commit to one repo
        return False

    def files(self):
        if self.local is not None:
            return [os.path.relpath(f, self.local) for f in glob.glob(os.path.join(self.local, "**", "*"), recursive=True) if os.path.isfile(f)]
        for t in range(5):
            try:
                return self.api.list_repo_files(self.repo, repo_type="dataset")
            except Exception as e:
                log(f"[hub] list failed ({t + 1}/5): {str(e)[:200]}")
                time.sleep(15 * (t + 1))
        raise RuntimeError("cannot list the Hugging Face repo; refusing to start (a restart from step 0 would overwrite results)")

    def pull(self, patterns, local_dir, ignore=()):
        if self.local is not None:
            for rel in self.files():
                if any(_fnmatch(rel, p) for p in patterns) and not any(_fnmatch(rel, p) for p in ignore):
                    mkd(os.path.dirname(os.path.join(local_dir, rel)))
                    shutil.copy(os.path.join(self.local, rel), os.path.join(local_dir, rel))
            return
        from huggingface_hub import snapshot_download
        for t in range(5):
            try:
                snapshot_download(self.repo, repo_type="dataset", allow_patterns=patterns, ignore_patterns=list(ignore) or None,
                                  local_dir=local_dir)
                return
            except Exception as e:
                log(f"[hub] download failed ({t + 1}/5): {str(e)[:200]}")
                time.sleep(15 * (t + 1))
        raise RuntimeError("cannot download from the Hugging Face repo")


def _fnmatch(rel, pat):
    import fnmatch
    return fnmatch.fnmatch(rel, pat)
