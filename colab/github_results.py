"""Persist Colab checkpoints and reports on a separate GitHub branch."""

import base64
import json
import os
import re
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


class GitHubResults:
    def __init__(self, repository, game_id, period, digest):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
            raise ValueError("Set the GitHub repository as owner/name")
        self.token = os.environ.pop("SPADL_GITHUB_TOKEN", None)
        if not self.token:
            raise ValueError("GitHub persistence requires SPADL_GITHUB_TOKEN in the runtime environment")
        self.branch = "colab-results"
        self.repo_api = f"https://api.github.com/repos/{repository}"
        self.repository = repository
        self.checkpoints = set()
        slug = re.sub(r"[^A-Za-z0-9_-]", "-", game_id).strip("-") or "match"
        self.run_path = f"output/colab/{slug}-period-{period}/{digest}"

    def request(self, path, method="GET", data=None):
        req = Request(self.repo_api + path, method=method,
                      data=json.dumps(data).encode() if data is not None else None,
                      headers={"Accept": "application/vnd.github+json", "Authorization": f"Bearer {self.token}",
                               "Content-Type": "application/json", "X-GitHub-Api-Version": "2022-11-28",
                               "User-Agent": "video-to-spadl"})
        with urlopen(req, timeout=45) as response:
            return json.load(response)

    def find(self, path):
        try:
            return self.request(path)
        except HTTPError as error:
            if error.code != 404:
                raise
            return None

    def ensure_branch(self):
        ref_path = f"/git/ref/heads/{self.branch}"
        if self.find(ref_path):
            return
        default = self.request("")["default_branch"]
        sha = self.request(f"/git/ref/heads/{quote(default, safe='/')}")["object"]["sha"]
        try:
            self.request("/git/refs", "POST", {"ref": f"refs/heads/{self.branch}", "sha": sha})
        except HTTPError as error:
            if error.code != 422 or not self.find(ref_path):
                raise

    def restore(self, checkpoints):
        self.ensure_branch()
        ref = urlencode({"ref": self.branch})
        folder = f"/contents/{self.run_path}/checkpoints"
        items = self.find(f"{folder}?{ref}") or []
        for entry in items:
            name = entry["name"]
            local = checkpoints / name
            if entry["type"] != "file" or not re.fullmatch(r"chunk-[0-9]+\.json", name):
                continue
            self.checkpoints.add(name)
            if local.exists():
                continue
            content = self.request(f"{folder}/{name}?{ref}")
            temporary = local.with_suffix(".tmp")
            temporary.write_bytes(base64.b64decode(content["content"]))
            temporary.replace(local)

    def save(self, file, subfolder=""):
        path = f"/contents/{self.run_path}/{subfolder}{file.name}"
        remote = self.find(f"{path}?{urlencode({'ref': self.branch})}")
        content = base64.b64encode(file.read_bytes()).decode()
        data = {"message": f"Store Colab {file.name}", "content": content, "branch": self.branch}
        if remote:
            if remote.get("content", "").replace("\n", "") == content:
                return
            data["sha"] = remote["sha"]
        self.request(path, "PUT", data)

    def save_checkpoint(self, file):
        try:
            self.save(file, "checkpoints/")
            self.checkpoints.add(file.name)
        except OSError as error:
            print(f"{file.name} | saved to Colab only because GitHub sync failed: {error}", flush=True)

    @property
    def url(self):
        return f"https://github.com/{self.repository}/tree/{self.branch}/{self.run_path}"
