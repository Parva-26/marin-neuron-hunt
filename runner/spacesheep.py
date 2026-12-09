"""Publishes one HTML page as a public spacesheep.dev space, over spacesheep's MCP endpoint. Standard library only.

A page is staged (create_upload, then an HTTP PUT), then published with create_space, or with create_version
when the space already exists, so a rerun updates its page in place. Every publish sets the space public and
then checks that it can be opened without signing in.
"""

import json
import urllib.error
import urllib.request

MCP_URL = "https://mcp.spacesheep.dev/mcp"
PROTOCOL = "2025-06-18"
USER_AGENT = "marin-hunt-runner/1.0"


class SpacesheepError(RuntimeError):
    pass


class Client:
    def __init__(self, key, opener=urllib.request.urlopen, timeout=30.0):
        self.key, self.opener, self.timeout = key, opener, timeout
        self.session, self.next_id, self.ready = None, 1, False

    def _post(self, body):
        headers = {"Accept": "application/json, text/event-stream", "Authorization": f"Bearer {self.key}",
                   "Content-Type": "application/json", "MCP-Protocol-Version": PROTOCOL, "User-Agent": USER_AGENT}
        if self.session:
            headers["Mcp-Session-Id"] = self.session
        req = urllib.request.Request(MCP_URL, data=json.dumps(body).encode(), method="POST", headers=headers)
        try:
            with self.opener(req, timeout=self.timeout) as resp:
                self.session = resp.headers.get("Mcp-Session-Id") or self.session
                text = resp.read().decode("utf-8", "replace")
                kind = resp.headers.get("Content-Type") or ""
        except urllib.error.HTTPError as e:
            raise SpacesheepError(f"spacesheep answered {e.code}") from e
        except OSError as e:
            raise SpacesheepError(f"spacesheep couldn't be reached: {e}") from e
        if not text.strip():
            return None
        if "text/event-stream" in kind:
            # One JSON-RPC response arrives as SSE `data:` lines; take the one with our id.
            last = None
            for line in text.splitlines():
                if not line.startswith("data:"):
                    continue
                try:
                    msg = json.loads(line[5:].strip())
                except ValueError:
                    continue
                if msg.get("id") == body.get("id"):
                    return msg
                last = msg
            return last
        try:
            return json.loads(text)
        except ValueError as e:
            raise SpacesheepError("spacesheep sent an unreadable response") from e

    def call(self, name, args=None):
        """Calls a tool and returns its JSON result. A refusal raises SpacesheepError, with `.code` when given."""
        if not self.ready:
            self._post({"jsonrpc": "2.0", "id": self._id(), "method": "initialize",
                        "params": {"protocolVersion": PROTOCOL, "capabilities": {},
                                   "clientInfo": {"name": "marin-hunt-runner", "version": "1"}}})
            self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})
            self.ready = True
        msg = self._post({"jsonrpc": "2.0", "id": self._id(), "method": "tools/call",
                          "params": {"name": name, "arguments": args or {}}})
        if not msg:
            raise SpacesheepError(f"spacesheep sent no response to {name}")
        if msg.get("error") is not None:
            raise SpacesheepError(f"spacesheep {name}: {json.dumps(msg['error'])[:300]}")
        result = msg.get("result") or {}
        text = "\n".join(c.get("text", "") for c in result.get("content") or [] if c.get("type") == "text")
        try:
            value = json.loads(text)
        except ValueError:
            value = None
        refused = result.get("isError") or not isinstance(value, dict) or "code" in value or "error" in value
        if refused:
            err = SpacesheepError(f"spacesheep {name} refused: {text[:300]}")
            err.code = value.get("code") if isinstance(value, dict) else None
            raise err
        return value

    def _id(self):
        self.next_id += 1
        return self.next_id - 1

    def _stage(self, html, title):
        upload = (self.call("create_upload", {"title": title}).get("upload") or {}).get("upload_url")
        if not upload:
            raise SpacesheepError("spacesheep create_upload returned no upload_url")
        req = urllib.request.Request(f"{upload}?path=index.html", data=html.encode(), method="PUT",
                                     headers={"Content-Type": "application/octet-stream", "User-Agent": USER_AGENT})
        try:
            with self.opener(req, timeout=self.timeout) as resp:
                sha = json.loads(resp.read().decode()).get("sha")
        except (OSError, ValueError) as e:
            raise SpacesheepError(f"spacesheep upload failed: {e}") from e
        if not sha:
            raise SpacesheepError("spacesheep upload returned no sha")
        return [{"path": "index.html", "staged_sha": sha}]

    def publish(self, html, *, slug, title, description="", emoji="🧪"):
        """Publishes `html` at @<account>/<slug>, public. Returns {url, space_id, created}."""
        try:
            space = self.call("get_space", {"space": slug})["space"]
        except SpacesheepError as e:
            if getattr(e, "code", None) != "not_found":
                raise
            space = None
        files = self._stage(html, title)
        if space is None:
            space = self.call("create_space", {"title": title, "slug": slug, "description": description[:300],
                                               "emoji": emoji, "visibility": "public", "files": files,
                                               "label": "First publish"})["space"]
            created = True
        else:
            # Naming the live version as the parent lets this key replace a page another key published;
            # without it spacesheep refuses the save as a conflict.
            version = {"space_id": space["id"], "files": files, "label": "Rerun", "background": True}
            if (space.get("head") or {}).get("id"):
                version["parent"] = space["head"]["id"]
            self.call("create_version", version)
            created = False
        # Set on every publish, not only the first: a page someone made private goes public again.
        self.call("update_space", {"space_id": space["id"], "title": title, "description": description[:300],
                                   "visibility": "public"})
        if not is_public(space["id"], self.opener, self.timeout):
            raise SpacesheepError(f"{space.get('url')} was published but can't be opened without signing in")
        return {"url": space["url"], "space_id": space["id"], "created": created}


def preview_url(space_id):
    """The picture spacesheep serves of a public page's first screen (1200x630)."""
    return f"https://spacesheep.app/s/{space_id}/og.png"


def is_public(space_id, opener=urllib.request.urlopen, timeout=30.0):
    req = urllib.request.Request(preview_url(space_id), headers={"User-Agent": USER_AGENT})
    try:
        with opener(req, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except OSError:
        return False
