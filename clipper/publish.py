"""Scheduled publishing to YouTube Shorts, TikTok and Instagram Reels.

Accounts are connected with each platform's OAuth flow. You register your
own developer app and set its credentials in the environment:

    YouTube    CLIPPER_YOUTUBE_CLIENT_ID, CLIPPER_YOUTUBE_CLIENT_SECRET
               (a Google Cloud OAuth client with the YouTube Data API v3 enabled)
    TikTok     CLIPPER_TIKTOK_CLIENT_KEY, CLIPPER_TIKTOK_CLIENT_SECRET
               (a TikTok for Developers app with the Content Posting API)
    Instagram  CLIPPER_INSTAGRAM_APP_ID, CLIPPER_INSTAGRAM_APP_SECRET
               (a Meta app using the Instagram API with Instagram Login;
               the account must be a professional account)

Tokens are kept in data/accounts.json (readable only by you) and refreshed
when they expire. Scheduled posts live in data/schedule.json. While the web
server runs, a background thread publishes them when they fall due, and
retries a failed upload up to MAX_ATTEMPTS times. Without the server,
`python -m clipper publish-due` publishes whatever is due (run it from cron).
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass
from pathlib import Path

import httpx

from .config import DATA_DIR

log = logging.getLogger(__name__)

ACCOUNTS_FILE = DATA_DIR / "accounts.json"
SCHEDULE_FILE = DATA_DIR / "schedule.json"
MAX_ATTEMPTS = 3
RETRY_DELAYS = (120, 600, 1800)   # seconds before the 2nd, 3rd... attempt
CHECK_EVERY = 20                  # seconds between scheduler passes
_sleep = time.sleep               # replaced in tests
_lock = threading.RLock()


class PublishError(Exception):
    """A failed publish. `retry` says whether trying again later may help."""

    def __init__(self, message: str, retry: bool = True):
        super().__init__(message)
        self.retry = retry


@dataclass(frozen=True)
class Platform:
    id: str
    label: str
    id_env: str
    secret_env: str
    authorize_url: str
    scopes: tuple[str, ...]
    caption_limit: int

    @property
    def client_id(self) -> str:
        return os.environ.get(self.id_env, "")

    @property
    def client_secret(self) -> str:
        return os.environ.get(self.secret_env, "")

    @property
    def configured(self) -> bool:
        return bool(self.client_id and self.client_secret)


PLATFORMS: dict[str, Platform] = {
    "youtube": Platform(
        "youtube", "YouTube Shorts", "CLIPPER_YOUTUBE_CLIENT_ID", "CLIPPER_YOUTUBE_CLIENT_SECRET",
        "https://accounts.google.com/o/oauth2/v2/auth",
        ("https://www.googleapis.com/auth/youtube.upload",
         "https://www.googleapis.com/auth/youtube.readonly"), 5000),
    "tiktok": Platform(
        "tiktok", "TikTok", "CLIPPER_TIKTOK_CLIENT_KEY", "CLIPPER_TIKTOK_CLIENT_SECRET",
        "https://www.tiktok.com/v2/auth/authorize/", ("user.info.basic", "video.publish"), 2200),
    "instagram": Platform(
        "instagram", "Instagram Reels", "CLIPPER_INSTAGRAM_APP_ID", "CLIPPER_INSTAGRAM_APP_SECRET",
        "https://www.instagram.com/oauth/authorize",
        ("instagram_business_basic", "instagram_business_content_publish"), 2200),
}
IG_API = "https://graph.instagram.com/v21.0"


def _client() -> httpx.Client:
    return httpx.Client(timeout=httpx.Timeout(60.0, connect=15.0), follow_redirects=True)


def _check(r: httpx.Response, what: str) -> dict:
    """The JSON body, or a PublishError that says what went wrong."""
    try:
        body = r.json() if r.content else {}
    except ValueError:
        body = {}
    err = body.get("error") if isinstance(body, dict) else None
    tiktok_ok = isinstance(err, dict) and err.get("code") in ("ok", None) and r.is_success
    if r.is_success and (not err or tiktok_ok):
        return body
    if isinstance(err, dict):
        detail = err.get("message") or err.get("code") or str(err)
    else:
        detail = (body.get("error_description") if isinstance(body, dict) else None) or err \
            or r.text[:300] or r.reason_phrase
    # Bad requests and refused permissions won't fix themselves; rate limits and outages may.
    retry = r.status_code in (408, 429) or r.status_code >= 500
    raise PublishError(f"{what} failed ({r.status_code}): {detail}", retry)


# --- Accounts -----------------------------------------------------------------

def _read(path: Path, default):
    with _lock:
        return json.loads(path.read_text()) if path.exists() else default


def _write(path: Path, data) -> None:
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
        tmp.replace(path)


def load_accounts() -> dict:
    return _read(ACCOUNTS_FILE, {})


def save_account(platform: str, account: dict | None) -> None:
    with _lock:
        accounts = load_accounts()
        if account is None:
            accounts.pop(platform, None)
        else:
            accounts[platform] = account
        _write(ACCOUNTS_FILE, accounts)


def accounts_status() -> list[dict]:
    """Per platform: whether the app is configured and an account connected (no tokens)."""
    accounts = load_accounts()
    out = []
    for p in PLATFORMS.values():
        acc = accounts.get(p.id)
        out.append({"id": p.id, "label": p.label, "configured": p.configured,
                    "connected": bool(acc), "name": acc.get("name") if acc else None,
                    "env": [p.id_env, p.secret_env]})
    return out


_states: dict[str, tuple[str, float]] = {}  # OAuth state -> (platform, expiry)


def auth_url(platform: str, redirect_uri: str) -> str:
    p = PLATFORMS[platform]
    if not p.configured:
        raise PublishError(f"Set {p.id_env} and {p.secret_env} to connect {p.label}", retry=False)
    state = secrets.token_urlsafe(24)
    now = time.time()
    for k in [k for k, (_, exp) in _states.items() if exp < now]:
        del _states[k]
    _states[state] = (platform, now + 600)
    if platform == "youtube":
        params = {"client_id": p.client_id, "redirect_uri": redirect_uri, "response_type": "code",
                  "scope": " ".join(p.scopes), "access_type": "offline", "prompt": "consent",
                  "include_granted_scopes": "true", "state": state}
    elif platform == "tiktok":
        params = {"client_key": p.client_id, "redirect_uri": redirect_uri, "response_type": "code",
                  "scope": ",".join(p.scopes), "state": state}
    else:
        params = {"client_id": p.client_id, "redirect_uri": redirect_uri, "response_type": "code",
                  "scope": ",".join(p.scopes), "state": state}
    return f"{p.authorize_url}?{urllib.parse.urlencode(params)}"


def check_state(platform: str, state: str) -> bool:
    entry = _states.pop(state, None)
    return bool(entry and entry[0] == platform and entry[1] >= time.time())


def connect(platform: str, code: str, redirect_uri: str, client: httpx.Client | None = None) -> dict:
    """Exchange an OAuth code for tokens, look up the account name, and save it."""
    p = PLATFORMS[platform]
    client = client or _client()
    now = time.time()
    if platform == "youtube":
        tok = _check(client.post("https://oauth2.googleapis.com/token", data={
            "code": code, "client_id": p.client_id, "client_secret": p.client_secret,
            "redirect_uri": redirect_uri, "grant_type": "authorization_code"}), "Google sign-in")
        acc = {"access_token": tok["access_token"], "refresh_token": tok.get("refresh_token"),
               "expires_at": now + tok.get("expires_in", 3600)}
        me = _check(client.get("https://www.googleapis.com/youtube/v3/channels",
                               params={"part": "snippet", "mine": "true"},
                               headers=_bearer(acc)), "Reading the channel")
        items = me.get("items") or []
        if not items:
            raise PublishError("This Google account has no YouTube channel", retry=False)
        acc["name"], acc["user_id"] = items[0]["snippet"]["title"], items[0]["id"]
    elif platform == "tiktok":
        tok = _check(client.post("https://open.tiktokapis.com/v2/oauth/token/", data={
            "client_key": p.client_id, "client_secret": p.client_secret, "code": code,
            "grant_type": "authorization_code", "redirect_uri": redirect_uri}), "TikTok sign-in")
        acc = {"access_token": tok["access_token"], "refresh_token": tok.get("refresh_token"),
               "expires_at": now + tok.get("expires_in", 86400),
               "refresh_expires_at": now + tok.get("refresh_expires_in", 365 * 86400),
               "user_id": tok.get("open_id")}
        me = _check(client.get("https://open.tiktokapis.com/v2/user/info/",
                               params={"fields": "display_name"}, headers=_bearer(acc)),
                    "Reading the TikTok profile")
        acc["name"] = me.get("data", {}).get("user", {}).get("display_name") or "TikTok account"
    else:
        short = _check(client.post("https://api.instagram.com/oauth/access_token", data={
            "client_id": p.client_id, "client_secret": p.client_secret, "code": code,
            "grant_type": "authorization_code", "redirect_uri": redirect_uri}), "Instagram sign-in")
        long = _check(client.get("https://graph.instagram.com/access_token", params={
            "grant_type": "ig_exchange_token", "client_secret": p.client_secret,
            "access_token": short["access_token"]}), "Getting a long-lived Instagram token")
        acc = {"access_token": long["access_token"], "expires_at": now + long.get("expires_in", 5184000)}
        me = _check(client.get(f"{IG_API}/me", params={"fields": "user_id,username",
                                                        "access_token": acc["access_token"]}),
                    "Reading the Instagram profile")
        acc["user_id"], acc["name"] = str(me.get("user_id") or me.get("id")), me.get("username")
    acc["connected_at"] = now
    save_account(platform, acc)
    return acc


def _bearer(acc: dict) -> dict:
    return {"Authorization": f"Bearer {acc['access_token']}"}


def token(platform: str, client: httpx.Client) -> dict:
    """The saved account for `platform`, its access token refreshed if it (nearly) expired."""
    acc = load_accounts().get(platform)
    p = PLATFORMS[platform]
    if not acc:
        raise PublishError(f"No {p.label} account is connected", retry=False)
    if acc.get("expires_at", 0) > time.time() + 300:
        return acc
    now = time.time()
    if platform == "youtube":
        if not acc.get("refresh_token"):
            raise PublishError("The YouTube sign-in expired; connect the account again", retry=False)
        tok = _check(client.post("https://oauth2.googleapis.com/token", data={
            "client_id": p.client_id, "client_secret": p.client_secret,
            "refresh_token": acc["refresh_token"], "grant_type": "refresh_token"}), "Refreshing YouTube access")
        acc.update(access_token=tok["access_token"], expires_at=now + tok.get("expires_in", 3600))
    elif platform == "tiktok":
        if acc.get("refresh_expires_at", 0) < now:
            raise PublishError("The TikTok sign-in expired; connect the account again", retry=False)
        tok = _check(client.post("https://open.tiktokapis.com/v2/oauth/token/", data={
            "client_key": p.client_id, "client_secret": p.client_secret,
            "grant_type": "refresh_token", "refresh_token": acc["refresh_token"]}), "Refreshing TikTok access")
        acc.update(access_token=tok["access_token"], refresh_token=tok.get("refresh_token", acc["refresh_token"]),
                   expires_at=now + tok.get("expires_in", 86400),
                   refresh_expires_at=now + tok.get("refresh_expires_in", 365 * 86400))
    else:
        if acc.get("expires_at", 0) < now:
            raise PublishError("The Instagram sign-in expired; connect the account again", retry=False)
        tok = _check(client.get("https://graph.instagram.com/refresh_access_token", params={
            "grant_type": "ig_refresh_token", "access_token": acc["access_token"]}), "Refreshing Instagram access")
        acc.update(access_token=tok["access_token"], expires_at=now + tok.get("expires_in", 5184000))
    save_account(platform, acc)
    return acc


# --- Uploads --------------------------------------------------------------------

def publish_youtube(client: httpx.Client, acc: dict, video: Path, post: dict) -> str:
    """Resumable upload; a vertical video under three minutes shows up as a Short."""
    size = video.stat().st_size
    title = (post.get("title") or post["caption"].split("\n")[0])[:100 - len(" #Shorts")]
    if "#shorts" not in title.lower():
        title = f"{title} #Shorts"
    meta = {"snippet": {"title": title, "description": post["caption"][:5000],
                        "tags": [h.lstrip("#") for h in post.get("hashtags", [])][:15], "categoryId": "22"},
            "status": {"privacyStatus": post.get("privacy") or "public", "selfDeclaredMadeForKids": False}}
    r = client.post("https://www.googleapis.com/upload/youtube/v3/videos",
                    params={"uploadType": "resumable", "part": "snippet,status"},
                    headers={**_bearer(acc), "X-Upload-Content-Length": str(size),
                             "X-Upload-Content-Type": "video/mp4"}, json=meta)
    _check(r, "Starting the YouTube upload")
    location = r.headers.get("location")
    if not location:
        raise PublishError("YouTube gave no upload address")
    with video.open("rb") as fh:
        done = _check(client.put(location, content=fh.read(),
                                 headers={**_bearer(acc), "Content-Type": "video/mp4"}),
                      "Uploading to YouTube")
    return f"https://youtube.com/shorts/{done['id']}"


TIKTOK_CHUNK = 10 * 1024 * 1024


def publish_tiktok(client: httpx.Client, acc: dict, video: Path, post: dict) -> str:
    """Direct post with the Content Posting API (FILE_UPLOAD in chunks)."""
    api = "https://open.tiktokapis.com/v2/post/publish"
    headers = {**_bearer(acc), "Content-Type": "application/json; charset=UTF-8"}
    info = _check(client.post(f"{api}/creator_info/query/", headers=headers), "Checking the TikTok account")
    options = info.get("data", {}).get("privacy_level_options") or ["SELF_ONLY"]
    # Apps that TikTok hasn't audited may only post privately.
    privacy = "PUBLIC_TO_EVERYONE" if "PUBLIC_TO_EVERYONE" in options else options[0]
    size = video.stat().st_size
    chunk = size if size < 2 * TIKTOK_CHUNK else TIKTOK_CHUNK
    count = max(1, size // chunk)  # the last chunk takes the remainder
    init = _check(client.post(f"{api}/video/init/", headers=headers, json={
        "post_info": {"title": post["caption"][:2200], "privacy_level": privacy,
                      "disable_comment": False, "disable_duet": False, "disable_stitch": False},
        "source_info": {"source": "FILE_UPLOAD", "video_size": size, "chunk_size": chunk,
                        "total_chunk_count": count}}), "Starting the TikTok upload")
    publish_id, upload_url = init["data"]["publish_id"], init["data"]["upload_url"]
    with video.open("rb") as fh:
        for i in range(count):
            start = i * chunk
            data = fh.read(chunk if i < count - 1 else size - start)
            _check(client.put(upload_url, content=data, headers={
                "Content-Type": "video/mp4",
                "Content-Range": f"bytes {start}-{start + len(data) - 1}/{size}"}), "Uploading to TikTok")
    for _ in range(60):
        status = _check(client.post(f"{api}/status/fetch/", headers=headers, json={"publish_id": publish_id}),
                        "Checking the TikTok post")["data"]
        if status.get("status") == "PUBLISH_COMPLETE":
            ids = status.get("publicaly_available_post_id") or []
            name = acc.get("name") or ""
            if ids and privacy == "PUBLIC_TO_EVERYONE":
                return f"https://www.tiktok.com/@{urllib.parse.quote(name)}/video/{ids[0]}"
            return "https://www.tiktok.com/" + ("" if privacy == "PUBLIC_TO_EVERYONE" else "#private")
        if status.get("status") == "FAILED":
            raise PublishError(f"TikTok rejected the video: {status.get('fail_reason', 'unknown reason')}",
                               retry=False)
        _sleep(5)
    raise PublishError("TikTok is still processing the video; it may appear later", retry=False)


def publish_instagram(client: httpx.Client, acc: dict, video: Path, post: dict) -> str:
    """A Reel through a resumable upload container, published once Instagram has processed it."""
    uid, tok = acc["user_id"], acc["access_token"]
    container = _check(client.post(f"{IG_API}/{uid}/media", params={
        "media_type": "REELS", "upload_type": "resumable", "caption": post["caption"][:2200],
        "share_to_feed": "true", "access_token": tok}), "Creating the Instagram Reel")
    cid = container["id"]
    uri = container.get("uri") or f"https://rupload.facebook.com/ig-api-upload/v21.0/{cid}"
    with video.open("rb") as fh:
        data = fh.read()
    _check(client.post(uri, content=data, headers={
        "Authorization": f"OAuth {tok}", "offset": "0", "file_size": str(len(data))}),
        "Uploading to Instagram")
    for _ in range(60):
        st = _check(client.get(f"{IG_API}/{cid}", params={"fields": "status_code,status",
                                                         "access_token": tok}), "Checking the Reel")
        code = st.get("status_code")
        if code == "FINISHED":
            break
        if code in ("ERROR", "EXPIRED"):
            raise PublishError(f"Instagram couldn't process the video: {st.get('status', code)}", retry=False)
        _sleep(5)
    else:
        raise PublishError("Instagram took too long to process the video")
    media = _check(client.post(f"{IG_API}/{uid}/media_publish",
                               params={"creation_id": cid, "access_token": tok}), "Publishing the Reel")
    link = _check(client.get(f"{IG_API}/{media['id']}", params={"fields": "permalink",
                                                               "access_token": tok}), "Reading the Reel link")
    return link.get("permalink") or "https://www.instagram.com/"


PUBLISHERS = {"youtube": publish_youtube, "tiktok": publish_tiktok, "instagram": publish_instagram}


# --- The schedule -----------------------------------------------------------------

def load_schedule() -> list[dict]:
    return _read(SCHEDULE_FILE, [])


def _save_schedule(posts: list[dict]) -> None:
    _write(SCHEDULE_FILE, posts)


def default_caption(clip: dict) -> str:
    tags = " ".join("#" + h.lstrip("#") for h in clip.get("hashtags", []))
    return f"{clip.get('title', '')}\n\n{tags}".strip()


def add_posts(job_id: str, clips: list[dict], platforms: list[str], first_at: float,
              every_hours: float = 0.0, caption: str | None = None, title: str | None = None) -> list[dict]:
    """Schedule each clip on each platform; clip i goes out at first_at + i * every_hours."""
    now = time.time()
    new = []
    for i, clip in enumerate(clips):
        at = max(now, first_at + i * every_hours * 3600)
        for platform in platforms:
            text = caption if caption is not None and len(clips) == 1 else default_caption(clip)
            new.append({
                "id": uuid.uuid4().hex[:12], "job_id": job_id, "clip_id": clip["id"],
                "label": clip.get("title", clip["id"]), "platform": platform, "publish_at": at,
                "caption": text[:PLATFORMS[platform].caption_limit],
                "title": (title if title and len(clips) == 1 else clip.get("title", ""))[:100],
                "hashtags": clip.get("hashtags", []), "status": "scheduled", "attempts": 0,
                "next_try": at, "error": None, "url": None, "created": now,
            })
    with _lock:
        _save_schedule(load_schedule() + new)
    return new


def update_post(post_id: str, allowed: tuple[str, ...] = (), **fields) -> dict:
    """Change one post; when `allowed` is given, only while its status is one of those."""
    with _lock:
        posts = load_schedule()
        for post in posts:
            if post["id"] == post_id:
                if allowed and post["status"] not in allowed:
                    raise ValueError(f"This post is {post['status']}")
                post.update(fields)
                _save_schedule(posts)
                return post
    raise KeyError(post_id)


def _clip_video(jobs_dir: Path, post: dict) -> Path | None:
    """The clip's current file, or None while it is being re-rendered."""
    job_file = jobs_dir / post["job_id"] / "job.json"
    if not job_file.exists():
        raise PublishError("The project was deleted", retry=False)
    job = json.loads(job_file.read_text())
    for clip in job.get("clips", []):
        if (clip.get("id") or Path(clip["video"]).name.split(".")[0]) == post["clip_id"]:
            if clip.get("rendering"):
                return None
            return jobs_dir / post["job_id"] / clip["video"]
    raise PublishError("The clip no longer exists", retry=False)


def publish_one(post: dict, jobs_dir: Path, client: httpx.Client | None = None) -> str:
    client = client or _client()
    video = _clip_video(jobs_dir, post)
    if video is None:
        raise PublishError("The clip is being re-rendered", retry=True)
    if not video.exists():
        raise PublishError("The clip's video file is missing", retry=False)
    acc = token(post["platform"], client)
    return PUBLISHERS[post["platform"]](client, acc, video, post)


def run_due(jobs_dir: Path, now: float | None = None, client: httpx.Client | None = None) -> list[dict]:
    """Publish every post that is due. Returns the posts it touched."""
    now = time.time() if now is None else now
    with _lock:
        posts = load_schedule()
        due = [p for p in posts if p["status"] == "scheduled" and p["next_try"] <= now]
        for p in due:
            p["status"] = "publishing"
        _save_schedule(posts)
    done = []
    for post in sorted(due, key=lambda p: p["next_try"]):
        attempts = post["attempts"] + 1
        try:
            url = publish_one(post, jobs_dir, client)
        except Exception as exc:  # one bad post must not stop the others
            # Network trouble may pass; a bug or a refusal won't.
            retry = exc.retry if isinstance(exc, PublishError) else isinstance(exc, httpx.TransportError)
            rendering = isinstance(exc, PublishError) and "re-rendered" in str(exc)
            if rendering:  # waiting for a render doesn't use up an attempt
                attempts -= 1
            log.warning("Publishing %s to %s failed: %s", post["clip_id"], post["platform"], exc)
            if (retry and attempts < MAX_ATTEMPTS) or rendering:
                delay = 60 if rendering else RETRY_DELAYS[min(attempts - 1, len(RETRY_DELAYS) - 1)]
                fields = {"status": "scheduled", "next_try": time.time() + delay}
            else:
                fields = {"status": "failed"}
            done.append(update_post(post["id"], attempts=attempts, error=str(exc), **fields))
        else:
            done.append(update_post(post["id"], status="published", attempts=attempts, url=url,
                                    error=None, published_at=time.time()))
    return done


def recover() -> None:
    """After a restart: posts caught mid-upload may or may not have gone out, so don't repeat them."""
    with _lock:
        posts = load_schedule()
        stuck = [p for p in posts if p["status"] == "publishing"]
        for p in stuck:
            p["status"] = "failed"
            p["error"] = ("The server stopped during the upload. Check the platform before "
                          "retrying, so it isn't posted twice.")
        if stuck:
            _save_schedule(posts)


def scheduler(jobs_dir: Path, stop: threading.Event) -> None:
    """Background loop: publish what is due every CHECK_EVERY seconds until `stop` is set."""
    while not stop.is_set():
        try:
            run_due(jobs_dir)
        except Exception:
            log.exception("Scheduler pass failed")
        stop.wait(CHECK_EVERY)
