# /// script
# requires-python = ">=3.10"
# dependencies = ["atproto>=0.0.61", "questionary>=2.1.1"]
# ///
# Run this with "uv run tools/publish_feed.py"!

from pathlib import Path

import questionary
from atproto import Client, models
from atproto_client.exceptions import BadRequestError

FEED_COLLECTION = "app.bsky.feed.generator"

MAX_NAME_LENGTH = 24
MAX_DESCRIPTION_LENGTH = 300

def text_validator(max_length: int | None = None):
    def validate(text: str) -> bool | str:
        if not text.strip():
            return "This can't be empty."

        if max_length is not None and len(text.strip()) > max_length:
            return f"That's {len(text.strip())} characters, but it can be at most {max_length}."

        return True

    return validate

def avatar_validator(path: str) -> bool | str:
    if path.strip() and not Path(path.strip()).expanduser().is_file():
        return "There's no file at this path."

    return True

def sign_in() -> Client:
    while True:
        handle = questionary.text("Your handle:", validate=text_validator()).unsafe_ask().strip().removeprefix("@")
        password = questionary.password(f"App password for {handle}:").unsafe_ask()

        try:
            client = Client()
            client.login(handle, password)
            return client
        except Exception as error:
            print(f"Couldn't sign in: {error}")

def main():
    print("This publishes the Atlas feed on your Bluesky account.\n")

    client = sign_in()
    print(f"Signed in as {client.me.handle} ({client.me.did}).\n")

    hostname = questionary.text(
        "Hostname of the Atlas server:",
        default="atlas.ascpixi.dev",
        validate=text_validator()
    ).unsafe_ask().strip()

    rkey = questionary.text(
        "Record key of the feed (--feed-rkey of the server):",
        default="atlas",
        validate=text_validator()
    ).unsafe_ask().strip()

    # If the feed already exists, we start from what it has now, and keep the time it was
    # first published.
    try:
        existing = client.com.atproto.repo.get_record({
            "repo": client.me.did,
            "collection": FEED_COLLECTION,
            "rkey": rkey
        }).value

        print("\nThe feed already exists, so we'll update it.\n")
    except BadRequestError:
        existing = None
        print("\nThe feed doesn't exist yet, so we'll create it.\n")

    name = questionary.text(
        "Name:",
        default=existing.display_name if existing else "Atlas",
        validate=text_validator(MAX_NAME_LENGTH)
    ).unsafe_ask().strip()

    description = questionary.text(
        f"Description (at most {MAX_DESCRIPTION_LENGTH} characters):",
        default=(existing.description or "") if existing else "",
        validate=text_validator(MAX_DESCRIPTION_LENGTH)
    ).unsafe_ask().strip()

    current_avatar = existing.avatar if existing else None
    avatar_answer = questionary.path(
        "Avatar, a square PNG or JPEG (" + ("empty to keep the current one" if current_avatar else "empty for none") + "):",
        validate=avatar_validator
    ).unsafe_ask().strip()

    avatar_path = Path(avatar_answer).expanduser() if avatar_answer else None

    print("\nHere's what we'll publish:")
    print(f"  at://{client.me.did}/{FEED_COLLECTION}/{rkey}")
    print(f"  Server:       did:web:{hostname}")
    print(f"  Name:         {name}")
    print(f"  Description:  {description}")
    print(f"  Avatar:       {avatar_path or ('the current one' if current_avatar else 'none')}")

    if not questionary.confirm("Publish?", default=False).unsafe_ask():
        print("Nothing was published.")
        return

    avatar = current_avatar
    if avatar_path is not None:
        avatar = client.upload_blob(avatar_path.read_bytes()).blob

    record = models.AppBskyFeedGenerator.Record(
        did=f"did:web:{hostname}",
        display_name=name,
        description=description,
        avatar=avatar,
        # Without this, Bluesky doesn't show "Show more/less like this", and doesn't send us
        # what people pick through `app.bsky.feed.sendInteractions`.
        accepts_interactions=True,
        created_at=existing.created_at if existing else client.get_current_time_iso()
    )

    response = client.com.atproto.repo.put_record(models.ComAtprotoRepoPutRecord.Data(
        repo=client.me.did,
        collection=FEED_COLLECTION,
        rkey=rkey,
        record=record
    ))

    print(f"\nPublished {response.uri}!")
    print(f"You can find it on https://bsky.app/profile/{client.me.handle}/feed/{rkey}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCancelled. Nothing was published.")
