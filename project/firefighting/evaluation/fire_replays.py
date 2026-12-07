"""Build and upload a private ranking pack from the actual validation frames."""
import base64
import gzip
import json
from urllib import request

from web.reconnect import site_json_response


def rankings(result, rows, frames, round_number):
    groups = {}
    selected = {}
    for group, obstructed in (("open", False), ("obstacles", True)):
        matching = [row for row in rows if bool(row["obstructed"]) == obstructed]
        ordered = sorted(matching, key=lambda row: (row["reward"], row["episode"]), reverse=True)[:10]
        groups[group] = {"episodes": len(matching), "entries": ordered}
        for row in ordered:
            episode = row["episode"]
            if episode in frames:
                selected[episode] = frames[episode]
    payload = dict(steps=result["steps"], stage=result["stage"], round=round_number, groups=groups, replays=selected)
    if "rail_grid" in result:
        payload["rail_grid"] = result["rail_grid"]
    return payload


def upload_fire_rankings(credentials, run, rankings):
    fields = {key: value for key, value in rankings.items() if key != "replays"}
    recordings = rankings["replays"]
    if recordings:
        body = json.dumps(recordings, separators=(",", ":"), allow_nan=False).encode()
        fields["replay_episodes"] = list(recordings)
        fields["replay_gzip"] = base64.b64encode(gzip.compress(body, compresslevel=2)).decode("ascii")
    data = json.dumps(fields, separators=(",", ":"), allow_nan=False).encode()
    req = request.Request(credentials["origin"] + "/api/fire-rankings?run=" + run, data=data, method="PUT",
                          headers={"Content-Type": "application/json",
                                   "OAI-Sites-Authorization": "Bearer " + credentials["site_token"]})
    result = site_json_response(req, timeout=15)
    if not result.get("ok"):
        raise ValueError("The Site did not accept the fire rankings")
