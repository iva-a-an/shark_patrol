"""Stand-in swimmer device: subscribe to shark alerts and show / forward them.

Optionally forwards each alert to an ntfy topic (https://ntfy.sh) so a phone,
and any smartwatch mirroring phone notifications, buzzes.

Usage:
    python alerts/subscriber.py --host localhost [--ntfy-topic my-beach-alerts]
"""
import argparse
import json
import os
import urllib.request

import paho.mqtt.client as mqtt

TOPIC = "sharkpatrol/#"


def forward_ntfy(server: str, topic: str, alert: dict) -> None:
    msg = f"Shark detected ({alert['confidence']:.0%}), track {alert['track_id']}"
    req = urllib.request.Request(
        f"{server}/{topic}", data=msg.encode(),
        headers={"Title": "SHARK ALERT", "Priority": "urgent", "Tags": "warning,shark"},
    )
    urllib.request.urlopen(req, timeout=5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("MQTT_HOST", "localhost"))
    ap.add_argument("--ntfy-topic", default=os.environ.get("NTFY_TOPIC"))
    ap.add_argument("--ntfy-server", default=os.environ.get("NTFY_SERVER", "https://ntfy.sh"))
    args = ap.parse_args()

    def on_message(client, userdata, msg):
        data = json.loads(msg.payload)
        if data.get("type") == "shark_alert":
            print(f"\a!!! SHARK ALERT !!! {json.dumps(data)}", flush=True)
            if args.ntfy_topic:
                try:
                    forward_ntfy(args.ntfy_server, args.ntfy_topic, data)
                except Exception as e:  # keep listening even if push fails
                    print(f"ntfy forward failed: {e}")
        else:
            print(f"[{msg.topic}] {data}", flush=True)

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="swimmer-device")
    client.on_connect = lambda c, u, f, rc, p: c.subscribe(TOPIC, qos=1)
    client.on_message = on_message
    client.connect(args.host, 1883)
    print(f"Listening on {args.host} {TOPIC}")
    client.loop_forever()


if __name__ == "__main__":
    main()
