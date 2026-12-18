"""Alert policy and MQTT publishing."""
from __future__ import annotations

import json
import time

from .tracker import Track

ALERT_TOPIC = "sharkpatrol/alerts"
TELEMETRY_TOPIC = "sharkpatrol/telemetry"


def should_alert(track: Track, alert_classes: set[int], min_hits: int) -> bool:
    """Fire once per track, after it has been confirmed on `min_hits` frames."""
    return track.cls in alert_classes and not track.alerted and track.hits >= min_hits


def alert_payload(track: Track, class_name: str, frame_shape, source: str) -> dict:
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = track.box.tolist()
    return {
        "type": "shark_alert",
        "ts": time.time(),
        "source": source,
        "track_id": track.id,
        "class": class_name,
        "confidence": round(max(track.history), 3),
        "frames_seen": track.hits,
        # normalised centre in the frame; map to GPS once drone telemetry exists
        "center": [round((x1 + x2) / 2 / w, 4), round((y1 + y2) / 2 / h, 4)],
    }


class MqttPublisher:
    def __init__(self, host: str, port: int = 1883, client_id: str = "edge-node"):
        import paho.mqtt.client as mqtt

        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
        self.client.connect(host, port)
        self.client.loop_start()

    def publish(self, topic: str, payload: dict, qos: int = 1) -> None:
        self.client.publish(topic, json.dumps(payload), qos=qos)
