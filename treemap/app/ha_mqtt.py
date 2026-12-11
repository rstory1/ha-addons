"""Home Assistant MQTT-discovery light for the tree (JSON schema).

Usage:
    cfg = get_broker_config(settings)
    if cfg:
        light = HAMqttLight(cfg, callbacks)
        light.start()
"""
import json
import logging
import os
import threading

log = logging.getLogger("ha_mqtt")


def get_broker_config(settings=None):
    """Broker settings from the HA Supervisor, else from optional settings dict.

    settings keys: host, port, user, pass (also accepts username/password).
    Returns {host, port, username, password, ssl} or None.
    """
    token = os.environ.get("SUPERVISOR_TOKEN")
    if token:
        try:
            import requests
            r = requests.get("http://supervisor/services/mqtt",
                             headers={"Authorization": f"Bearer {token}"}, timeout=5)
            r.raise_for_status()
            d = r.json().get("data") or {}
            if d.get("host"):
                return {"host": d["host"], "port": int(d.get("port", 1883)),
                        "username": d.get("username"), "password": d.get("password"),
                        "ssl": bool(d.get("ssl", False))}
        except Exception as e:  # fall through to settings
            log.warning("supervisor MQTT lookup failed: %s", e)
    s = settings or {}
    if s.get("host"):
        return {"host": s["host"], "port": int(s.get("port") or 1883),
                "username": s.get("user") or s.get("username") or None,
                "password": s.get("pass") or s.get("password") or None,
                "ssl": bool(s.get("ssl", False))}
    return None


def _default_client_factory(client_id):
    import paho.mqtt.client as mqtt
    return mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)


class HAMqttLight:
    def __init__(self, broker_cfg, callbacks, node_id="treemap",
                 name="Christmas Tree", client_factory=None):
        self.cfg = broker_cfg
        self.cb = callbacks
        self.node_id = node_id
        self.name = name
        self.base = f"treemap/{node_id}"
        self.command_topic = f"{self.base}/set"
        self.state_topic = f"{self.base}/state"
        self.avail_topic = f"{self.base}/status"
        self.discovery_topic = f"homeassistant/light/{node_id}/tree/config"
        self.status_topic = "homeassistant/status"
        self._lock = threading.RLock()
        self._last_effects = None
        self.connected = False
        self.client = (client_factory or _default_client_factory)(f"treemap-{node_id}")
        c = self.client
        if self.cfg.get("username"):
            c.username_pw_set(self.cfg["username"], self.cfg.get("password"))
        if self.cfg.get("ssl"):
            c.tls_set()
        c.will_set(self.avail_topic, "offline", qos=1, retain=True)
        c.reconnect_delay_set(min_delay=1, max_delay=60)
        c.on_connect = self._on_connect
        c.on_message = self._on_message
        c.on_disconnect = self._on_disconnect

    # ---- callback access (object or dict) ----
    def _cb(self, name):
        if isinstance(self.cb, dict):
            return self.cb[name]
        return getattr(self.cb, name)

    # ---- lifecycle ----
    def start(self):
        try:
            self.client.connect_async(self.cfg["host"], int(self.cfg.get("port", 1883)), keepalive=60)
        except AttributeError:
            self.client.connect(self.cfg["host"], int(self.cfg.get("port", 1883)), keepalive=60)
        self.client.loop_start()

    def stop(self):
        try:
            if self.connected:
                self.client.publish(self.avail_topic, "offline", qos=1, retain=True)
            self.client.disconnect()
        except Exception:
            pass
        self.client.loop_stop()

    # ---- paho handlers (v2 signatures) ----
    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        failed = getattr(reason_code, "is_failure", False)
        if failed:
            log.warning("MQTT connect failed: %s", reason_code)
            return
        self.connected = True
        client.subscribe(self.command_topic, qos=1)
        client.subscribe(self.status_topic, qos=1)
        self.publish_discovery(force=True)
        client.publish(self.avail_topic, "online", qos=1, retain=True)
        self.publish_state()

    def _on_disconnect(self, client, userdata, *args):
        self.connected = False

    def _on_message(self, client, userdata, msg):
        try:
            payload = msg.payload.decode("utf-8", "replace") if isinstance(msg.payload, (bytes, bytearray)) else str(msg.payload)
            if msg.topic == self.status_topic:
                if payload.strip().lower() == "online":
                    self.publish_discovery(force=True)
                    self.client.publish(self.avail_topic, "online", qos=1, retain=True)
                    self.publish_state()
            elif msg.topic == self.command_topic:
                self.handle_command(payload)
        except Exception:
            log.exception("error handling MQTT message")

    # ---- discovery ----
    def _effects(self):
        try:
            return list(self._cb("get_effects")() or [])
        except Exception:
            log.exception("get_effects failed")
            return []

    def discovery_payload(self, effects=None):
        if effects is None:
            effects = self._effects()
        return {
            "name": None,  # entity takes the device name
            "unique_id": f"{self.node_id}_tree",
            "schema": "json",
            "command_topic": self.command_topic,
            "state_topic": self.state_topic,
            "availability": [{"topic": self.avail_topic,
                              "payload_available": "online",
                              "payload_not_available": "offline"}],
            "brightness": True,
            "brightness_scale": 255,
            "supported_color_modes": ["rgb"],
            "effect": True,
            "effect_list": effects,
            "device": {"identifiers": [f"{self.node_id}_tree"],
                       "name": "Tree Lights",
                       "manufacturer": "treemap",
                       "model": "WLED tree mapper"},
        }

    def publish_discovery(self, force=False):
        with self._lock:
            effects = self._effects()
            if not force and effects == self._last_effects:
                return False
            self._last_effects = effects
            self.client.publish(self.discovery_topic,
                                json.dumps(self.discovery_payload(effects)),
                                qos=1, retain=True)
            return True

    def refresh_effects(self):
        """Call after presets/playlists change; republishes discovery if the list changed."""
        changed = self.publish_discovery(force=False)
        if changed:
            self.publish_state()
        return changed

    # ---- commands / state ----
    def handle_command(self, payload):
        try:
            d = json.loads(payload) if isinstance(payload, str) else dict(payload)
        except Exception:
            # plain ON/OFF payloads
            d = {"state": str(payload).strip().upper()}
        if not isinstance(d, dict):
            return
        with self._lock:
            st = str(d.get("state", "")).upper()
            if st == "OFF":
                self._cb("turn_off")()
            else:
                bri = d.get("brightness")
                bri = None if bri is None else max(0.0, min(1.0, float(bri) / 255.0))
                rgb = None
                col = d.get("color")
                if isinstance(col, dict) and all(k in col for k in "rgb"):
                    rgb = (int(col["r"]), int(col["g"]), int(col["b"]))
                eff = d.get("effect") or None
                if st == "ON" or bri is not None or rgb or eff:
                    self._cb("turn_on")(bri, rgb, eff)
            self.publish_state()

    def state_payload(self):
        s = self._cb("get_state")() or {}
        on = bool(s.get("on"))
        out = {"state": "ON" if on else "OFF", "color_mode": "rgb"}
        if s.get("brightness") is not None:
            out["brightness"] = int(round(max(0.0, min(1.0, float(s["brightness"]))) * 255))
        rgb = s.get("rgb")
        if rgb:
            out["color"] = {"r": int(rgb[0]), "g": int(rgb[1]), "b": int(rgb[2])}
        if s.get("effect"):
            out["effect"] = s["effect"]
        return out

    def publish_state(self):
        with self._lock:
            try:
                self.client.publish(self.state_topic, json.dumps(self.state_payload()),
                                    qos=1, retain=True)
            except Exception:
                log.exception("publish_state failed")
