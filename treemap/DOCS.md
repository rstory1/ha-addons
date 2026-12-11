# Tree Lights

Maps a WLED-lit tree with a camera and runs effects / Claude-generated scenes.

Open it from the "Tree" sidebar entry (ingress).

## Options
- **anthropic_api_key**: optional; can also be saved from the UI (stored in /data/secrets.json).
- **wled_ip**: optional default WLED node address.
- **log_level**: debug, info, warning, error.

## Notes
- Uses host networking: UDP 21324 / 4048 to WLED and LAN scanning.
- MQTT credentials are taken from the Mosquitto add-on if installed.
- All data (config, captures, coordinates, scenes, secrets) lives in /data and survives updates; it is included in HA backups.
- Camera capture needs a camera on this host (/dev/video*); otherwise capture from another machine.
