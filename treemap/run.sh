#!/usr/bin/with-contenv bashio
export TREEMAP_DATA=/data
export TREEMAP_LOG_LEVEL="$(bashio::config 'log_level')"

if bashio::config.has_value 'anthropic_api_key'; then
  export ANTHROPIC_API_KEY="$(bashio::config 'anthropic_api_key')"
fi
if bashio::config.has_value 'wled_ip'; then
  export TREEMAP_WLED_IP="$(bashio::config 'wled_ip')"
fi
if bashio::services.available 'mqtt'; then
  export MQTT_HOST="$(bashio::services mqtt 'host')"
  export MQTT_PORT="$(bashio::services mqtt 'port')"
  export MQTT_USER="$(bashio::services mqtt 'username')"
  export MQTT_PASSWORD="$(bashio::services mqtt 'password')"
fi
# Supervisor API token is in SUPERVISOR_TOKEN; HA Core API via http://supervisor/core/api

bashio::log.info "Starting Tree Lights (data in ${TREEMAP_DATA})"
exec python3 /app/app.py --host 0.0.0.0 --port 8080
