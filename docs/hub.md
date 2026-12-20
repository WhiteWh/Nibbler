# nibbler-hub: several models behind one address

`nibbler` serves one model, compiled for that model's sizes (`src/model/geometry.h`). `nibbler-hub` puts several of
them behind one port: it starts the server of the model a request names, stops the one before it and passes the
request through, streamed. One model runs at a time, because one model fills the memory of the machines Nibbler
targets.

```
nibbler-hub registry.json
```

## The registry

```json
{
  "listen": "127.0.0.1", "port": 8018, "default": "qwen4-35b-a3b",
  "preload": true, "unknown_model": "current", "start_timeout_s": 600, "stop_timeout_s": 30, "idle_unload_s": 0,
  "models": [
    {"id": "qwen4-35b-a3b", "aliases": ["qwen4"], "port": 18101, "log": "/var/log/nibbler/qwen4.log",
     "exe": "/opt/nibbler/bin/nibbler",
     "env": {"NIBBLER_KV8": "1"},
     "args": ["--port", "18101", "--alias", "qwen4-35b-a3b", "--model-dir", "/models/qwen4", "--slots", "8"]}
  ]
}
```

- `exe`, `args`, `env`: how the model's own server starts. `env` is added to the hub's environment, so each model
  can have its own settings (`NIBBLER_KV8`, `NIBBLER_W4_SKIP`, ...). A model of other sizes names a `nibbler`
  built for them.
- `port`: where that server listens; the hub talks to it on 127.0.0.1.
- `default`: the model for requests that name none while nothing runs; started at once with `preload`.
- `idle_unload_s`: above 0, a model nobody asked for this long is stopped and its memory given back.

## Routes

| Route | |
|---|---|
| any API route | goes to the model in the body's `"model"` (id or alias), else the running one, else the default |
| `GET /health` | 200 when a model is ready, 503 otherwise |
| `GET /v1/models` | every model of the registry with `status.value` `loaded`, `loading` or `unloaded` |
| `GET /hub/status` | running model, state, requests in flight, last error |
| `POST /hub/load` `{"model": "id"}` | switch now and wait until it is ready |
| `POST /hub/unload` | stop the running model |

A name the registry does not hold goes to the running model (else the default), as `nibbler` serves any name;
with `"unknown_model": "reject"` it is answered 404 `model_not_found` instead. `/hub/load` always refuses one.

## Switching

A request for another model waits until the running model's requests have finished; requests for the running
model that arrive meanwhile go first, so neither side starves. Then the old server gets SIGTERM (SIGKILL after
`stop_timeout_s`), the new one is started and the hub polls its `/health`. Requests that arrive during the switch
wait for it. A server that dies on its own is noticed within a second; the next request starts it again.

A client that disconnects cancels its request on the model too: the hub closes its own connection to it.

Linux only for now.
