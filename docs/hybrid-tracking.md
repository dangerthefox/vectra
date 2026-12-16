# Hybrid tracker assignments

VECTRA's hybrid profile records which application owns each body part. The
initial profile matches this setup:

| Device | Body part | Provider |
|---|---|---|
| Phone 1 | Left thigh | owoTrack |
| Phone 2 | Right thigh | owoTrack |
| Phone 3 | Chest | owoTrack |
| Joy-Con 1 | Left ankle | SlimeVR Wrangler |
| Joy-Con 2 | Right ankle | SlimeVR Wrangler |

## Responsibilities

- owoTrack sends the three phone trackers to SlimeVR Server.
- SlimeVR Wrangler handles the two Joy-Cons and sends those trackers to SlimeVR.
- SlimeVR Server remains the common tracker hub.
- VECTRA's profile stores assignments and rejects duplicate enabled body-part
  ownership. It does not read Wrangler internals, emulate its protocol, or claim
  to discover live trackers yet.

This separation avoids maintaining a second Joy-Con Bluetooth implementation
inside VECTRA. Live discovery and a UI for editing this profile are follow-up
integration work; the profile is currently a code-level foundation.
