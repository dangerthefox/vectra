-- Vectra HTTP relay client for a Roblox server Script.
-- Start the relay in Vectra and bind it to a reachable LAN interface.
-- Configure HttpService in Game Settings > Security.
local HttpService = game:GetService("HttpService")
local RunService = game:GetService("RunService")

local VECTRA_URL = "http://127.0.0.1:8765/skeleton"
local POLL_INTERVAL = 0.05
local elapsed = 0

RunService.Heartbeat:Connect(function(dt)
    elapsed += dt
    if elapsed < POLL_INTERVAL then return end
    elapsed = 0

    local ok, response = pcall(function()
        return HttpService:GetAsync(VECTRA_URL)
    end)
    if not ok then
        warn("Vectra relay unavailable: " .. tostring(response))
        return
    end

    local decodedOk, payload = pcall(function()
        return HttpService:JSONDecode(response)
    end)
    if not decodedOk or type(payload.joints) ~= "table" then return end

    -- Example: use payload.joints.hip / chest / head and limb anchors
    -- to update your game's avatar rig. Positions are Unity-style meters.
    local joints = payload.joints
    -- Replace this print with your rig-specific Motor6D / IK mapping.
    if joints.hip then
        -- print("Vectra hip:", joints.hip[1], joints.hip[2], joints.hip[3])
    end
end)
