-- Vectra HTTP relay client for a Roblox server Script.
-- Start the Vectra relay and allow the chosen PC address through Windows Firewall.
-- For Roblox Studio on this PC, 127.0.0.1 can be used. For a LAN test, use the PC's
-- LAN IPv4 address and bind Vectra to 0.0.0.0. Public Roblox servers need a public,
-- secured HTTPS relay/proxy; do not expose the unauthenticated local relay publicly.
-- Enable HttpService in Game Settings > Security.

local HttpService = game:GetService("HttpService")
local RunService = game:GetService("RunService")

local VECTRA_URL = "http://127.0.0.1:8765/skeleton"
local STUDS_PER_METER = 3.571
local POLL_INTERVAL = 0.10

-- Create a Model named VectraRig in Workspace and add BaseParts with these names.
local rig = workspace:WaitForChild("VectraRig")
local partNames = {
    hip = "Hip", chest = "Chest", head = "Head",
    left_knee = "LeftKnee", right_knee = "RightKnee",
    left_foot = "LeftFoot", right_foot = "RightFoot",
    left_elbow = "LeftElbow", right_elbow = "RightElbow",
}
local parts = {}
for jointName, partName in pairs(partNames) do
    parts[jointName] = rig:WaitForChild(partName)
end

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

    for jointName, part in pairs(parts) do
        local position = payload.joints[jointName]
        if type(position) == "table" and #position >= 3 then
            local target = Vector3.new(
                position[1] * STUDS_PER_METER,
                position[2] * STUDS_PER_METER,
                position[3] * STUDS_PER_METER
            )
            part.CFrame = CFrame.new(target)
        end
    end
end)
