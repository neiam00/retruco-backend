package api

import (
	"bytes"
	"encoding/json"

	"github.com/neiam00/retruco-backend/internal/game"
)

// Only normalized head angles cross the wire. An explicit null clears a pose.
func decodeHeadPose(raw json.RawMessage) (*game.HeadPose, bool) {
	var input *struct {
		Yaw   *int `json:"yaw"`
		Pitch *int `json:"pitch"`
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&input); err != nil {
		return nil, false
	}
	if input == nil {
		return nil, true
	}
	if input.Yaw == nil || input.Pitch == nil {
		return nil, false
	}
	return &game.HeadPose{Yaw: *input.Yaw, Pitch: *input.Pitch}, true
}
