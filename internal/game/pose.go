package game

import "time"

const HeadPoseInterval = 100 * time.Millisecond
const headPoseTTL = time.Second

type HeadPose struct {
	Yaw   int `json:"yaw"`
	Pitch int `json:"pitch"`
}

type SeatPose struct {
	ID         uint64    `json:"id"`
	Seat       int       `json:"seat"`
	UserID     string    `json:"userID"`
	GameNumber int       `json:"gameNumber"`
	Pose       *HeadPose `json:"pose"`
}

type liveSeatPose struct {
	frame        SeatPose
	connectionID string
	updated      time.Time
}

// SetHeadPose accepts a transient orientation from the socket that owns the
// seat's live pose. Idle ownership expires so a player can switch tabs.
func (h *Host) SetHeadPose(code, userID, connectionID string, position *HeadPose) {
	if position != nil && (position.Yaw < -100 || position.Yaw > 100 || position.Pitch < -100 || position.Pitch > 100) {
		return
	}
	r := h.lockRoom(code)
	if r == nil {
		return
	}
	defer r.mu.Unlock()
	connection, connected := r.connections[connectionID]
	if !connected || connection.userID != userID || !activeMatch(r.match) {
		return
	}
	seat := seatOf(r.match, userID)
	if seat < 0 || seat >= len(r.poses) || r.match.Seats[seat].CPU {
		return
	}
	current := &r.poses[seat]
	if position == nil {
		if current.connectionID == connectionID {
			r.clearSeatPose(current)
		}
		return
	}
	now := time.Now()
	if now.Sub(current.updated) < HeadPoseInterval ||
		(current.connectionID != "" && current.connectionID != connectionID && now.Sub(current.updated) < headPoseTTL) {
		return
	}
	value := *position
	r.poseSequence++
	*current = liveSeatPose{
		frame:        SeatPose{ID: r.poseSequence, Seat: seat, UserID: userID, GameNumber: max(1, r.match.GameNumber), Pose: &value},
		connectionID: connectionID,
		updated:      now,
	}
	r.notifyHeadPoses()
}

// HeadPoses returns the latest bounded visual state; expired orientations are
// ignored. Explicit resets retain their ID so an existing viewer can apply them.
func (h *Host) HeadPoses(code string) [4]SeatPose {
	var poses [4]SeatPose
	r := h.lockRoom(code)
	if r == nil {
		return poses
	}
	defer r.mu.Unlock()
	now := time.Now()
	for seat, current := range r.poses {
		if current.frame.Pose != nil && now.Sub(current.updated) >= headPoseTTL {
			continue
		}
		poses[seat] = current.frame
		if current.frame.Pose != nil {
			value := *current.frame.Pose
			poses[seat].Pose = &value
		}
	}
	return poses
}

func (h *Host) SubscribeHeadPoses(code string) (<-chan struct{}, func()) {
	r := h.lockRoom(code)
	if r == nil {
		return nil, func() {}
	}
	updates := make(chan struct{}, 1)
	r.poseListeners[updates] = true
	r.mu.Unlock()
	return updates, func() {
		r.mu.Lock()
		defer r.mu.Unlock()
		delete(r.poseListeners, updates)
	}
}

func (r *room) clearChangedSeatPoses(previous, next *Match) {
	for seat := range r.poses {
		current := &r.poses[seat]
		if !activeMatch(next) || max(1, previous.GameNumber) != max(1, next.GameNumber) ||
			seat >= len(next.Seats) || current.frame.UserID != next.Seats[seat].ID {
			r.clearSeatPose(current)
		}
	}
}

func (r *room) clearConnectionPoses(connectionID string) {
	for seat := range r.poses {
		current := &r.poses[seat]
		if current.connectionID == connectionID {
			r.clearSeatPose(current)
		}
	}
}

// The caller holds r.mu for resets and notifications.
func (r *room) clearSeatPose(current *liveSeatPose) {
	if current.frame.Pose == nil {
		return
	}
	r.poseSequence++
	current.frame.ID = r.poseSequence
	current.frame.Pose = nil
	current.connectionID = ""
	r.notifyHeadPoses()
}

func (r *room) notifyHeadPoses() {
	for updates := range r.poseListeners {
		select {
		case updates <- struct{}{}:
		default:
		}
	}
}
