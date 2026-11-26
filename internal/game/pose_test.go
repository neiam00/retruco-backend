package game_test

import (
	"io"
	"log/slog"
	"testing"
	"testing/synctest"
	"time"

	"github.com/neiam00/retruco-backend/internal/game"
	"github.com/neiam00/retruco-backend/internal/store"
	"github.com/neiam00/retruco-backend/rules"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestHeadPoseOwnershipRateExpiryAndDisconnect(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		repository := &memoryRepository{payloads: make(map[string][]byte)}
		host := game.New(repository, slog.New(slog.NewTextHandler(io.Discard, nil)))
		owner := store.User{ID: "owner", Name: "Owner"}
		code, err := host.Create(t.Context(), owner, rules.Config{Players: 2, Target: 12}, false, game.RoomOptions{})
		require.NoError(t, err)
		firstTab := host.ConnectPlayer(code, owner.ID, "first")
		defer host.ConnectPlayer(code, owner.ID, "second")()
		defer host.ConnectPlayer(code, "watcher", "spectator")()
		original := append([]byte(nil), repository.payloads[code]...)

		host.SetHeadPose(code, owner.ID, "spectator", &game.HeadPose{Yaw: 10})
		host.SetHeadPose(code, "watcher", "spectator", &game.HeadPose{Yaw: 10})
		host.SetHeadPose(code, owner.ID, "first", &game.HeadPose{Pitch: 101})
		assert.Zero(t, host.HeadPoses(code)[0].ID)
		host.SetHeadPose(code, owner.ID, "first", &game.HeadPose{Yaw: 20})
		first := host.HeadPoses(code)[0]
		require.Equal(t, &game.HeadPose{Yaw: 20}, first.Pose)
		host.SetHeadPose(code, owner.ID, "first", &game.HeadPose{Yaw: -20})
		assert.Equal(t, first, host.HeadPoses(code)[0], "a rapid repeat is dropped")
		time.Sleep(game.HeadPoseInterval)
		host.SetHeadPose(code, owner.ID, "second", &game.HeadPose{Yaw: -20})
		host.SetHeadPose(code, owner.ID, "second", nil)
		assert.Equal(t, first, host.HeadPoses(code)[0], "a second tab cannot take or clear a fresh pose")
		time.Sleep(time.Second)
		assert.Nil(t, host.HeadPoses(code)[0].Pose, "a late subscriber gets no stale position")
		host.SetHeadPose(code, owner.ID, "second", &game.HeadPose{Pitch: -60})
		assert.Equal(t, &game.HeadPose{Pitch: -60}, host.HeadPoses(code)[0].Pose)
		firstTab()
		assert.Equal(t, &game.HeadPose{Pitch: -60}, host.HeadPoses(code)[0].Pose)
		live := host.HeadPoses(code)[0]
		host.SetHeadPose(code, owner.ID, "second", nil)
		reset := host.HeadPoses(code)[0]
		assert.Nil(t, reset.Pose)
		assert.Greater(t, reset.ID, live.ID)
		assert.Equal(t, original, repository.payloads[code], "pose and reset do not write gameplay storage")
	})
}
