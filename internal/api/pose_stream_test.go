package api_test

import (
	"net/http"
	"strings"
	"testing"

	"github.com/coder/websocket"
	"github.com/coder/websocket/wsjson"
	"github.com/neiam00/retruco-backend/internal/game"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestHeadPosesUseNegotiatedEphemeralGameFrames(t *testing.T) {
	ctx, server, code, users := newStreamServer(t)
	type wireFrame struct {
		Type string `json:"type"`
		game.SeatPose
	}
	dial := func(user string) *websocket.Conn {
		t.Helper()
		url := "ws" + strings.TrimPrefix(server.URL, "http") + "/api/matches/" + code + "/ws?transport=2&pose=1"
		headers := http.Header{"Origin": {"https://retruco.test"}, "Cookie": {"retruco_session=" + user}}
		conn, _, err := websocket.Dial(ctx, url, &websocket.DialOptions{HTTPHeader: headers})
		require.NoError(t, err)
		t.Cleanup(func() { _ = conn.CloseNow() })
		var message streamWireMessage
		require.NoError(t, wsjson.Read(ctx, conn, &message))
		require.Equal(t, "snapshot", message.Type)
		require.NoError(t, wsjson.Read(ctx, conn, &message))
		require.Equal(t, "pose_ready", message.Type)
		return conn
	}
	owner := dial(users[0].ID)
	watcher := dial(users[2].ID)
	require.NoError(t, wsjson.Write(ctx, watcher, map[string]any{"pose": game.HeadPose{Yaw: -55}}))
	require.NoError(t, wsjson.Write(ctx, owner, map[string]any{"pose": game.HeadPose{Yaw: 35, Pitch: -15}}))
	readPose := func() wireFrame {
		t.Helper()
		for range 10 {
			var frame wireFrame
			require.NoError(t, wsjson.Read(ctx, watcher, &frame))
			if frame.Type == "pose" {
				return frame
			}
		}
		t.Fatal("pose frame did not arrive")
		return wireFrame{}
	}
	first := readPose()
	assert.Equal(t, users[0].ID, first.UserID)
	assert.Zero(t, first.Seat)
	assert.Equal(t, 1, first.GameNumber)
	assert.Equal(t, &game.HeadPose{Yaw: 35, Pitch: -15}, first.Pose)
	require.NoError(t, owner.CloseNow())
	reset := readPose()
	assert.Nil(t, reset.Pose)
	assert.Equal(t, first.UserID, reset.UserID)
	assert.Greater(t, reset.ID, first.ID)
}
