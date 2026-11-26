package game_test

import (
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"testing"
	"time"

	"github.com/neiam00/retruco-backend/internal/game"
	"github.com/neiam00/retruco-backend/internal/store"
	"github.com/neiam00/retruco-backend/rules"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestWardrobeEditAndLastJoinSerializeBeforeStarting(t *testing.T) {
	for _, failSave := range []bool{false, true} {
		name := "successful edit"
		if failSave {
			name = "failed edit"
		}
		t.Run(name, func(t *testing.T) {
			repository := newGatedRepository(t)
			log := slog.New(slog.NewTextHandler(io.Discard, nil))
			host := game.New(repository, log)
			owner, second := store.User{ID: "owner"}, store.User{ID: "guest"}
			code, err := host.Create(t.Context(), owner, rules.Config{Players: 2, Target: 12}, false, game.RoomOptions{})
			require.NoError(t, err)
			repository.operation, repository.code = "appearance", code
			if failSave {
				repository.err = errors.New("storage unavailable")
			}
			before, err := host.Snapshot(code, owner.ID, 0)
			require.NoError(t, err)
			desired := store.Appearance{Base: 3, Hair: 4, Hat: 2, Glasses: 1, Skin: 3, Shirt: 6}
			edit := startCall(func() error { return host.UpdateLobbyAppearance(t.Context(), code, owner.ID, desired) })
			select {
			case <-repository.entered:
			case <-time.After(2 * time.Second):
				t.Fatal("the wardrobe edit did not reach storage")
			}
			attempted := make(chan struct{})
			join := startCall(func() error {
				close(attempted)
				return host.Join(t.Context(), code, second, nil)
			})
			<-attempted
			select {
			case <-join:
				t.Fatal("the joining guest started the match before the edit completed")
			case <-time.After(25 * time.Millisecond):
			}
			close(repository.release)
			editErr := finishCall(t, edit)
			require.NoError(t, finishCall(t, join))
			restored := game.New(repository, log)
			require.NoError(t, restored.Restore(t.Context()))
			after, err := restored.Snapshot(code, owner.ID, 0)
			require.NoError(t, err)
			require.NotNil(t, after.State)
			preference, err := repository.Appearance(t.Context(), owner.ID)
			require.NoError(t, err)
			if failSave {
				assert.Error(t, editErr)
				assert.Nil(t, preference)
				assert.Equal(t, before.Seats[0].Appearance, after.Seats[0].Appearance)
			} else {
				assert.NoError(t, editErr)
				assert.Equal(t, &desired, preference)
				assert.Equal(t, &desired, after.Seats[0].Appearance)
			}
		})
	}
}

func TestRestoredLegacySeatsHaveDistinctDefaults(t *testing.T) {
	repository := &memoryRepository{payloads: make(map[string][]byte)}
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	legacy := game.Match{Code: "LEGACY", Config: rules.Config{Players: 4, Target: 12}, Seats: []game.Seat{
		{ID: "owner", Name: "Owner"}, {ID: "cpu:1", Name: "CPU 1", CPU: true}, {}, {ID: "guest", Name: "Guest"},
	}}
	payload, err := json.Marshal(legacy)
	require.NoError(t, err)
	repository.payloads[legacy.Code] = payload
	host := game.New(repository, log)
	require.NoError(t, host.Restore(t.Context()))
	current, err := host.Snapshot(legacy.Code, "guest", 0)
	require.NoError(t, err)
	for _, seat := range []int{0, 1, 3} {
		assert.Equal(t, &store.Appearance{Base: seat, Hair: seat + 1, Skin: seat + 1, Shirt: seat}, current.Seats[seat].Appearance)
	}
	assert.Nil(t, current.Seats[2].Appearance)
}
