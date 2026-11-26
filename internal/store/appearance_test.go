package store_test

import (
	"testing"

	"github.com/jackc/pgx/v5"
	"github.com/neiam00/retruco-backend/internal/store"
	"github.com/stretchr/testify/require"
)

func TestLobbyAppearanceWriteRollsBackWhenProfileIsMissing(t *testing.T) {
	pool, _ := migrationDatabase(t, 3)
	repository := store.New(pool)
	// A stale seat in an imported match can outlive its user. The match update
	// must roll back if the second write cannot find that user.
	const before = `{"Code":"lobby","State":null,"Seats":[{"id":"orphan"}],"Chat":[{"id":1,"text":"Preserve this"}]}`
	require.NoError(t, repository.CreateMatch(t.Context(), "lobby", []byte(before), nil))
	const after = `{"Code":"lobby","State":null,"Seats":[{"id":"orphan","appearance":{"base":2}}],"Chat":[]}`
	err := repository.SaveLobbyAppearance(t.Context(), "lobby", []byte(after), "orphan", store.Appearance{Base: 2})
	require.ErrorIs(t, err, pgx.ErrNoRows)
	assertRestoredDocuments(t, repository, map[string]string{"lobby": before})
}
