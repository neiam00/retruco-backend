package game

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
	"time"

	"github.com/neiam00/retruco-backend/internal/store"
)

var ErrLobbyAppearanceUnavailable = errors.New("solo puedes cambiar tu personaje en un puesto ocupado antes de empezar")

func defaultAppearance(seat int) *store.Appearance {
	seat %= 4
	return &store.Appearance{Base: seat, Hair: seat + 1, Skin: seat + 1, Shirt: seat}
}

func (h *Host) humanSeat(ctx context.Context, user store.User, seat int) (Seat, error) {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	appearance, err := h.repository.Appearance(ctx, user.ID)
	if err != nil {
		h.log.Error("load player appearance", "error", err)
		return Seat{}, errors.New("no se pudo cargar tu personaje. Inténtalo de nuevo")
	}
	if appearance == nil || !appearance.Valid() {
		appearance = defaultAppearance(seat)
	}
	return Seat{ID: user.ID, Name: user.Name, Appearance: appearance}, nil
}

// UpdateLobbyAppearance serializes edits with leave, join, and match start.
// The lock is held until the preference and the new seat are both committed.
func (h *Host) UpdateLobbyAppearance(ctx context.Context, code, userID string, appearance store.Appearance) error {
	r := h.lockRoom(code)
	if r == nil {
		return ErrLobbyAppearanceUnavailable
	}
	defer r.mu.Unlock()
	m := r.match
	seat := seatOf(m, userID)
	if m.State != nil || seat < 0 || m.Seats[seat].CPU {
		return ErrLobbyAppearanceUnavailable
	}
	next := *m
	next.Seats = slices.Clone(m.Seats)
	next.Seats[seat].Appearance = &appearance
	next.Sequence++
	next.LastActivity = time.Now()
	payload, err := json.Marshal(&next)
	if err != nil {
		return err
	}
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	if err := h.repository.SaveLobbyAppearance(ctx, recordCode(m), payload, userID, appearance); err != nil {
		return err
	}
	r.match = &next
	r.notify()
	return nil
}
